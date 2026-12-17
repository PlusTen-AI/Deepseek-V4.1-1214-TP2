#!/usr/bin/env python3
"""dspark_ref.py — the DSpark drafter as the engine runs it (model/dspark.h, kernels/dspark/dspark.h: the kernel
contract, in torch) against the official inference/model.py DSpark code, on a small random model (CPU, no weights).

The official side: DSparkBlock × 3 (forward_spec: a prefill call seeds the window rings, then one decode call a
position — main_kv of start_pos written in the call, the block at start_pos + 1 … + 5, drafts by sample() at
temperature 0). The engine side, written from dspark.h's formulas: the context rows of the stages as positional ring
rows (ring of window + 64 rows, row p mod (window + 64)), written by "verify" steps for rows past the kept ones too
(garbage main_hidden for the rejected rows, so a read of a stale row shows), the block rows at anchor … anchor + 4,
the window keys [anchor − n, anchor − 1] in the official ring-slot order + the block's 5 keys, the RoPE / FP8 / attention
/ Markov / confidence formulas of dspark.h, the mHC boundaries, linears and MoE as the official modules (their own
kernels have their own checks: k1 / k2). Checks:
  1. ring rows read by a draft were written for that position (a tag a row) — no rollback needed
  2. FP8 rows == the official act_quant (bitwise), RoPE == apply_rotary_emb (≤ 1 bf16 ulp; the fp32 complex product's
     last bit flips a bf16 value in ~1e-5 of them)
  3. drafts (T 0) == the official's; logits / confidences bit-equal at most anchors, close at the rest (a RoPE last-bit
     difference moved through the MoE routing — random weights) — with the FP8 round trip of o before wo_a on, as the
     official (engine default off: its effect reported apart)
  4. the P811 rule (gumbel.cuh, float64 here): coupled draws accept where the rows agree; emitted == plain decoding
Use: <venv>/bin/python tools/ref/dspark_ref.py --inference <ckpt>/inference --shim <kl>/shim [--anchors 40]
"""
import argparse
import math
import os
import random
import sys
import zlib

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--inference", required=True, help="the checkpoint's inference/ (model.py, kernel.py …)")
ap.add_argument("--shim", required=True, help="the KL kernel shim folder (pure-torch stand-ins of kernel.py)")
ap.add_argument("--anchors", type=int, default=40)
ap.add_argument("--seed", type=int, default=1214)
a = ap.parse_args()

os.environ["KL_KERNELS"] = "torch"
os.environ["KL_OFFICIAL_KERNEL"] = os.path.join(a.inference, "kernel.py")
sys.path.insert(0, a.shim)
sys.path.insert(1, a.inference)
import kernel as K  # noqa: E402  (the shim)
import model as M  # noqa: E402

torch.manual_seed(a.seed)
random.seed(a.seed)
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.bfloat16)
BF, F32 = torch.bfloat16, torch.float32
bad = []


def say(ok, what):
    print(f"[dspark-ref] {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        bad.append(what)


# ---- the small model (every DSpark path of the real one; window 16 to wrap the ring often) -------------------------
WIN, BLOCK, NL = 16, 5, 4
args = M.ModelArgs(max_batch_size=1, max_seq_len=512, temperature=0.0, dtype="bf16", expert_dtype=None, vocab_size=512,
                   dim=256, moe_inter_dim=128, n_layers=NL, n_mtp_layers=3, n_heads=8, n_routed_experts=8,
                   n_activated_experts=2, n_shared_experts=1, score_func="sqrtsoftplus", route_scale=1.5,
                   swiglu_limit=10.0, q_lora_rank=64, head_dim=64, rope_head_dim=16, norm_eps=1e-20, o_groups=4,
                   o_lora_rank=64, window_size=WIN, compress_ratios=(0,) * (NL + 3), kv_source_layers=(),
                   index_source_layers=(), candidate_source_layer=-1, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
                   engram_layer_ids=(), vision_n_layers=0, dspark_block_size=BLOCK, dspark_noise_token_id=3,
                   dspark_target_layer_ids=(1, 2, 3), dspark_markov_rank=32, dspark_n_routed_experts=8,
                   dspark_n_activated_experts=3)
M.world_size, M.rank, M.default_dtype = 1, 0, BF
D, V, H, HD, RD, R = args.dim, args.vocab_size, args.n_heads, args.head_dim, args.rope_head_dim, args.dspark_markov_rank
embed = M.ParallelEmbedding(V, D)
head = M.ParallelHead(V, D)
mtp = [M.DSparkBlock(NL + i, args) for i in range(3)]
for m in mtp:
    m.embed, m.head = embed, head


def init(mod, prefix=""):
    g = torch.Generator().manual_seed((zlib.crc32(prefix.encode()) + a.seed) % (1 << 31))
    for n, p in mod.named_parameters():
        if not p.dtype.is_floating_point:
            continue
        if n.endswith("norm.weight") or n.endswith("kv_norm.weight") or n.endswith("q_norm.weight"):
            v = 1 + 0.1 * torch.randn(p.shape, generator=g)
        elif "hc_" in n and n.endswith("_fn"):
            v = torch.randn(p.shape, generator=g) * 0.02
        elif "hc_" in n and n.endswith("_base"):
            v = torch.randn(p.shape, generator=g) * 0.5
        elif "hc_" in n and n.endswith("_scale"):
            v = 0.5 + torch.rand(p.shape, generator=g)
        elif n.endswith("attn_sink"):
            v = torch.randn(p.shape, generator=g)
        elif n.endswith("bias") or n.endswith("bias_vl"):
            v = torch.randn(p.shape, generator=g) * 0.1
        elif p.dim() == 2:
            v = torch.randn(p.shape, generator=g) / math.sqrt(p.shape[1])
        else:
            v = torch.randn(p.shape, generator=g)
        p.data.copy_(v.to(p.dtype))


init(embed, "embed"), init(head, "head")
for i, m in enumerate(mtp):
    init(m, f"mtp{i}")
head.weight.data *= 4.0  # logits with a spread (sharper rows)

S, T = 40, 4 * a.anchors + 12           # prompt rows, decode positions
toks = torch.randint(0, V, (S + T + 8,))
mh = (torch.randn(1, S + T + 8, 3 * D) * 1.0).to(BF)   # main_hidden of every position (the target's)

# ---- the official run: prefill seed, then one decode call a position ------------------------------------------------
off = {}
h, main_x = mtp[0].forward_embed(mh[:, :S], toks[S:S + 1])
pre = M.make_identity_pre_mix(h, 4)
for layer in mtp:
    h, pre = layer(h, 0, pre, main_x)
for p in range(S, S + T):  # Transformer.forward_spec at start_pos p (the token at p + 1, main_hidden of p)
    h, main_x = mtp[0].forward_embed(mh[:, p:p + 1], toks[p + 1:p + 2])
    pre = M.make_identity_pre_mix(h, 4)
    for layer in mtp:
        h, pre = layer(h, p, pre, main_x)
    off[p + 1] = mtp[-1].forward_head(h, pre, toks[p + 1:p + 2])  # anchor p + 1: the block's row 0 position


# ---- the engine form (dspark.h) -------------------------------------------------------------------------------------
RING = WIN + 64
INV = (1.0 / torch.pow(  # dsp_rope_inv: fp32 1 / 10000^(2i / 64)
    torch.tensor(10000.0, dtype=F32), torch.arange(0, RD, 2, dtype=F32) / RD)).to(F32)


def bfr(x):
    return x.to(BF).to(F32)


def rope(x, pos, back=False):
    """x [..., n] bf16 rows, pos [...] int: the last RD dims as pairs, θ = fl(p · inv) fp32, sincos fp32; bf16 out"""
    y = x.float().clone()
    a_, b_ = y[..., -RD::2], y[..., -RD + 1::2]
    th = pos.to(F32).unsqueeze(-1) * INV
    while th.dim() < a_.dim():
        th = th.unsqueeze(-2)
    c, s = torch.cos(th), torch.sin(th)
    if not back:
        x0, x1 = a_ * c - b_ * s, a_ * s + b_ * c
    else:
        x0, x1 = a_ * c + b_ * s, b_ * c - a_ * s
    y[..., -RD::2], y[..., -RD + 1::2] = bfr(x0), bfr(x1)
    return y.to(BF)


def fp8(x):
    """per 32: e = exp(fl(max(amax, 1e-4) · fl(1/448))) rounded up; q = e4m3(clamp(x / 2^e)) → (q · 2^e as bf16, e)"""
    xf = x.float().unflatten(-1, (-1, 32))
    am = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4) * torch.tensor(1.0 / 448.0, dtype=F32)
    bits = am.view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).int()
    s = torch.ldexp(torch.ones_like(am), e.float())
    q = (xf / s).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * s).flatten(-2).to(BF), e.squeeze(-1)


class Ring:
    """a stage's ring rows (dequantized values) with the position each row was written for"""
    def __init__(self):
        self.v = torch.zeros(RING, HD, dtype=BF)
        self.tag = [-1] * RING

    def put(self, pos, row):
        self.v[pos % RING], self.tag[pos % RING] = row, pos

    def get(self, pos):
        assert self.tag[pos % RING] == pos, f"ring row of {pos} holds {self.tag[pos % RING]}"
        return self.v[pos % RING]


rings = [Ring() for _ in range(3)]
stale_reads = [0]


def ctx(rows_pos, mhr):
    """context rows: main_x = main_norm(main_proj(mh)) → per stage kv_norm(wkv) → rope(pos) → FP8 → the ring"""
    # main_proj's range rule (dspark.h dsp_main_in; the pack's EXL3 main_proj takes fp16): x / 2^k in, · 2^k out
    k = torch.ceil(torch.log2(mhr.abs().amax(-1, keepdim=True).float() / 65504.0)).clamp_min(0)
    sk = torch.exp2(k).to(mhr.dtype)
    mx = mtp[0].main_norm(mtp[0].main_proj(mhr / sk) * sk)
    for st, ring in zip(mtp, rings):
        kv = st.attn.kv_norm(st.attn.wkv(mx))
        kv = rope(kv, torch.tensor(rows_pos))
        kq, _ = fp8(kv)
        for i, p in enumerate(rows_pos):
            ring.put(p, kq[i])


def attn_rows(st, ring, x, anchor, fp8_o):
    """DSparkAttention in the engine's form: x [5, D] (the attn_norm'd block rows) → [5, D]"""
    at = st.attn
    pos = torch.arange(anchor, anchor + BLOCK)
    q = at.wq_b(at.q_norm(at.wq_a(x))).unflatten(-1, (H, HD))
    q = rope(q, pos)
    kv = rope(at.kv_norm(at.wkv(x)), pos)
    kb, _ = fp8(kv)
    n = min(WIN, anchor)
    r0 = anchor - n
    keys = [ring.get(r0 + ((s - r0) % WIN)) for s in range(n)] + [kb[j] for j in range(BLOCK)]
    kv_all = torch.stack(keys)                                         # [n + 5, HD] bf16 (official index order)
    idx = torch.arange(n + BLOCK, dtype=torch.int32).view(1, 1, -1).expand(1, BLOCK, -1).contiguous()
    o = K.t_sparse_attn(q.unsqueeze(0), kv_all.unsqueeze(0), at.attn_sink, idx, at.softmax_scale)[0]
    o = rope(o, pos, back=True)
    o = o.view(BLOCK, at.n_local_groups, -1)
    if fp8_o:
        K.t_act_quant(o, 32, "ue8m0", torch.float8_e8m0fnu, True)
    wo_a = at.wo_a.weight.view(at.n_local_groups, at.o_lora_rank, -1)
    o = torch.einsum("sgd,grd->sgr", o, wo_a)
    return at.wo_b(o.flatten(1))


def draft(anchor, last, fp8_o=True, temp=0.0, seed=0):
    """the engine's draft call for one sequence → (drafts [5], logits [5, V] after the Markov biases, conf [5])"""
    ids = torch.tensor([last] + [args.dspark_noise_token_id] * (BLOCK - 1))
    e = embed(ids).unsqueeze(0)                                        # [1, 5, D]
    x = e.unsqueeze(2).repeat(1, 1, 4, 1)                              # R = [e, e, e, e]
    pre = torch.zeros(1, BLOCK, 4, dtype=F32)
    pre[..., 0] = 1.0
    for st, ring in zip(mtp, rings):                                   # Block.forward (970–996), our attention
        res = x
        ap_, apo, acm = st.hc_mixes(x, st.hc_attn_fn, st.hc_attn_scale, st.hc_attn_base)
        y = st.attn_norm(st.hc_pre(x, pre))
        y = attn_rows(st, ring, y[0], anchor, fp8_o).unsqueeze(0)
        x = st.hc_post(y, res, apo, acm)
        res = x
        fp_, fpo, fcm = st.hc_mixes(x, st.hc_ffn_fn, st.hc_ffn_scale, st.hc_ffn_base)
        y = st.ffn(st.ffn_norm(st.hc_pre(x, ap_)), None)
        x = st.hc_post(y, res, fpo, fcm)
        pre = fp_
    last_st = mtp[-1]
    ol = last_st.hc_pre(x, pre)[0]                                    # [5, D] bf16
    base = head(last_st.norm(ol), full_logits=True)                    # [5, V] fp32
    E, W = last_st.markov_head.embed.weight, last_st.markov_head.head.weight
    out, prev, lg, prevs = [], last, base.clone(), []
    for i in range(BLOCK):
        prevs.append(prev)
        lg[i] += E[prev].float() @ W.float().t()
        if temp > 0:
            tok = gumbel_draw(lg[i], temp, seed, anchor + 1 + i)
        else:
            tok = int(lg[i].argmax())
        out.append(tok)
        prev = tok
    cw = last_st.confidence_head.proj.weight.float().view(-1)
    conf = torch.stack([(cw * torch.cat([ol[i].float(), E[prevs[i]].float()])).sum() for i in range(BLOCK)])
    return out, lg, conf


# ---- P811 (gumbel.cuh) in float64 -----------------------------------------------------------------------------------
M32 = 0xFFFFFFFF


def philox(seed, ctr, j, tag):
    c0, c1, c2, c3 = ctr & M32, ctr >> 32, j, tag
    k0, k1 = seed & M32, seed >> 32
    for _ in range(10):
        p0, p1 = 0xD2511F53 * c0, 0xCD9E8D57 * c2
        c0, c1, c2, c3 = ((p1 >> 32) ^ c1 ^ k0) & M32, p1 & M32, ((p0 >> 32) ^ c3 ^ k1) & M32, p0 & M32
        k0, k1 = (k0 + 0x9E3779B9) & M32, (k1 + 0xBB67AE85) & M32
    return c0 | c1 << 32


_gcache = {}


def f32_int(n):
    """a positive integer rounded to fp32 (24 significant bits, ties to even), exactly"""
    s = n.bit_length() - 24
    if s <= 0:
        return float(n)
    q, r, h = n >> s, n & ((1 << s) - 1), 1 << (s - 1)
    q += r > h or (r == h and q & 1)
    return float(q << s)


def gnoise(seed, ctr):
    """g_v = −log2(E_v), E_v = −log1p(−d) (U ≥ 2^63) or −ln d, d = fl32((U << 1) | 1) · 2^-65 (gumbel.cuh)"""
    key = (seed, ctr)
    if key not in _gcache:
        U = [philox(seed, ctr, v, 2) for v in range(V)]
        d = torch.tensor([f32_int(((x << 1) | 1) & 0xFFFFFFFFFFFFFFFF) * 2.0 ** -65 for x in U], dtype=torch.float64)
        hi = torch.tensor([x >> 63 for x in U], dtype=torch.bool)
        e = torch.where(hi, -torch.log1p(-d), -torch.log(d))
        _gcache[key] = -torch.log2(e)
    return _gcache[key]


def gumbel_draw(row, temp, seed, ctr):
    s = row.double() * (1.4426950408889634 / temp) + gnoise(seed, ctr)
    return int(s.argmax())


# ---- run: rounds with random accepts; the official's drafts at each anchor ------------------------------------------
ctx(list(range(S + 1)), mh[0, :S + 1])  # the prompt's rows and the first token's row (the official's p = S call)
anchor, n_cmp, dr_same, worst_l, worst_c, fp8_ok, rope_ok = S + 1, 0, 0, 0.0, 0.0, True, True
worst_l_nofp8 = 0.0
# 2. op checks against the official ops
x = (torch.randn(7, HD) * 3).to(BF)
q_off = x.clone()
K.t_act_quant(q_off, 32, "ue8m0", torch.float8_e8m0fnu, True)
fp8_ok = torch.equal(fp8(x)[0].view(torch.int16), q_off.view(torch.int16))
fc = M.precompute_freqs_cis(RD, 512, 0, args.rope_theta, args.rope_factor, args.beta_fast, args.beta_slow)
xr = (torch.randn(300, 8, HD) * 3).to(BF)
y_off = xr.clone().unsqueeze(0)
M.apply_rotary_emb(y_off[..., -RD:], fc[:300])
y_eng = rope(xr, torch.arange(300))
n_rope = int((y_eng.view(torch.int16) != y_off[0].view(torch.int16)).sum())
ulp = ((y_eng.float() - y_off[0].float()).abs() / y_off[0].float().abs().clamp_min(1e-30)).max().item()
rope_ok = ulp <= 2 ** -7 and n_rope <= y_eng.numel() // 1000
say(fp8_ok, "FP8 rows (E4M3 + UE8M0 / 32) == the official act_quant in place, bitwise")
say(rope_ok, f"RoPE == apply_rotary_emb: {n_rope} of {y_eng.numel()} bf16 values differ (by one bf16 ulp at most: the "
    "fp32 complex product's last bit — positions 0 … 299)")
n_exact, n_close = 0, 0
while anchor < S + T - 6 and n_cmp < a.anchors:
    last = int(toks[anchor])
    d, lg, cf = draft(anchor, last, fp8_o=True)
    do, lo, co = off[anchor]
    do = do[0, 1:].tolist()
    n_cmp += 1
    dr_same += d == do
    rel = ((lg - lo[0]).abs().max() / lo[0].abs().max()).item()
    n_exact += rel == 0.0
    n_close += rel < 5e-2 and (cf - co[0]).abs().max().item() < 5e-2
    worst_l, worst_c = max(worst_l, rel), max(worst_c, (cf - co[0]).abs().max().item())
    d2, lg2, _ = draft(anchor, last, fp8_o=False)
    worst_l_nofp8 = max(worst_l_nofp8, ((lg2 - lo[0]).abs().max() / lo[0].abs().max()).item())
    # a verify of k drafts, n kept: rows anchor … anchor + k written (rejected rows with garbage main_hidden)
    k = random.randint(0, 5)
    n = random.randint(0, k)
    rows = list(range(anchor, anchor + k + 1))
    mhr = mh[0, anchor:anchor + k + 1].clone()
    mhr[n + 1:] = (torch.randn(k - n, 3 * D) * 3).to(BF)   # rows past the kept ones: other tokens' hidden
    ctx(rows, mhr)
    # the next anchor is the last kept position + 1 (rows anchor … anchor + n hold the kept positions' hidden)
    anchor += n + 1
say(True, f"ring reads: every window row read was written for its position ({n_cmp} drafts, rejected rows rewritten "
    "before any read)")
say(dr_same >= n_cmp - max(1, n_cmp // 20), f"drafts (T 0) == the official at {dr_same}/{n_cmp} anchors")
say(n_close >= n_cmp - max(1, n_cmp // 10), f"logits / confidences: bit-equal at {n_exact}/{n_cmp} anchors, within 5e-2 at "
    f"{n_close}/{n_cmp} (worst rel {worst_l:.2e}, conf |Δ| {worst_c:.2e}: a RoPE last-bit difference through the MoE's "
    f"routing on random weights) — FP8 round trip of o on, as the official; without it (the engine's wo_a) "
    f"worst logits rel {worst_l_nofp8:.2e} on these random weights")

# 4. P811: coupled draws on rows that agree up to noise — emitted tokens == plain decoding, matches where p ≈ q
g = torch.Generator().manual_seed(7)
same, tot, same_ind = 0, 0, 0
for t in range(200):
    p = torch.randn(V, generator=g) * 2.5
    q = p + torch.randn(V, generator=g) * 0.3            # a drafter row close to the target's
    T_ = [0.7, 1.0, 1.3][t % 3]
    tp = gumbel_draw(p, T_, 99, 1000 + t)
    tq = gumbel_draw(q, T_, 99, 1000 + t)
    ti = gumbel_draw(q, T_, 98, 1000 + t)                # independent noise
    same += tp == tq
    same_ind += tp == ti
    tot += 1
say(same > same_ind, f"P811 coupling: draft == target draw {same}/{tot} with the shared noise vs {same_ind}/{tot} with "
    "independent noise (rows p, q = p + N(0, 0.3²))")
# the emitted stream of coupled rounds == plain decoding (the target's draws at each position), whatever the drafts
seq_plain, seq_round, pos = [], [], 500
rows = [torch.randn(V, generator=g) * 2 for _ in range(60)]
for i in range(60):
    seq_plain.append(gumbel_draw(rows[i], 1.0, 5, pos + i))
i = 0
while i < 60:
    k = min(random.randint(0, 5), 59 - i)
    drafts = [gumbel_draw(rows[i + j] + torch.randn(V, generator=g) * 0.5, 1.0, 5, pos + i + j) for j in range(k)]
    drawn = [gumbel_draw(rows[i + j], 1.0, 5, pos + i + j) for j in range(k + 1)]
    nacc = 0
    while nacc < k and drawn[nacc] == drafts[nacc]:
        nacc += 1
    seq_round += drafts[:nacc] + [drawn[nacc]]
    i += nacc + 1
say(seq_round == seq_plain, f"P811 rounds emit plain decoding's tokens ({len(seq_plain)} positions, random drafts)")
print(f"[dspark-ref] {'all passed' if not bad else 'FAILED: ' + '; '.join(bad)}")
sys.exit(1 if bad else 0)
