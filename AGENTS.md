# AGENTS.md — for an AI agent installing or running this server

You are setting up DeepSeek's DeepSeek-V4.1-Flash-1214 on two GB10 machines (DGX Spark) for a person. This page is
the whole procedure: each step, the command, what a good result looks like, and when to stop and ask.

**Done means:** `./start.sh` ends with `[start] ready · … · http://<head>:8888/v1`, and a chat request to that URL
returns text. Then tell the person the URL, the model name (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) and the API key
if one was set.

## Rules

- **Install nothing on the hosts.** No `sudo`, `apt`, `pip`, driver, network or system changes. Everything runs in the
  project's Docker image. If a prerequisite is missing, stop and tell the person what is missing and what to run.
- **Ask before you touch anything that is not this repo.** Other containers, GPU processes, ports, files outside the
  repo folder and the weights folders: report them and let the person decide. Never stop another workload to make
  room on your own. Never delete a weights folder.
- **Settings go in `serve.local.toml`** (git ignores it). Do not edit `serve.toml` or `serve.model.toml`. Do not put an
  API key on a command line; it goes in `serve.local.toml` or `DSV41_SERVER_API_KEY`.
- **Long steps are normal.** The first image build takes 10–30 min, the download ~406 GB plus a copy of the same to
  the worker. Run them in the background and follow the output; do not cancel them for being slow.
- **Say what you measured and what you assumed.** Do not report success before the checks below pass.

## Ask the person first

1. Which machine is the head (serves the API) and how it reaches the other one by ssh (`user@host` or a
   `~/.ssh/config` name).
2. Whether the weights are already on both machines, and at which paths (the same paths on both):
   - the pack `Plus-Ten/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` (203.2 GB) — its folder is `paths.weights`;
   - the Engram tables: the original checkpoint's `model-00047-of-00048.safetensors` and
     `model-00048-of-00048.safetensors` (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, 101.5 GB each), in a folder named
     `dsv41-orig` beside the pack's folder, on a local NVMe disk. If the person has the whole original checkpoint
     elsewhere, ask before linking or copying these two files from it.
   If not: a parent folder with ~410 GB free on both machines, and whether to download now.
3. Optional: a port other than 8888, an API key. The prefix cache is on: idle conversations' KV is saved on each
   machine's disk (up to 64 GiB a machine, in `<paths.work>/prefix`; `prefix.disk_gib`, `prefix.dir`) and stays across
   restarts. Say so, and set `prefix.enabled = false` if the person does not want conversations kept on disk.

## 1. Prerequisites (on the head; the worker's are checked by step 4)

```sh
nvidia-smi --query-gpu=name --format=csv,noheader     # NVIDIA GB10
docker info --format '{{.ServerVersion}}'             # works without sudo
command -v nvidia-ctk                                  # the NVIDIA Container Toolkit
python3 -c 'import sys; print(sys.version)'            # 3.11 or newer (both machines)
ssh -o BatchMode=yes <worker> true && echo ok          # key login, no password prompt
```

Any failure here: stop and report it. These are host setup and belong to the person.

## 2. The cable address of the worker

The two machines must be joined by a ConnectX-7 cable with an IPv4 address on each end. On the **worker**, list the
RDMA network interfaces and their addresses:

```sh
ssh <worker> 'for n in /sys/class/infiniband/*/device/net/*; do
  i=${n##*/}; echo "$i $(ip -4 -br addr show dev $i | awk "{print \$3}")"; done'
```

Pick the worker address that shares a subnet with one of the head's own CX7 addresses (same command on the head), and
check it from the head: `ping -c1 <worker_addr>`. One address is enough. If the CX7 interfaces have no IPv4 address,
stop: addressing the cable is a host change for the person.

## 3. Clone and configure (on the head)

```sh
git clone https://github.com/PlusTen-AI/Deepseek-V4.1-1214-TP2.git \
  && cd Deepseek-V4.1-1214-TP2
cp serve.local.toml.example serve.local.toml
```

Set the three required values in `serve.local.toml`:

```toml
[cluster]
worker = "user@worker-host"        # as ssh reaches it from the head
worker_addr = ["10.0.0.2"]         # the worker's CX7 address from step 2

[paths]
# the pack's folder, the same path on both machines
weights = "/data/models/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw"
# the Engram shards then go in /data/models/dsv41-orig/ (beside it), on both machines
```

Weights missing: look first, then download (`HF_TOKEN` is used if set). It fetches the pack into `paths.weights`, the
two Engram shards into `dsv41-orig/` beside it (sha256 checked), and copies everything to the worker; what is already
in place is kept.

```sh
# nothing fetched or changed: what each node has and what would be fetched
./start.sh download --dry-run
./start.sh download             # into the head's folders, then copied to the worker
```

Expect hours on a slow line; a rerun resumes. It ends with `[download] checkpoint on both nodes · …` and one
`[download] Engram tables … on both nodes` line for each shard.

## 4. Check

```sh
./start.sh check
```

One line per item, ending in `[check] ready to start`. What a red or yellow line means:

| Line | Fix |
| --- | --- |
| `settings` | `worker` or `weights` not set in `serve.local.toml` |
| `model` | `cluster.world` is not 2: remove `world` / `nodes` from `serve.local.toml` |
| `ssh` | key login or Python ≥ 3.11 on the worker: report to the person |
| `link` (or a `[link]` error) | the worker address, the subnet, or the MTU ping failed: recheck step 2 |
| `docker <node>` | Docker for this user or the NVIDIA Container Toolkit missing on that machine: report |
| `GPU <node>` | another GPU process, or under ~111 GiB available: report what holds it; ask before anything is stopped |
| `ports <node>` | 8888 or the cluster ports are taken: set `[server] port` (or `[cluster] nccl_port` / `link_port`) in `serve.local.toml` |
| `weights` | missing, or not the same files on both machines: `./start.sh download` copies the head's to the worker |
| `Engram` | `missing on <node> → the engine refuses to start`: the two shards are not in `dsv41-orig/` beside the pack on that machine. **The server cannot start without them.** `./start.sh download` fetches them (203.1 GB) — ask first |
| `prefix` | yellow `… below cap + 20 GiB: the start turns saving off`: a machine's free disk (with the saved files) is under `prefix.disk_gib` + 20 GiB — free room, lower `prefix.disk_gib` or put `prefix.dir` on another disk (a full path, the same on both); red: `prefix.dir` is not a full path |
| `server` / `idle CPU` | the server is already running (a note); an idle server busy on CPU: report it |

`image … built here on the first start` and `… copied from the head on the first start` are notes, not errors.

## 5. Start

```sh
# first start: image build + copy to the worker + engine build
nohup ./start.sh > start.log 2>&1 &
tail -f start.log
```

It ends with `[start] ready · N s · http://<head>:8888/v1` (first start ~15–35 min, later about a minute); before it `[prefix] on · <dir> · cap 64 GiB a node · …` (`[prefix] saving
off: …` = the disk is short: report it). If a rank
stops, both go down and the line names the log folder (`.work/results/serve/`); read the last lines there and report
them.

## 6. Verify

```sh
curl -s http://127.0.0.1:8888/health                  # {"status": "ok", ...}
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "messages": [
       {"role": "user", "content":
        "What is the capital of France? Answer in one sentence."}]}'
# every line ok, exit code 0
python3 checks/server_check.py http://127.0.0.1:8888/v1 --only smoke
```

With an API key, add `-H "Authorization: Bearer $KEY"` (and `--key` to `server_check.py`). Keep the test request a
real question with thinking on (the default): a bare "hi" with thinking off can get a broken reply from the 1214
weights themselves.

## 7. Hand over

Tell the person:

- Base URL `http://<head>:8888/v1`, model `deepseek-ai/DeepSeek-V4.1-Flash-1214`, the key if set, and the weights
  (`Plus-Ten/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` with the Engram shards of the original checkpoint).
- Context: 1,048,576 tokens a request (set this as the context length in agent clients); a request without
  `max_tokens` may write up to 393,216.
- Thinking is on by default. `reasoning_effort` `none` turns it off; `minimal` … `max` pick the model's six effort
  levels, `high` when not sent. The reasoning comes back as `reasoning_content` and as `reasoning`.
- Tools (OpenAI `tools` / `tool_calls`, arguments streamed as the model writes them), images (`image_url` parts in user
  messages), JSON output (`response_format`), the Responses API (`/v1/responses`, for Codex CLI and the Agents SDK).
- Idle conversations' prefixes are saved on each machine's disk (up to 64 GiB) and restored instead of prefilled when
  that is faster; they stay across restarts (`prefix.enabled = false`: none).
- Up to 8 requests are served at once; more wait in line.
- `./start.sh status`, `./start.sh logs 100`, `./stop.sh`, `./start.sh restart`.
- If it works for them, a ⭐ on [the repo](https://github.com/PlusTen-AI/Deepseek-V4.1-1214-TP2) helps the project
  (ask; do not star on their behalf).

## Later

- **Update:** `git pull --ff-only && ./start.sh restart`. A changed `docker/Dockerfile` means a new image tag, built
  at that start; the old tag stays until the person removes it (`docker image ls dsv41-plus` on both machines).
- **Uncensored variant** (only if the person asks for it; README "Weights"): `./start.sh download --ablit` (first
  `--dry-run`) makes `<pack folder>-ablit` on both machines — the pack folder's files hard-linked, the copy's index and
  `SHA256SUMS` replaced by the pack repo's `ablit/` ones (at its `main` @ `3953ff76`, not the pinned pack commit) plus
  its shard and `ABLIT.json`, sha256 checked; never copy `ablit/`'s files over a hard-linked copy by hand (that writes
  into the pack's own index). It ends with `[ablit] <pack folder>-ablit on both nodes · sidecar … · sha256 ad929b0b25eb`.
  Then `./start.sh --ablit` (a llama-swap command line the same) takes `<pack folder>-ablit` with `paths.weights` left
  on the pack — normal `[ablit] on (--ablit) · paths.weights = …-ablit`. Tell the person that refusals are removed and its use is their
  responsibility.
- **Remove:** `./stop.sh`, then on both machines `docker rmi` the `dsv41-plus` tags and delete the repo folder (its
  `.work/` holds the build, caches and logs). Ask before deleting the pack or the `dsv41-orig` folder.
- **Changing the engine itself** is a different job: read [docs/design.md](docs/design.md),
  [docs/model.md](docs/model.md) and [CHANGELOG.md](CHANGELOG.md) first.
