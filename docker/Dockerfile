# dsv41-plus image — builds and runs the C++/CUDA engine and its server on GB10 (sm_121a).
# Base (local, nothing pulled): NGC PyTorch 26.07 = CUDA 13.3 · cmake 3.31 · ninja · gcc 13 · NCCL · ibverbs/mlx5 ·
# nsys/ncu · torch/numpy/safetensors (the reference forward of the correctness gate) · CuTe DSL.
# Tag = dsv41-plus:<first 8 of this file's sha256>; a changed file is a new tag, old tags are never overwritten.
FROM nvcr.io/nvidia/pytorch:26.07-py3
LABEL project=dsv41-plus
ENV CUDAARCHS=121a \
    TORCH_CUDA_ARCH_LIST=12.1a \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
# server front: HTTP only, pinned, no dependency resolution — tokenizers, jinja2, pydantic, anyio, click and h11 come
# with the base image
RUN pip install --no-deps fastapi==0.115.6 starlette==0.41.3 uvicorn==0.32.1 deepseek-recipe==0.2.0 && \
    python -c "import fastapi, starlette, uvicorn, deepseek_recipe, tokenizers, jinja2, safetensors"
# P808 tool_grammar (server/grammar.py): xgrammar, vLLM's structured-output backend, for the tool-call grammar —
# pinned as Ergo's image, no dependency resolution: torch, numpy, pydantic, typing_extensions and apache-tvm-ffi come
# with the base image; transformers only because xgrammar imports its tokenizer classes, at 5.17.0 — the newest
# release whose huggingface-hub / tokenizers ranges the base image's (1.24 / 0.23.1) meet, so no base package changes
RUN pip install --no-deps xgrammar==0.2.9 transformers==5.17.0 && \
    python -c "import xgrammar, transformers; xgrammar.GrammarCompiler(xgrammar.TokenizerInfo([b'a', b'b'])); print('xgrammar ok')"
# no NGC banner in docker logs: plain entrypoint
ENTRYPOINT []
WORKDIR /work/src
CMD ["bash"]
