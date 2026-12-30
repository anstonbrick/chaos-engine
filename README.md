# chaos engine

for the low end. this is a fork of `llama.cpp` adding non-AVX2 `SSSE3/SSE4.1/F16C` weight repacking (`Q4_K`, `IQ4_NL`, `MXFP4`) and fused 2-barrier CPU MoE paths so older x86 CPUs (Ivy Bridge / Sandy Bridge Xeons) paired with small GPUs can run hybrid MoE models near DRAM bandwidth limits with zero AVX2/FMA instructions.

## build

```bash
cmake -B build -DGGML_NATIVE=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_CUDA=ON -DGGML_OPENMP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

## run

Qwen4-35B-A3B (`Q4_K_M` + MTP `n=2`):

```bash
./build/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
  -md /path/to/mtp-Qwen4-35B-A3B-Q4_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 2 -ngld 99 \
  -ngl 99 --no-host -fa on -ctk q8_0 -ctv q8_0 -c 32768 -ub 128 -t 10 \
  --n-cpu-moe 29 --lazy-mode off --jinja -np 1
```

Mistral 5 Nano / NemoChonk-Nano-95B-A7B (`MXFP4` + MTP `n=1`):

```bash
./build/bin/llama-server \
  -m /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -md /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --spec-type draft-mtp --spec-draft-n-max 1 -ngld 99 \
  -ngl 99 --no-host -fa on -ctk q8_0 -ctv q8_0 -c 32768 -ub 128 -t 10 \
  --n-cpu-moe 37 -lm none --jinja -np 1
```

`--no-host` is required in CUDA builds so routed experts land in `CPU_REPACK` instead of `CUDA_Host` or `CPU_Mapped`.

## numbers

All numbers below were measured on a Xeon E5-2690 v2 (10 cores, no AVX2/FMA) with 128 GB quad-channel DDR3 ECC and an RTX 3080 10 GB. Qwen4-35B-A3B (`Q4_K_M` + MTP `n=2`) runs at ~60-72 tok/s decode and ~187-207 tok/s prefill out to 57k context. Qwen3.6-35B-A3B (`Q4_K_M` + DFlash `n=3`) runs at ~60-65 tok/s decode. Mistral 5 Nano / NemoChonk-Nano-95B-A7B (native `MXFP4` + `Q8_0`, MTP `n=1`) runs at ~30-32 tok/s decode and ~63 tok/s prefill flat out to 57k context. Qwen3.8-Flash-Next (`Q4_K` + `IQ4_NL`, MTP `n=1`) runs at ~22-25 tok/s decode and ~63 tok/s prefill at 16k context.

## license

Modifications in this repo are licensed under `AGPL-3.0-only` (see `LICENSE`). Upstream `llama.cpp` remains MIT under `licenses/LICENSE-llama.cpp`, and third-party notices stay in `licenses/`.
