# The embeddings lane on the GPU: Text Embeddings Inference, candle on CUDA

Upstream v1.60.0 serves Perplexity's `pplx-embed-v1-0.6b` with Hugging Face's Text Embeddings
Inference on the CPU ([docs/embed-lane.md](embed-lane.md)). This branch keeps the same lane, the
same model and the same TEI release, and moves its backend to the GPU: TEI's candle/CUDA build for
ARM64. `./embed-gpu-install.sh` installs it as the lane's unit (`qwen38-embed.service`), on the
lane's port (30028) and behind the proxy's `/v1/embeddings` and the box's key. Re-running
`./install-embeddings.sh` puts the CPU engine back.

The GPU engine is measured on the test box (`nuk`, 2026-12-02) at **9,000 tokens/s** for 512-token
chunks against **400** on the CPU lane, with every vector finite and a cosine of **0.99999**
against the CPU lane. It starts in 13 s and holds 2.7 GB on the GPU (2.2 GB of float32 weights and
the CUDA context) and 1.65 GB of host memory inside an 8 GB cgroup.

## What the lane runs

The model's own configuration, read in its pinned snapshot:

| fact | value |
|---|---|
| architecture | `PPLXQwen3Model`, `use_bidirectional_attention: true` |
| hidden size / layers | 1024 / 28 |
| pooling | mean (`1_Pooling/config.json`: `pooling_mode_mean_tokens: true`) |
| dtype | `float32` (the model card's requirement) |
| maximum input | 32,768 tokens; the lane serves 2,048-token batches, as upstream's CPU lane |
| ONNX export | `onnx/model.onnx` + two external-data files (the CPU/ORT backend) |
| safetensors | `model.safetensors`, 2.38 GB (the candle backend) |

The two backends are the same TEI release, 1.9.4:

| | CPU lane (upstream) | GPU lane (this branch) |
|---|---|---|
| image | `text-embeddings-inference@sha256:798cd761...` (`cpu-arm64-1.9.4`) | `text-embeddings-inference@sha256:a8f7f1b3...` (`121-1.9.4`, ARM64, CUDA 12.9.1) |
| backend | ONNX Runtime, or candle if ORT does not start | candle on CUDA |
| model files | ONNX export first, safetensors fallback | safetensors |
| command | `--dtype float32 --pooling mean --max-batch-tokens 2048` | same |
| network | `--hostname 127.0.0.1`, no key | same |
| measured | 381 to 403 tokens/s, 16 x 512 | 8,569 to 9,157 tokens/s, same inputs |

The GPU image's log says `Starting Pplx1 model on Cuda(CudaDevice(DeviceId(1)))`: candle's own
`pplx1.rs` implements the bidirectional PPLX encoder, so no attention override or custom GGUF is
involved. The model, its revision, its tokenizer and its pooling are exactly the CPU lane's.

## Measured on `nuk`, 2026-12-02

Both lanes served the same snapshot, with `float32`, mean pooling and 2,048-token batches. The CPU
lane ran on the ten A725 cores; the GPU lane beside the Flash-Next FP4-Local lane.

| request | CPU lane | GPU lane |
|---|---:|---:|
| 8 chunks of ~750 tokens | 10.0 s, 384 tokens/s | 0.42 s, 9,157 tokens/s |
| 16 x 512 tokens | 12.8 s, 403 tokens/s | 0.60 s, 8,569 tokens/s |
| 16 x ~128 tokens, the unit's CPU pinning | not measured | 0.285 s, 7,361 tokens/s |
| 32 x 512 tokens | not measured | 1.15 s, 9,041 tokens/s |
| 4 concurrent requests of 8 x 512 | not measured | 1.09 s, 9,133 tokens/s |
| 40 random paragraphs, one per request | all finite | all finite |
| cosine GPU vs CPU, same short text | — | 0.99999 |

The 7,361 tokens/s row is the same docker command the unit runs, with tokenisation pinned to
the ten A725 cores (`--cpuset-cpus 0,1,2,3,4,10,11,12,13,14`); the other GPU rows used all 20
cores. The GPU lane's `text-embeddings-router` process held 2,683 MiB of device memory (the VLLM text
lane beside it held 94,320 MiB) and its container held 1.65 GiB of host memory. A 16 GB cap
measured 10.28 %; the unit uses 8 GB, which leaves room for tokenisation and the CUDA runtime.

## Beside the 27B lane on `nuk`, 2026-12-02

This is the maintainer's own condition: the lane started after `qwen38-sglang.service`
(Qwen3.8 27B, 91,402 MiB of device memory) was already serving. TEI's candle context took its
2,683 MiB next to it and started in 22 s, with no CUDA out-of-memory. The installer's own proof
ran in this state: two short vectors and 8 chunks of 3,840 tokens, 0 null, and the proxy route
answered 200.

| condition | chat decode | change |
|---|---:|---:|
| chat alone | 18.83 tokens/s | — |
| chat + one 16 x 512 embedding request | 19.13 tokens/s | +1.6 % (within run-to-run noise) |
| chat + four concurrent 8 x 512 requests | 17.29 tokens/s | -8.2 % |

The embedding lane alone did 7,701 tokens/s on 16 x 512 and 9,230 tokens/s on four concurrent
8 x 512. While the 27B decoded, the same loads did 4,239 and 4,323 tokens/s, all vectors finite.
The lane is installed and enabled as `qwen38-embed.service`; it was left stopped by the installer
because the previous embedding lane was stopped, then started by the operator.

## Beside Flash-Next on `nuk`, 2026-12-02

The GPU lane ran on :30029 beside the box's `qwen3.8-flash-next-fp4` lane (vLLM,
`qwen38-flash-local.service`, 93,280 MiB of device memory) while a 256-token chat completion
decoded. Three runs per condition, median:

| condition | chat decode | change |
|---|---:|---:|
| chat alone | 40.35 tokens/s | — |
| chat + one 16 x 512 embedding request | 36.04 tokens/s | -10.7 % |
| chat + four concurrent 8 x 512 requests | 34.98 tokens/s | -13.3 % |

The embedding lane alone did 8,194 tokens/s on 16 x 512 and 9,415 tokens/s on four concurrent
8 x 512. While the chat decoded, the same loads did 4,386 and 4,471 tokens/s, all vectors finite.
The impact is smaller than the llama.cpp path measured on the reference box (-19 % and -39 %),
but it is the same shape: background indexing pays in chat decode, not in correctness.

## Why not llama.cpp

The community F16 GGUF of `bowang0911` records causal Qwen3 attention, so llama.cpp needs
`--override-kv qwen3.attention.causal=bool:false` and `--pooling mean`. With those, the reference
box measured about 20,000 tokens/s and a cosine of 0.9994 against TEI, but the GPU path returned
null vectors on `nuk`: 39 of 40 realistic paragraphs, 8 of 8 chunks of ~750 tokens, and 32 of 32
short texts in one 768-token batch. Short inputs sometimes passed, which is why the original
short smoke test did not catch it. The maintainer reproduced the same failure on an ASUS GX10 with
`-fa off` and `-np 1`, and llama.cpp's converter still refuses `PPLXQwen3Model`
(`ggml-org/llama.cpp#20055`, closed as not planned). The GGUF path is kept only in the branch's
history (`backup/pre-v1.60.0-feat-embedding-lane`); it is not the deployment.

TEI's candle backend knows the architecture natively, which is why the official CPU lane already
lists it as the fallback. On ARM64 it can use the GPU without changing the model or the vector.

## Installing, proving, reverting

```bash
./embed-gpu-install.sh                 # install/update, prove, leave the lane as it was
./embed-gpu-install.sh --start         # install and keep it running
EMBED_BOOT=1 ./embed-gpu-install.sh    # start it with the box
./embed-gpu-install.sh --no-smoke      # skip the proof, only to debug the engine
./embed-gpu-install.sh --uninstall     # remove the unit; the image and the model stay
```

The installer fetches the model with `./install-embeddings.sh --fetch` when the cache is short,
pulls the ARM64 CUDA image if it is absent, and clears the old `embed.conf` drop-in and
`launch-embed.sh` from the first GPU deployment (that drop-in pinned the lane's old port, 30026).
It saves the unit it replaces and restores it if the proof fails.

The proof starts the unit and asks:

1. two short texts: two finite 1024-dimension vectors of norm 1;
2. eight ~750-token chunks: eight finite vectors, the case the llama.cpp path failed;
3. if a TEI lane was running before, the cosine of the same short text against its vector, which
   must be above 0.999;
4. through the proxy, with the box's key, one finite vector. A 404 there means the deployed proxy
   predates the embeddings route: run `./install.sh` from v1.60.0 or later.

If any of these fails, the previous unit is restored and the installer stops. It never enables a
broken engine at boot.

## Pins

| what | pinned |
|---|---|
| engine | `ghcr.io/huggingface/text-embeddings-inference@sha256:a8f7f1b33b18a8a8d87b9f16268803ce83c9b4dd33fc05424b3b5375bf18c85c` (ARM64, tag `121-1.9.4`) |
| model | `perplexity-ai/pplx-embed-v1-0.6b` at `2c4d510dd4a732063c31a0f70193e35067b51fd8` |
| model files | the upstream installer's own pins: `model.safetensors`, the tokenizer files, `config.json`, `1_Pooling/config.json` |
| dtype / pooling | `float32`, `mean` |
| batch | `--max-batch-tokens 2048` |

The GPU image tag `121-1.9` and `121-1.9.4` resolve to the same digest on the registry; the
installer pins the digest, not the tag. TEI v1.9.4 is the release that merged the ARM64 CUDA
build and the `sm_121` (DGX Spark GB10) target ([#840](https://github.com/huggingface/text-embeddings-inference/pull/840)),
and the model card documents the same GPU recipe (`--gpus all --shm-size 1g`,
`--dtype float32`). The unit carries `--shm-size 1g` for that reason.

The batch limit is deliberately the lane's 2,048 tokens, not the 16,384 the model card suggests
for a large GPU: a test run with `--max-batch-tokens 16384` failed its warmup on `nuk` (the GPU
memory is shared with the text lane), while 2,048 measured 9,041 tokens/s on 32 x 512 and 8,192
measured 7,834. Raising it is an operator's choice, not the default.

## The test server

`nuk` now runs upstream v1.60.0 with the CPU lane on :30028 behind a working proxy. The GPU engine
above was tested beside Flash-Next on the same box and returned to the CPU lane afterwards. The
old llama.cpp deployment (unit on :30026, key file, old drop-in) is what the installer cleans up;
its GGUF remains in `~/.local/share/qwen38-embed/models` and can be deleted once it is no longer
useful.
