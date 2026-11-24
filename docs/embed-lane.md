# The embeddings lane: pplx-embed v1 0.6B on the CPU, beside every lane

Perplexity's `pplx-embed-v1-0.6b`, 0.6B in float32 with mean pooling, served by Hugging Face's
text-embeddings-inference (TEI) on the CPU, on a port of its own (30028) and on 127.0.0.1 alone, answering
`/v1/embeddings` in the OpenAI shape. It is a lane beside every lane, like the
[speech lane](speech-lane.md): its engine never touches the GPU, so it runs beside whichever lane serves,
its Load stops nothing, and nothing stops for it. The need it serves is an indexing service (discussion #69:
one embedding at the start of a task, the queries of an agent beside it), for which the CPU's throughput is
enough, and a GPU engine would contend with generation.

## Why this model, and why TEI

The model's own card documents the engine ("Text Embeddings Inference v1.9.2+ is required"), and TEI's
candle backend serves the pplx architecture natively (`backends/candle/src/models/pplx1.rs` at v1.9.4):
bidirectional attention read from the config, mean pooling imposed, the embeddings returned
normalized (floats of norm 1, measured on the box: the model's int8 is its ONNX export's own output,
not what TEI serves). vLLM does not know the architecture, and llama.cpp's converter refuses it (issue
llama.cpp 20055, closed as not planned): the community GGUF conversions record the causal Qwen3
attention, which embeds wrong vectors unless llama-server is told otherwise with
`--override-kv qwen3.attention.causal=bool:false`.

## The GPU path: not yet

x42en asked for this lane in [discussion #69](https://github.com/hasso5703/alzeo/discussions/69), with the
model he indexes with, and then published how he serves it on the GPU of his own GB10 (2026-11-19):
llama.cpp's server, on the image the repo pins for its llama.cpp lanes (b12316), the F16 GGUF of
bowang0911's conversion (`bowang0911/pplx-embed-v1-0.6b-gguf` at `ab95a3d1`), and the override above,
which is his finding. His measures, on his box: cosine 0.58 against TEI without the override, 0.9994
with it, about 20,000 tokens/s in 2.6 GB at an 8K context, and a chat decode slowed by 19 % beside one
batch of embeddings (39 % beside four). The project answered there on 2026-11-23 that this path would
become the lane "if it holds".

On the reference box, on 2026-11-24, it does not hold yet:

- **A request of several texts came back with every value of every vector null** (NaN, which JSON
  writes null), with his flags as published, with `-fa off` and with `-np 1`. The same texts sent one
  by one came back finite and of norm 1, but for one of the ten, null alone too.
- **A new CUDA context beside the 27B that serves failed at its start** when the memory was
  fragmented: llama-server stopped on "CUDA error: out of memory" in `ggml_cuda_init`, and the kernel
  logged NV_ERR_NO_MEMORY from `kgrctxAllocMainCtxBuffer`, the case
  [the NVRM line that looks like a cause](engine-restarts.md) describes.

So the lane serves TEI on the CPU, as that answer provided for, and the GPU path is not yet a lane.

## Why no key, and why through the proxy

TEI 1.9.4 writes its whole argument list to the journal at start (`router/src/main.rs`, `api_key`
unredacted), so no key is passed to it, and it listens on 127.0.0.1 alone: the only door to it from the
network is the [keepalive proxy](operations.md) on :30001, which checks the box's key on `/v1/embeddings`
as on every client route, and relays it to the lane only while its unit is active: a stopped lane
leaves the route to the text engine, whose own answer is a 400 (measured in the lane's proof, before
the lane and after its stop alike), and the 503 `engine_unavailable` is the unit active with its
engine not answering yet (a start on its way), never a stopped lane. The proxy reads the lane's port from
its unit, so an `EMBED_PORT` the installer took is followed. Clients keep one base URL and one key, the box's,
for chat and embeddings alike; `/v1/models` is unchanged and names no embeddings model. Programs on the
box reach the engine directly on its port, with no key, as they do the speech lane's routes.

## Installing, loading, removing

It is installed by default and prepared at its first Load, as the image lane and the video lane are: a
plain `./install.sh` puts its unit in (the lane's proof received 11 MB and added nothing to the
Hugging Face cache, the 27B's unit untouched), and its first Load pulls TEI's image (about 120 MB to
download, compressed: its registry's manifest) and fetches the model (about 2.4 GB in float32), then
enables it at boot and starts it, with no sudo and nothing stopped: the 27B answered all through that
Load in the proof (whose box already held the image and the model, from the trial of 2026-11-19: the
download itself has not been measured on the box yet). `./install.sh
--with-embeddings` installs it whole now and proves it, and `--no-embeddings` leaves it out of the
run that passes it. A 64 GB DGX Spark refuses it, as every lane never run on one (boxmem.py): no run
of it beside Bolt's share of a 64 GB box was measured.

```bash
./prepare-lane.sh embeddings        # TEI's image and the model, with no sudo (the cockpit's first Load runs it)
./install-embeddings.sh --uninstall  # its unit and its container; the model and the image stay, said
```

## Memory: capped by its cgroup, pinned to the A725 cores

Its 2.22 GB of fp32 weights and its runtime sit in host memory, inside the cap its unit's cgroup sets
(`--memory` and `--memory-swap` equal, 7680m at this pin): a batch whose
attention cost grows past the cap kills this container alone, never the box. Its CPUs are the A725
cores (`--cpuset-cpus 0-4,10-14`, read from lscpu: the ten cores at 2.8 GHz), never the X925 the text
engines' busy threads run on, and `--max-batch-tokens` (2048, measured: 399 tokens/s on those cores,
a death at 32768) bounds one batch's tokens: an input longer than it is truncated (TEI's
`--auto-truncate`), which an indexing chunk rarely is. `EMBED_MEMORY`, `EMBED_CPUS` and
`EMBED_MAX_BATCH_TOKENS` are the pins of `install-embeddings.sh`.

## Measured on the box (the lane's proof, 2026-11-20)

Every figure below is the proof's own (`~/qa-tools/preuves/v1560/preuve.log`), the trial of
2026-11-19 beside it where said. Both ran TEI's ORT backend on the model's ONNX export, not the
engine this lane runs now: the trial served a snapshot that held the ONNX files, and the proof's
unit named the repository, which TEI fetched from the Hub at each start (its journal: the three
ONNX files, then "batch size > 8", the ORT backend's bound), the mounted cache unread. Since the
review of v1.60.0 the unit names the pinned snapshot by its path and TEI's candle backend serves
the safetensors the Load fetched, offline: its throughput, its memory and its vectors against the
ONNX reference are to be measured again on the box before this version is released, and
`EMBED_MEMORY` with them.

- **Vectors.** Ten texts through the proxy came back as 1024-dimension vectors of norm 1, cosine
  1.0 with the trial's ONNX reference (min and median both 1.0). An input of 2107 tokens was
  truncated at the 2048 bound and still returned 1024 dimensions.
- **Throughput.** 64 chunks of 512 tokens through 4 concurrent requests ran at 384 tokens/s, the
  A725 cores at 64 °C (they were at 63 °C when it started).
- **Memory.** The cgroup held 5298 MiB at rest and peaked at 5304 MiB over the lane's whole life,
  its Load included; `EMBED_MEMORY` (7680m) is that peak plus 2 GiB of margin, rounded up to
  the 512 MiB step (7352 MiB becomes 7680 MiB).
- **Beside the 27B.** The 27B answered all through the lane's Load, and its unit was untouched by
  the install.
- **Stopped and removed.** Stopped from the cockpit, the lane left the proxy answering
  `/v1/embeddings` exactly as before it (the text engine's 400, the same as before the lane);
  uninstalled, its image and its model stay for the next
  Load.

## The pins

The image is pinned by its digest (the arm64 build: `cpu-1.9.4` is amd64 only), the model at its revision,
each file by its sha256 (the safetensors) or its git oid (the small files), the way the speech lane pins
its GGUF. `check-pins.sh` asks the Hub's LFS pointers every day.

| what | pinned |
|---|---|
| the image | `ghcr.io/huggingface/text-embeddings-inference@sha256:798cd761...` (cpu-arm64-1.9.4) |
| the model | `perplexity-ai/pplx-embed-v1-0.6b` at `2c4d510dd4a732063c31a0f70193e35067b51fd8`, float32, 1024 dimensions |

## What the cockpit shows

The Lanes view carries its card, **pplx-embed v1 0.6B**, with Load like the other lanes on demand. Its
state is TEI's own `/health`, which the cockpit does not even ask: the card says ready when the unit runs,
stopped when it does not, with no boot to parse and no belt to feed. Its Load prepares what it lacks,
puts an update that waited in place, then enables it at boot and starts it: no switch drives it, and the
lane that serves serves throughout. Its journal is one button away, as any lane's.

## Limits

- **No chat route**: it serves embeddings alone, so no served name in opencode and no proxy ceiling; the
  proxy relays `/v1/embeddings` and nothing else of it.
- **One embedding model**: the lane serves pplx-embed v1 0.6B and no other; a second model is a second
  lane's question, not a target of this one.
