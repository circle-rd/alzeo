# pplx-embed v1 0.6B on a DGX Spark (TEI, on the CPU)

Perplexity's `pplx-embed-v1-0.6b`, 0.6B in float32 with mean pooling (1024 dimensions), served by Hugging
Face's text-embeddings-inference on the CPU, on a port of its own (30028) and on 127.0.0.1 alone, answering
`/v1/embeddings` in the OpenAI shape. The proxy on :30001 relays that route with the box's key while the
lane runs, so a client keeps one base URL for chat and embeddings alike. It is a lane beside every lane:
its engine never touches the GPU, so it runs beside whichever lane serves, and its Load stops nothing.
Its licence is MIT.

## One command

```bash
./install.sh --with-embeddings
```

It is installed by default and prepared at its first Load, as the image lane and the video lane are: the
cockpit's Load pulls TEI's image (about 120 MB to download, compressed: its registry's manifest) and
fetches the model (about 2.4 GB in float32), then enables the lane at boot and starts it, while the
27B keeps answering. `--no-embeddings` leaves it
out of the run that passes it. A 64 GB DGX Spark refuses it, as every lane never run on one.

## What the proof measured (2026-11-20)

These figures are TEI's ORT backend on the model's ONNX export, which the proof's unit fetched from the Hub at
each start; the lane now serves the pinned safetensors from the cache with TEI's candle backend, offline, and
they are to be measured again on the box before the release ([the lane's page](../embed-lane.md) says why).

Ten texts through the proxy came back as 1024-dimension vectors of norm 1, cosine 1.0 with the trial's
ONNX reference; an input of 2107 tokens was truncated at the 2048 bound. The throughput measure (64
chunks of 512 tokens, 4 concurrent requests) ran at 384 tokens/s, the A725 cores at 64 °C. The cgroup
held 5298 MiB at rest and peaked at 5304 MiB over the lane's whole life, its Load included: the cap
(7680m) is that peak plus 2 GiB of margin, rounded up to the 512 MiB step (7352 MiB becomes
7680 MiB). Stopped, the lane leaves the proxy answering
`/v1/embeddings` as before it; uninstalled, its image and its model stay.

## What it is good at

Embeddings for an indexing service beside the lane that serves (discussion #69): one embedding at the
start of a task, the queries of an agent beside it, on the CPU, contending with no generation. The model's
own card documents the engine, and TEI's candle backend serves the pplx architecture natively.

The GPU path is not yet the lane: x42en asked for the lane in discussion #69, with this model, and serves it with llama.cpp on the GPU of his own GB10, from the F16 GGUF
of bowang0911's conversion and with `--override-kv qwen3.attention.causal=bool:false`, his finding (cosine
0.9994 against TEI with it, 0.58 without, his measures). On the reference box it does not hold yet: a
request of several texts came back with every value null, and a new CUDA context beside the 27B failed at
its start with "CUDA error: out of memory" when the memory was fragmented ([the lane's page](../embed-lane.md)
says more).

## In the repo

- [docs/embed-lane.md](../embed-lane.md), the lane's page: its port, its cgroup cap and its cpuset, its
  pins, and why no key is passed to its engine
- [install-embeddings.sh](../../install-embeddings.sh), its pins (the image by digest, the model at its
  revision), its port and the flags its unit passes TEI
