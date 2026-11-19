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
cockpit's Load pulls TEI's image (about 120 MB to download, compressed: measured from its
registry's manifest), fetches the model (about 2.4 GB), then enables the lane at
boot and starts it. `--no-embeddings` leaves it out of the run that passes it. A 64 GB DGX Spark holds it.

## What it is good at

Embeddings for an indexing service beside the lane that serves (discussion #69): one embedding at the
start of a task, the queries of an agent beside it, on the CPU, contending with no generation. The model's
own card documents the engine, and TEI's candle backend serves the pplx architecture natively; the
conversions that exist for other engines force the causal Qwen3 attention, which embeds wrong vectors.

## In the repo

- [docs/embed-lane.md](../embed-lane.md), the lane's page: its port, its cgroup cap and its cpuset, its
  pins, and why no key is passed to its engine
- [install-embeddings.sh](../../install-embeddings.sh), its pins (the image by digest, the model at its
  revision), its port and the flags its unit passes TEI
