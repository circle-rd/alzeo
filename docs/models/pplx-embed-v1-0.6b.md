# pplx-embed v1 0.6B on a DGX Spark (llama.cpp, beside every lane)

Perplexity's `pplx-embed-v1-0.6b`, a bidirectional Qwen3 0.6B with mean pooling (1024 dimensions), in the F16
GGUF of bowang0911's conversion, served by llama.cpp's own server on the GPU, on a port of its own (30028) and on
127.0.0.1 alone, answering `/v1/embeddings` in the OpenAI shape. The proxy on :30001 relays that route with the
box's key while the lane runs, so a client keeps one base URL for chat and embeddings alike. It is a lane beside
every lane: it takes a small share of the GPU and no turn on it, and its Load stops nothing. Its licence is MIT
(the model's card); the GGUF conversion's card says apache-2.0.

## One command

```bash
./install.sh --with-embeddings
```

It is installed by default and prepared at its first Load, as every lane: the cockpit's Load pulls llama.cpp's
image (about 4.5 GB, 2.7 to download, shared with the other llama.cpp lanes) and fetches the GGUF (1.2 GB), then
enables the lane at boot and starts it, while the lane that serves keeps answering. `--no-embeddings` leaves it
out of the run that passes it.

## x42en's recipe

The lane runs the command line x42en published in discussion #69 (2026-11-19), the GGUF he chose and the
override he found: the GGUF records causal attention, and `llama-server` embeds right vectors only with
`--override-kv qwen3.attention.causal=bool:false` (cosine 0.9994 against Text Embeddings Inference with it,
0.58 without, in his measure on his own GB10). His figures there: about 20,000 tokens/s in 2.6 GB of GPU memory
at an 8K context. None is measured on the reference box yet; [the lane's page](../embed-lane.md) gives them all,
and why TEI on the CPU is not the lane.

## What it is good at

Embeddings for an indexing service beside the lane that serves (discussion #69): one embedding at the start of a
task, the queries of an agent beside it, inputs of up to 8,192 tokens.

## In the repo

- [docs/embed-lane.md](../embed-lane.md), the lane's page: x42en's recipe and measures, its port, its pins, why
  no key is asked of a request, and why it holds no other lane's start back
- [install-embeddings.sh](../../install-embeddings.sh), its pins (the image by digest, the GGUF at its revision by
  its sha256), its port and the unit it renders
