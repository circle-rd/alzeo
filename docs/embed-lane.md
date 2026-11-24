# The embeddings lane: pplx-embed v1 0.6B on llama.cpp, beside every lane

Perplexity's `pplx-embed-v1-0.6b`, in the F16 GGUF of
[bowang0911/pplx-embed-v1-0.6b-gguf](https://huggingface.co/bowang0911/pplx-embed-v1-0.6b-gguf), served by
llama.cpp's own server on the GPU, on a port of its own (30028) and on 127.0.0.1 alone, answering
`/v1/embeddings` in the OpenAI shape: 1024 dimensions, L2-normalized floats. It is a lane beside every lane,
like the [speech lane](speech-lane.md): it takes a small share of the GPU and no turn on it, so it runs beside
whichever lane serves, its Load stops nothing, and nothing stops for it. The need it serves is an indexing
service (discussion #69: one embedding at the start of a task, the queries of an agent beside it).

## x42en's recipe

The lane runs the command line x42en published in
[discussion #69](https://github.com/hasso5703/alzeo/discussions/69) on 2026-11-19, after he had served the model
this way beside the Flash-Next lane on his own GB10 (a Dell Pro Max): his recipe, his choice of GGUF and his
measures. The unit passes his flags, on the llama.cpp image the repo already pins for its other llama.cpp
lanes (b12316, the one his measures ran on):

```text
--embedding --pooling mean --override-kv qwen3.attention.causal=bool:false
-c 8192 -b 8192 -ub 8192 -ngl 999 -fa on -t 4 --embd-normalize 2 --metrics --no-ui
```

beside `--alias pplx-embed-v1-0.6b` (the name an answer carries when a request names none) and `--host 127.0.0.1`.

- **The override is what makes the vectors right.** The GGUF records causal attention and no pooling type,
  and the model is bidirectional. Served as published, its vectors are wrong: cosine 0.58 against Text
  Embeddings Inference (TEI), the engine the model's card names, in x42en's measure; with
  `--override-kv qwen3.attention.causal=bool:false` they are right, 0.9994. llama.cpp's own converter
  refuses the model's architecture (issue llama.cpp 20055, closed as not planned), so the override on a
  community GGUF is the way, and the unit always passes it (a test holds it there).
- **His measures**, on his own GB10, not on the reference box: about 20,000 tokens/s (16 inputs of 512
  tokens in 0.39 s), 2.6 GB of GPU memory at the 8K context, 8.4 GB at 32K. Beside Flash-Next, one batch of
  16 x 512 tokens took the chat's decoding from 36.7 to 29.7 tokens/s, four concurrent batches of 8 x 512
  to 22.5: fine for indexing in the background, a cost while both are busy.
- **One engine, not two.** TEI on the CPU was this lane's first engine. On the GB10's unified memory it takes
  no less memory than llama.cpp on the GPU (x42en: 2.5 GiB of host memory for TEI, 2.6 GB for llama.cpp at
  8K), and it is about 50 times slower (382 tokens/s in his measure); its one advantage would be to leave the
  chat's decoding alone during an indexing.
- **An input of more than 8,192 tokens is refused** with an error, not truncated (llama.cpp's
  server-context.cpp at b12316): an indexing chunk is far shorter (x42en's are 512 tokens).

## Why no key, and why through the proxy

The engine asks no key of a request, so it listens on 127.0.0.1 alone: the only door to it from the network
is the [keepalive proxy](operations.md) on :30001, which checks the box's key on `/v1/embeddings` as on every
client route, and relays it to the lane only while its unit is active: a stopped lane leaves the route to the
text engine, whose own answer is a 400 (measured in the lane's proof of 2026-11-20, before the lane and after
its stop alike), and the 503 `engine_unavailable` is the unit active with its engine not answering yet (a
start on its way), never a stopped lane. The proxy reads the lane's port from its unit, so an `EMBED_PORT` the
installer took is followed. Clients keep one base URL and one key, the box's, for chat and embeddings alike;
`/v1/models` is unchanged and names no embeddings model. Programs on the box reach the engine directly on its
port, with no key, as they do the speech lane's routes.

## Installing, loading, removing

It is installed by default and prepared at its first Load, as every lane: a plain `./install.sh` puts its unit
in and downloads nothing for it, and its first Load pulls llama.cpp's image (about 4.5 GB, 2.7 to download,
already there on a box that loaded another llama.cpp lane) and fetches the GGUF (1.2 GB, checked against its
sha256), then enables it at boot and starts it, with no sudo and nothing stopped. `./install.sh
--with-embeddings` installs it whole now and proves it (one vector of 1024 dimensions and norm 1), and
`--no-embeddings` leaves it out of the run that passes it. A 64 GB DGX Spark refuses it, as every lane never
run on one (boxmem.py): no run of it beside Bolt's share of a 64 GB box was measured.

```bash
./prepare-lane.sh embeddings        # llama.cpp's image and the GGUF, with no sudo (the cockpit's first Load runs it)
./install-embeddings.sh --uninstall  # its unit and its container; the GGUF and the image stay, said
```

## Beside the other lanes

Its unit has no `Conflicts=`, and runs neither the memory guard of the engine lanes nor the check of their
files: that guard waits while an engine of another lane holds GPU memory, this lane's normal case, and it
counts the GPU memory of a llama.cpp lane's container as what is left of an engine, over 2 GiB a start is
refused. This lane's container is none of those (`engine-preflight.sh` leaves it out), so a text lane starts,
at a switch or at boot, while the embeddings lane serves. Its container is capped by its cgroup
(`--memory` and `--memory-swap` equal, `EMBED_MEMORY`), and its four CPU threads run on the A725 cores
(`--cpuset-cpus 0-4,10-14`, read from lscpu: the ten cores at 2.8 GHz), never the X925 a busy text engine runs
on. `EMBED_MEMORY` (7680m) is the value this lane had on TEI, kept until the reference box measures this
engine.

## The pins

The image is the llama.cpp lanes' one, by its digest (`install-flash-unsloth.sh` pins it, and `check-pins.sh`
asks for it there), and the GGUF is pinned at its revision by its sha256 and its size, read from the Hub's API
at that revision. `check-pins.sh` asks the Hub's LFS pointer every day.

| what | pinned |
|---|---|
| the image | `ghcr.io/ggml-org/llama.cpp@sha256:a5600a59...` (b12316) |
| the GGUF | `bowang0911/pplx-embed-v1-0.6b-gguf` at `ab95a3d1159624bed3ff10ae4821ff2ae2ada2ce`, `pplx-embed-v1-0.6b-f16.gguf`, 1,198,177,888 bytes, sha256 `08ba3d20...` |

## What the cockpit shows

The Lanes view carries its card, **pplx-embed v1 0.6B**, with Load like the other lanes on demand. The card
says ready when the unit runs, stopped when it does not, with no boot to parse and no belt to feed. Its Load
prepares what it lacks, puts an update that waited in place, then enables it at boot and starts it: no switch
drives it, and the lane that serves serves throughout. Its journal is one button away, as any lane's.

## Limits

- **No chat route**: it serves embeddings alone, so no served name in opencode and no proxy ceiling; the
  proxy relays `/v1/embeddings` and nothing else of it.
- **One embedding model**: the lane serves pplx-embed v1 0.6B and no other; a second model is a second
  lane's question, not a target of this one.
- **One engine owns an index**: llama.cpp's vectors are not byte-identical to another engine's (x42en:
  0.9994 against TEI), and rebuilding an index is cheaper than mixing the two.
