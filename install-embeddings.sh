#!/usr/bin/env bash
# Install the embeddings lane: Perplexity's pplx-embed-v1-0.6b served by Hugging Face's
# text-embeddings-inference (TEI) on the CPU, on a port of its own (30028), answering
# /v1/embeddings in the OpenAI shape, which the keepalive proxy relays to it when this lane
# serves (decisions 1323 and 1494 of Hasan, 2026-11; the promise of discussion #69).
#
#   ./install-embeddings.sh                 first install, or update in place
#   ./install-embeddings.sh --no-smoke      skip the proof at the end
#   ./install-embeddings.sh --uninstall     remove the unit (the model and the image kept, said)
#   ./install-embeddings.sh --units-only    the unit alone: no image, no model (install.sh, on demand)
#   ./install-embeddings.sh --prepare       its image and its model, with no sudo: the cockpit's
#                                           first Load runs it (./prepare-lane.sh embeddings),
#                                           idempotent (what the cache holds is not fetched again)
#   ./install-embeddings.sh --fetch         its model alone, into the Hugging Face cache, with no sudo
#   ./install-embeddings.sh --stage FILE    the unit for the model in the cache, written to FILE
#                                           with no sudo: the tests read what a Load will start
#
# WHY IT IS A LANE BESIDE EVERY LANE. Its engine never touches the GPU and holds 2.22 GB of
# fp32 weights in host memory (about 3 to 4 GB of runtime, inside the cap its cgroup sets),
# so it runs beside whichever lane serves, like the speech lane: no Conflicts= in its unit,
# and its Load from the cockpit stops nothing. The need it serves is an indexing service
# (discussion #69: one embedding at the start of a task, the queries of an agent beside it),
# for which the CPU's throughput is enough, and a GPU engine would contend with generation.
#
# WHY TEI. The model's own card documents it ("Text Embeddings Inference v1.9.2+ is required"),
# and TEI serves the model two ways: its ORT backend on the ONNX export the repository holds
# (onnx/, which TEI tries first and which this lane serves, 3.4 times as fast as candle on the
# reference box), and its candle backend on the safetensors, which knows the pplx architecture
# natively (backends/candle/src/models/pplx1.rs at v1.9.4) and serves should ORT not start:
# bidirectional attention, mean pooling, the embeddings returned normalized (floats of norm 1 on
# either backend, measured on the box: the int8 vector is the ONNX export's own pooled output,
# not what TEI returns). vLLM does not know the architecture,
# and llama.cpp's converter refuses it (issue llama.cpp 20055, closed as not planned): the
# community GGUF conversions record the causal Qwen3 attention, which embeds wrong vectors
# unless llama-server is told otherwise with --override-kv qwen3.attention.causal=bool:false
# (x42en's finding in discussion #69, 2026-11-19, on the GPU of their own GB10, with the F16 GGUF
# of bowang0911's conversion: cosine 0.58 against TEI without it, 0.9994 with it, about 20,000
# tokens/s in 2.6 GB at an 8K context). That GPU path is not yet the lane: on the reference box,
# 2026-11-24, a request of several texts came back with every value null (NaN), with their flags,
# with -fa off and with -np 1, and a new CUDA context beside the 27B failed at its start with
# "CUDA error: out of memory" on a fragmented memory (docs/embed-lane.md).
#
# WHY NO KEY AND LOOPBACK ONLY. TEI 1.9.4 writes its whole argument list to the journal at
# start (router/src/main.rs, api_key unredacted), so no key is passed to it; it listens on
# 127.0.0.1 alone, and the only door to it from the network is the proxy, which checks the
# box's key on /v1/embeddings as on every client route. Programs on the box reach it directly
# on its port, with no key, as they do the speech lane's routes.
#
# The pins are the model's card and the registry's own manifest, read on 2026-11-19: the image
# by its digest (cpu-arm64-1.9.4, the arm64 build: cpu-1.9.4 is amd64 only), the model at its
# revision, each file by its sha256 (the safetensors and the ONNX export) or its git oid (the
# small files), the way the speech lane pins its GGUF. The values the measure set (~/qa-tools/lanes-novembre/
# essai-tei.sh, 2026-11-19) are EMBED_CPUS and EMBED_MAX_BATCH_TOKENS; EMBED_MEMORY is
# the lane's proof's (2026-11-20): the cgroup's peak over the lane's whole life, Load
# included, 5304 MiB, plus 2 GiB of margin, rounded up to the 512 MiB step (7352 MiB
# becomes 7680 MiB). The trial and the proof both ran TEI's ORT backend on the ONNX export
# (the trial's snapshot held it; the proof's TEI fetched it from the Hub at each start, the
# unit naming the repository). Since 2026-11-24 the lane pins that export and serves it from
# the pinned snapshot, offline: measured that day on the reference box, ORT served 381 tokens/s
# over 16 inputs of 512 tokens with 2.87 GiB at the container's peak, under the cap, and the
# candle backend, on the safetensors alone, 113 tokens/s with 3.2 GiB (essai-ort.log and
# essai.log in ~/qa-tools/etudes/embeddings-tei/).
set -euo pipefail
# One spelling of the home, without a trailing slash, as install.sh says why: the cockpit's
# exact-argv sudoers is rendered from it and has to match the cockpit's own calls (2026-10-22).
while [ -n "${HOME:-}" ] && [ "$HOME" != / ] && [ "${HOME%/}" != "$HOME" ]; do HOME="${HOME%/}"; done; export HOME
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT=qwen38-embed.service
INSTALLED="${LANES_UNIT_DIR:-/etc/systemd/system}/$UNIT"
CONTAINER=qwen38-embed
die(){ printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
step(){ printf '\n\033[1;36m── %s\033[0m\n' "$*"; }

# Under sudo every path below moves to /root: the cache and the config the unit reads.
# install.sh refuses the same way, for the same reason.
if [ "$(id -u)" = "0" ] && [ "${ALLOW_ROOT:-0}" != "1" ]; then
  die "run this as the user who will use the box, not as root (everything it installs is addressed from \$HOME)."
fi

SMOKE=1; ACTION=install; MODE=full
for a in "$@"; do case "$a" in
  --no-smoke) SMOKE=0 ;;
  --uninstall) ACTION=uninstall ;;
  # The two halves of a lane installed on demand, as for the other lanes (install-speech.sh's
  # shape): the unit first, the image and the model at the lane's first Load.
  --units-only) [ "$MODE" = full ] || die "one mode at a time"; MODE=units ;;
  --prepare) [ "$MODE" = full ] || die "one mode at a time"; MODE=prepare ;;
  --fetch) [ "$MODE" = full ] || die "one mode at a time"; MODE=fetch ;;
  --stage) [ "$MODE" = full ] || die "one mode at a time"; MODE=stage ;;
  -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1' "$0"; exit 0 ;;
  *) if [ "$MODE" = stage ] && [ -z "${STAGE_OUT:-}" ]; then STAGE_OUT="$a"; else die "unknown option: $a"; fi ;;
esac; done
if [ "$MODE" = stage ] && [ -z "${STAGE_OUT:-}" ]; then die "--stage takes the file to write the unit to"; fi

CONFIG_DIR="$HOME/.config/qwen38"
# shellcheck source=lanes.sh
. "$HERE/lanes.sh"
# A 64 GB DGX Spark cannot hold this lane as measured (boxmem.py): no run of it beside Bolt's share of a 64 GB box, the
# rule of every lane never run there. Refused before anything is fetched; --uninstall still takes away what was put there.
[ "$ACTION" = uninstall ] || [ "$(box_mem_class)" != 64 ] || lane_fits embeddings || die "The pplx-embed v1 0.6B lane needs a 128 GB DGX Spark, and this box is a 64 GB one."
# A terminal opened before the account joined the docker group: the run goes on with it (lanes.sh).
docker_session bash "$HERE/${BASH_SOURCE[0]##*/}" "$@"

# The pins, at column 0 like install.sh's. check-pins.sh and the cockpit read them here.
# Perplexity's pplx-embed-v1-0.6b (MIT), a bidirectional Qwen3 0.6B: 1024-dimension vectors,
# mean pooling, no query or document prefix, 32K tokens at most. Each file by its sha256 (the
# safetensors and the ONNX export, LFS) or its git oid (the small files), read from the cache's
# own blobs on the reference box (2026-11-19), the ONNX export's from the Hub's API at the pinned
# revision (2026-11-24): gguf-fetch.py lays both out as huggingface_hub does. TEI's ORT backend
# serves the ONNX export (EMBED_ONNX), and its candle backend the safetensors (EMBED_FILE) when
# ORT does not start: the reference box measured 381 tokens/s on ORT against 113 on candle, 16
# inputs of 512 tokens each time, and 2.87 GiB at the container's peak against 3.2 (2026-11-24,
# ~/qa-tools/etudes/embeddings-tei/essai-ort.log and essai.log).
EMBED_MODEL="perplexity-ai/pplx-embed-v1-0.6b"
EMBED_REV="2c4d510dd4a732063c31a0f70193e35067b51fd8"
EMBED_IMAGE="ghcr.io/huggingface/text-embeddings-inference@sha256:798cd7615e060a72ccbdf19aa0ada52289c6a0147490195bafaece6ce04d70f1"
EMBED_FILE="model.safetensors=2c8d2f64f8268ccd5383b7f9bea8e660349aa6a151bd68a5a47f4c129f2a4974:2384233112"
EMBED_ONNX="onnx/model.onnx=06449e3c1566f9bb2e84eef6c7b533d8ee69f5d87a303d7105ead5b343e0608e:520292"
EMBED_ONNX="$EMBED_ONNX onnx/model.onnx_data=8311b0b59f197527388c376017d4c41f484487e0b25e6507aa6f1c84c7a0b2b7:2094723072"
EMBED_ONNX="$EMBED_ONNX onnx/model.onnx_data_1=ca448326b2c590934e0735faef433092801d7d45904e0ce67920218683b20cf2:306225152"
EMBED_SMALL="config.json=f42092ff36446bce1bb49317a48c8973246fbcfb:1782"
EMBED_SMALL="$EMBED_SMALL tokenizer.json=c6fb5c5bbba5fa5f8332edfb6d8aa67bd7fb3d75365b1765f108201698eaebf5:11422837"
EMBED_SMALL="$EMBED_SMALL tokenizer_config.json=bed2bdd109f48c735c73788f9883b3830d8f0bef:5638"
EMBED_SMALL="$EMBED_SMALL special_tokens_map.json=72432f2daf80aed68c17f35edb473c149de6e658:902"
EMBED_SMALL="$EMBED_SMALL vocab.json=4783fe10ac3adce15ac8f358ef5462739852c569:2776833"
EMBED_SMALL="$EMBED_SMALL merges.txt=31349551d90c7606f325fe0f11bbb8bd5fa0d7c7:1671853"
EMBED_SMALL="$EMBED_SMALL added_tokens.json=b54f9135e44c1e81047e8d05cb027af8bc039eed:707"
EMBED_SMALL="$EMBED_SMALL 1_Pooling/config.json=3f060ee536308b48017dad1a834f306f115695a3:313"
# The values the measures set (essai-tei.sh, 2026-11-19, and the lane's proof, 2026-11-20):
# EMBED_CPUS and EMBED_MAX_BATCH_TOKENS are the trial's result (399 tokens/s on the ten A725
# cores, a death at 32768: never that), EMBED_MEMORY is the proof's: the cgroup's peak over the
# lane's whole life (Load included) was 5304 MiB, and the cap is that peak plus 2 GiB of margin,
# rounded up to the 512 MiB step (7352 MiB becomes 7680 MiB). The cap stays the proof's: the
# engine that serves from the pinned snapshot peaked at 2.87 GiB on 2026-11-24, well under it, and
# a cap is the container's ceiling, not memory taken from the lane that serves.
# EMBED_MEMORY: the container's cgroup cap, --memory and --memory-swap equal, so the worst case
#               (an attention of the order of n^2 on long inputs) kills this container alone.
# EMBED_CPUS:   the A725 cores (2.8 GHz, lscpu: 0-4 and 10-14), never the X925 the text engines' busy threads run on.
# EMBED_MAX_BATCH_TOKENS: one batch's bound; TEI's --auto-truncate cuts an input longer than it
#               (an indexing chunk is rarely longer, said in the doc).
EMBED_MEMORY=7680m
# EMBED_ROOM_GIB: what the box has to have available before the lane starts: its cap, rounded up, and the 3 GiB under which
# the cockpit and the proxy stop the generations that run (MEM_FLOOR_GIB). Beside a lane that leaves the box less, a start
# would take what that lane's long prompts live on, and a GB10 whose memory runs out freezes whole: the unit's head refuses
# it, with the reason (found by the proof of v1.60.0).
EMBED_ROOM_GIB=11
# EMBED_AGAIN_GIB: what a start of systemd's own asks, after a death: the 2.9 GiB the lane holds (docs/embed-lane.md) and the 3.
EMBED_AGAIN_GIB=6
EMBED_CPUS=0-4,10-14
EMBED_MAX_BATCH_TOKENS=2048
# The model whole, 2.38 GB of safetensors, 2.40 GB of ONNX export and 17 MB of small files, rounded up:
# the room its fetch asks.
EMBED_GB=5
# Its image's pull at the peak, in GiB rounded up, as df -BG counts the free space: the manifest
# of the pinned digest (cpu-arm64-1.9.4) holds 116,562,311 bytes of layers compressed (read from
# ghcr.io's registry API, 2026-11-19, nothing pulled), a few hundred MB on disk once unpacked.
IMAGE_GB=1

# The lane's port, read back as install-transcribe.sh reads its (the unit is this lane's only
# record; the cockpit's Load re-renders, it does not invent). The proxy reads it there too,
# the --port of the installed unit, so an EMBED_PORT taken here is followed without telling it.
# No bind variable: without a key, this lane never listens beyond 127.0.0.1 (see WHY NO KEY).
installed_flag(){  # $1 the flag (--port): the value the installed unit gives it, its last word
  # shellcheck disable=SC2086
  { grep -hoE -- "$1 [^ \\\\']+" "$INSTALLED" 2>/dev/null || true; } | tail -1 | awk '{print $2}'
}
PORT="${EMBED_PORT:-$(installed_flag --port)}"; PORT="${PORT:-30028}"
case "$PORT" in ''|*[!0-9]*) die "EMBED_PORT takes a number, got: $PORT" ;; esac
# The Hugging Face cache the unit mounts, read the way the lanes beside it read theirs
# (vllm-lane.sh's vlane_text_cache): this lane's own unit first, then the text lanes', so a box
# whose cache lives on another disk (docs/external-disk.md, HF_CACHE=...) keeps the model there.
TEXT_UNITS="${TEXT_UNITS:-$LANES_UNIT_DIR/qwen38-sglang.service $CONFIG_DIR/launch-flash.sh}"
HF_CACHE="${HF_CACHE:-$(unit_hf_cache "$INSTALLED" $TEXT_UNITS 2>/dev/null || true)}"; HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"

model_files(){ printf '%s\n' "$EMBED_FILE" $EMBED_ONNX $EMBED_SMALL; }
missing_gb(){
  # fsize and miss, never size or need: lanes.sh's own size-of and need are arrays there, and a
  # scalar of the same name in this file is SC2178's whole story (the review of 2026-11-19).
  local f blob fsize miss=0 repo="$HF_CACHE/hub/models--${EMBED_MODEL//\//--}"
  while read -r f; do
    blob="$repo/blobs/${f##*=}"; blob="${blob%:*}"; fsize="${f##*:}"
    if [ ! -f "$blob" ] || [ "$(stat -c %s "$blob" 2>/dev/null || echo 0)" != "$fsize" ]; then
      miss=$(( miss + fsize ))
    fi
  done < <(model_files)
  echo $(( (miss + 999999999) / 1000000000 ))
}
fetch_model(){
  mkdir -p "$HF_CACHE"
  [ -z "${HF_TOKEN:-}" ] || export HF_TOKEN
  local files=()
  mapfile -t files < <(model_files)
  HF_HUB_DOWNLOAD_TIMEOUT=30 python3 -I "$HERE/gguf-fetch.py" "$HF_CACHE" "$EMBED_MODEL" "$EMBED_REV" \
      "${files[@]}" \
    || die "the model of $EMBED_MODEL could not be fetched (the line above says why). Causes: no internet, Hugging Face throttling an unauthenticated download (set HF_TOKEN=<your token>), a pinned revision removed upstream, or a permission error in $HF_CACHE. Re-running resumes."
}

if [ "$ACTION" = uninstall ]; then
  step "Removing the embeddings lane"
  # The unit, and the boot with it: this lane never took the boot from the text lane (it runs
  # beside it), so there is nothing to give back; the text lane keeps the boot it has.
  if [ -f "$INSTALLED" ]; then
    sudo systemctl disable --now "$UNIT" 2>/dev/null || true
    sudo rm -f "$INSTALLED"; sudo systemctl daemon-reload
    echo "unit removed"
  fi
  unit_pending_clear "$INSTALLED"      # an update that waited for its Load: the cockpit went on saying so
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  pin_untag embeddings
  echo "the image stays until a docker image prune (docker rmi it yourself if nothing else uses it)"
  d="$HF_CACHE/hub/models--${EMBED_MODEL//\//--}"
  [ -d "$d" ] && echo "the model is kept in $d ($(du -sh "$d" 2>/dev/null | cut -f1)); delete it yourself if you want the space"
  exit 0
fi

# The unit, rendered for this box: written to $1.
render_unit(){
  sed -e "s|__USER__|$(id -un)|g" -e "s|__GROUP__|$(id -gn "$(id -un)")|g" -e "s|__HOME__|$HOME|g" \
      -e "s|__IMAGE__|$EMBED_IMAGE|g" -e "s|__HF_CACHE__|$HF_CACHE|g" \
      -e "s|__EMBED_MODEL__|$EMBED_MODEL|g" -e "s|__EMBED_MODEL_DASH__|${EMBED_MODEL//\//--}|g" \
      -e "s|__EMBED_REV__|$EMBED_REV|g" -e "s|__EMBED_PORT__|$PORT|g" \
      -e "s|__EMBED_MEMORY__|$EMBED_MEMORY|g" -e "s|__EMBED_ROOM_GIB__|$EMBED_ROOM_GIB|g" -e "s|__EMBED_AGAIN_GIB__|$EMBED_AGAIN_GIB|g" -e "s|__EMBED_CPUS__|$EMBED_CPUS|g" \
      -e "s|__EMBED_MAX_BATCH_TOKENS__|$EMBED_MAX_BATCH_TOKENS|g" \
      "$HERE/$UNIT.template" > "$1"
  if grep -q '__[A-Z][A-Z0-9_]*__' "$1"; then die "the unit template still holds an unsubstituted placeholder: $(grep -o '__[A-Z][A-Z0-9_]*__' "$1" | sort -u | tr '\n' ' ')"; fi
}

# The one part that needs root: the unit. A lane loaded on demand takes the new unit whenever
# it changes, as the transcribe lane does (lanes.sh's unit_put keeps the note for a serving lane).
install_service(){
  local was; was="$(installed_flag --port)"
  step "Service"
  RENDER="$(mktemp)"; trap 'rm -f "$RENDER"' EXIT
  render_unit "$RENDER"
  put="$(unit_put "$RENDER" "$INSTALLED")"
  case "$put" in
    pending) echo "its new unit waits for its Load, the one in place kept: it lacks $(unit_pending_says "$INSTALLED") (decision 1408)" ;;
    same) echo "unit unchanged" ;;
    deps) sudo systemctl daemon-reload
          echo "unit updated: only the lines naming the other lanes changed, which the lane does not read" ;;
    *)    sudo systemctl daemon-reload
          echo "unit installed at $INSTALLED" ;;
  esac
  [ "$put" = pending ] || beside_port_moved "$UNIT" "$was" "$PORT"
}

# --stage: the unit for the model in the cache, with no sudo.
if [ "$MODE" = stage ]; then
  render_unit "$STAGE_OUT"
  exit 0
fi

# The room the model needs, checked before its first byte, and the fetch itself: what the
# --fetch mode runs, and what --prepare runs after the image, so the cockpit's first Load
# poses the model the unit's preflight will ask for (the blind review of 2026-11-20: a Load
# that posed the image alone left the start to die at 78 on a box without the model).
fetch_model_with_room(){
  need_gb="$(missing_gb)"
  if [ "$need_gb" -gt 0 ]; then
    need_gib=$(( (need_gb * 1000000000 + 1073741823) / 1073741824 )); free_gib="$(free_gb_at "$HF_CACHE")"
    [ "${free_gib:-0}" -ge "$need_gib" ] \
      || die "${free_gib:-?} GiB free under HF_CACHE=$HF_CACHE, the model needs about $need_gib GiB more. Free some space first: nothing was downloaded."
  fi
  fetch_model
}

# --fetch: the model, for a terminal, with no sudo, the room checked first.
if [ "$MODE" = fetch ]; then
  fetch_model_with_room
  exit 0
fi

step "1/4 Preflight (pplx-embed-v1-0.6b: $EMBED_MODEL @ ${EMBED_REV:0:12})"
case "$(uname -m)" in aarch64|arm64) : ;; *) die "this lane is verified on the DGX Spark's ARM64 GB10 only (this box is $(uname -m))." ;; esac
if [ "$MODE" = units ]; then
  echo "OK: $(uname -m); the image and the model come with the lane's first Load"
  install_service
  step "Done: the embeddings lane is installed; its first Load prepares it"
  echo "  the cockpit: Load on pplx-embed v1 0.6B in the Lanes view pulls its image (about 120 MB to download,"
  echo "               compressed: its registry's manifest) and fetches its model (about $EMBED_GB GB, already"
  echo "               in the cache on a box that holds it), then enables it at boot and starts it"
  echo "  a terminal : ./install-embeddings.sh --prepare   (the image and the model, no sudo)"
  exit 0
fi

step "2/4 Image (${EMBED_IMAGE:0:40}...)"
if docker image inspect "$EMBED_IMAGE" >/dev/null 2>&1; then
  echo "already here"
else
  # The room the pull needs, checked before its first byte, the way the model's own fetch checks
  # its own (vllm-lane.sh's vlane_room): Docker's disk, not the cache's, and an image already
  # here needs none (the review of 2026-11-19: this check was missing).
  DOCKER_ROOT="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)"
  free_gib="$(free_gb_at "$DOCKER_ROOT")"
  [ "${free_gib:-0}" -ge "$IMAGE_GB" ] \
    || die "${free_gib:-?} GiB free under Docker's root ($DOCKER_ROOT), the image needs about $IMAGE_GB GiB. Free some space first: nothing was pulled."
  docker pull "$EMBED_IMAGE" \
    || die "docker pull of $EMBED_IMAGE failed. Causes: no internet, a GitHub Container Registry rate limit (retry in a few minutes), or the digest removed upstream."
fi
pin_tag embeddings "$EMBED_IMAGE"
unpin_stale embeddings "$EMBED_IMAGE" || true

if [ "$MODE" = prepare ]; then
  step "3/4 Model ($EMBED_MODEL @ ${EMBED_REV:0:12}, resumable)"
  fetch_model_with_room
  step "Done: the embeddings lane's image and model are ready; its Load starts it"
  exit 0
fi

step "3/4 Model ($EMBED_MODEL @ ${EMBED_REV:0:12}, resumable)"
fetch_model_with_room

install_service

if [ "$SMOKE" -eq 0 ]; then step "Done (proof skipped)"; exit 0; fi

step "4/4 Proving it embeds (one vector, 1024 dimensions, then the lane as it was)"
# This lane runs beside whichever lane serves: nothing is stopped for the proof, and the lane
# is left as it was found. TEI has no key, and the proof asks it on 127.0.0.1 alone.
WAS_ACTIVE=0; systemctl is-active --quiet "$UNIT" 2>/dev/null && WAS_ACTIVE=1
KEEP=$WAS_ACTIVE
SMOKE_DIR="$(mktemp -d)"
cleanup(){ rm -rf "${SMOKE_DIR:-}" "${RENDER:-}"; [ "$KEEP" -eq 1 ] || sudo systemctl stop "$UNIT" 2>/dev/null || true; }
trap cleanup EXIT
# A lane that serves older files than the ones this run put in place restarts for the proof: the engine that
# runs proved nothing about what this run installed, and a start on an active unit is a no-op systemd answers
# with success (install-transcribe.sh's reason; this proof asked the container that ran before the run, its
# unit or its model older than what it installed: code review of v1.60.0). Its files: the unit, and each
# file of the model as its snapshot names it, the one its engine reads.
SNAP="$HF_CACHE/hub/models--${EMBED_MODEL//\//--}/snapshots/$EMBED_REV"
PROVE_FILES=("$INSTALLED")
while read -r f; do PROVE_FILES+=("$SNAP/${f%%=*}"); done < <(model_files)
if [ "$WAS_ACTIVE" -eq 1 ] && lane_serves_older "$UNIT" "${PROVE_FILES[@]}"; then
  echo "the lane runs older files than the ones installed now (its unit or its model): it restarts to prove these"
  sudo systemctl restart "$UNIT"
elif [ "$WAS_ACTIVE" -eq 0 ]; then
  sudo systemctl start "$UNIT"
fi
SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
r0="$(systemctl show -p NRestarts --value "$UNIT" 2>/dev/null | tr -dc '0-9')"
ready=0
for i in $(seq 1 30); do
  curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ready=1; break; }
  if [ "$(systemctl is-active "$UNIT" || true)" = failed ] \
     || [ "$(systemctl show -p NRestarts --value "$UNIT" 2>/dev/null | tr -dc '0-9')" -gt "${r0:-0}" ]; then
    { sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager || true; } | tail -40
    die "the lane died while starting; the journal above says why."
  fi
  [ $((i % 5)) -eq 0 ] && echo "  still loading... ($((i * 4)) s)"
  sleep 4
done
[ "$ready" -eq 1 ] || { { sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager || true; } | tail -40; die "the lane did not answer /health within 2 min. The journal above says why."; }
echo "up after ~$(( (i - 1) * 4 )) s"
code="$(curl -sS -o "$SMOKE_DIR/vec.json" -w '%{http_code}' -m 120 "http://127.0.0.1:$PORT/v1/embeddings" \
  -H 'Content-Type: application/json' -d '{"model":"pplx-embed-v1-0.6b","input":["Bonjour, ceci est un essai."]}' || true)"
[ "$code" = 200 ] || { head -c 300 "$SMOKE_DIR/vec.json" 2>/dev/null; echo; { sudo journalctl -u "$UNIT" --since "$SINCE" --no-pager || true; } | tail -20; die "the engine did not answer /v1/embeddings (HTTP ${code:-000})."; }
python3 - "$SMOKE_DIR/vec.json" <<'PY' || die "what came back is not a 1024-dimension vector of the model served: the route answered, not the model."
import json, sys
d = json.load(open(sys.argv[1]))
vec = (d.get("data") or [{}])[0].get("embedding") or []
print(f"   model: {d.get('model')!r}, {len(vec)} dimensions")
if d.get("model") != "pplx-embed-v1-0.6b" or len(vec) != 1024:
    raise SystemExit("not the vector pplx-embed-v1-0.6b serves")
PY

step "Done: the embeddings lane is installed and proved it embeds, on 127.0.0.1:$PORT"
echo "  through the proxy: POST /v1/embeddings on :30001 with the box's key (docs/embed-lane.md)"
echo "  on this box     : curl http://127.0.0.1:$PORT/v1/embeddings -d '{\"input\":[\"Hello\"],\"model\":\"pplx-embed-v1-0.6b\"}'"
if [ "$KEEP" -eq 1 ]; then
  echo "  it is running, and stays running"
else
  echo "  start/stop : sudo systemctl start $UNIT   (and stop; its Load from the cockpit starts it and enables it at boot)"
fi
