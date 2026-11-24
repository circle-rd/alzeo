#!/usr/bin/env bash
# Install the embeddings lane: Perplexity's pplx-embed-v1-0.6b, in the F16 GGUF of bowang0911's conversion,
# served by llama.cpp's own server on the GPU, beside whichever lane serves, on a port of its own (30028),
# answering /v1/embeddings in the OpenAI shape, which the keepalive proxy relays to it while this lane
# serves (decisions 1323, 1494 and 1564 of Hasan; discussion #69, where x42en published the recipe it runs).
#
#   ./install-embeddings.sh                 first install, or update in place
#   ./install-embeddings.sh --no-smoke      skip the proof at the end
#   ./install-embeddings.sh --uninstall     remove the unit (the GGUF and the image kept, said)
#   ./install-embeddings.sh --units-only    the unit alone: no image, no GGUF (install.sh, on demand)
#   ./install-embeddings.sh --prepare       its image and its GGUF, with no sudo: the cockpit's
#                                           first Load runs it (./prepare-lane.sh embeddings),
#                                           idempotent (what the cache holds is not fetched again)
#   ./install-embeddings.sh --fetch         its GGUF alone, into the Hugging Face cache, with no sudo
#   ./install-embeddings.sh --stage FILE    the unit for the GGUF in the cache, written to FILE
#                                           with no sudo: the tests read what a Load will start
#
# WHY llama.cpp ON THE GPU. x42en's recipe (discussion #69, 2026-11-19), measured on his own GB10 (a Dell Pro
# Max): llama-server with the flags of the unit's template, about 20,000 tokens/s in 2.6 GB at an 8K context,
# where TEI on the CPU did 382 tokens/s in 2.5 GiB of host memory. On the GB10's unified memory the CPU path
# saves no memory and is about 50 times slower; its one advantage would be to leave the chat's decoding alone
# during an indexing (x42en: one batch of 16 x 512 tokens took a Flash-Next chat from 36.7 to 29.7 tokens/s,
# four concurrent batches of 8 x 512 to 22.5). One engine, then: this one.
#
# WHY THE OVERRIDE. The GGUF records causal attention (causal attn = 1, no pooling type), and the model is
# bidirectional: served as published, its vectors are wrong (x42en: cosine 0.58 against TEI), and with
# --override-kv qwen3.attention.causal=bool:false they are right (0.9994). The unit always passes it.
#
# WHY BESIDE EVERY LANE. 2.6 GB of GPU memory at 8K (x42en's measure): no Conflicts= in its unit, its Load
# stops nothing, and nothing stops for it. Its unit runs neither the memory guard of the engine lanes nor
# the check of their files (the template says why: that guard would hold a text lane's start back while
# this lane serves).
#
# WHY NO KEY AND LOOPBACK ONLY. It listens on 127.0.0.1 alone, and the only door to it from the network is
# the proxy, which checks the box's key on /v1/embeddings as on every client route. Programs on the box
# reach it directly on its port, with no key, as they do the speech lane's routes.
#
# The pins: the image is the llama.cpp lanes' one (b12316, install-flash-unsloth.sh's FLASH_UNSLOTH_IMAGE,
# which check-pins.sh asks for them all), and the GGUF is pinned at its revision by its sha256 and its size,
# read from the Hub's API at that revision (2026-11-24), the way the other llama.cpp lanes pin theirs.
# EMBED_MEMORY, EMBED_CPUS and the batch of 8,192 tokens are to be measured on the reference box.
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
  # shape): the unit first, the image and the GGUF at the lane's first Load.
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
# bowang0911's F16 GGUF of Perplexity's pplx-embed-v1-0.6b (MIT; the conversion's card says apache-2.0): a
# bidirectional Qwen3 0.6B, 1024-dimension vectors, mean pooling, no query or document prefix. The file by its
# sha256 and its size, as the Hub's API gives them at this revision (2026-11-24): 1,198,177,888 bytes, the room its
# fetch asks (missing_gb, in GB of 10^9 bytes rounded up: 2).
EMBED_MODEL="bowang0911/pplx-embed-v1-0.6b-gguf"
EMBED_REV="ab95a3d1159624bed3ff10ae4821ff2ae2ada2ce"
EMBED_FILE="pplx-embed-v1-0.6b-f16.gguf=08ba3d20e89fe98cd8d129381424dfba1951d35de32a7ec7869fd77733c300eb:1198177888"
# llama.cpp's server image, the digest the Qwen3.8 Flash-Next Unsloth GGUF lane pins (b12316), the one x42en's
# measures ran on: one image for the llama.cpp lanes.
EMBED_IMAGE="ghcr.io/ggml-org/llama.cpp@sha256:a5600a59c704208491adbb96505454a8d3d4cd3a9db48b03cf2760b660b7fd16"
# EMBED_MEMORY: the container's cgroup cap, --memory and --memory-swap equal, the value this lane had on TEI (its
#               proof of 2026-11-20), kept until the reference box measures this engine.
# EMBED_CPUS:   the A725 cores (lscpu: 0-4 and 10-14), never the X925 a busy text engine runs on: x42en's set too.
EMBED_MEMORY=7680m
EMBED_CPUS=0-4,10-14
# Its image's pull at its peak, in GiB as df -BG counts the free space: install-flash-unsloth.sh's count of the
# same image (4.50 GB unpacked, 2.70 to download, the containerd store's copy beside it).
IMAGE_GB=8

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
# whose cache lives on another disk (docs/external-disk.md, HF_CACHE=...) keeps the GGUF there.
TEXT_UNITS="${TEXT_UNITS:-$LANES_UNIT_DIR/qwen38-sglang.service $CONFIG_DIR/launch-flash.sh}"
HF_CACHE="${HF_CACHE:-$(unit_hf_cache "$INSTALLED" $TEXT_UNITS 2>/dev/null || true)}"; HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"

# The GGUF where the cache keeps it: its link in the snapshot, on the host and as the container sees it.
gguf_rel(){ printf 'hub/models--%s/snapshots/%s/%s\n' "${EMBED_MODEL//\//--}" "$EMBED_REV" "${EMBED_FILE%=*}"; }
missing_gb(){
  local blob fsize="${EMBED_FILE##*:}" sha="${EMBED_FILE##*=}"
  blob="$HF_CACHE/hub/models--${EMBED_MODEL//\//--}/blobs/${sha%%:*}"
  if [ -f "$blob" ] && [ "$(stat -c %s "$blob" 2>/dev/null || echo 0)" = "$fsize" ]; then echo 0; return; fi
  echo $(( (fsize + 999999999) / 1000000000 ))
}
fetch_model(){
  mkdir -p "$HF_CACHE"
  [ -z "${HF_TOKEN:-}" ] || export HF_TOKEN
  HF_HUB_DOWNLOAD_TIMEOUT=30 python3 -I "$HERE/gguf-fetch.py" "$HF_CACHE" "$EMBED_MODEL" "$EMBED_REV" "$EMBED_FILE" \
    || die "the GGUF of $EMBED_MODEL could not be fetched (the line above says why). Causes: no internet, Hugging Face throttling an unauthenticated download (set HF_TOKEN=<your token>), a pinned revision removed upstream, or a permission error in $HF_CACHE. Re-running resumes."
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
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  pin_untag embeddings
  echo "the image stays until a docker image prune (the other llama.cpp lanes run it too; docker rmi it yourself if none does)"
  d="$HF_CACHE/hub/models--${EMBED_MODEL//\//--}"
  [ -d "$d" ] && echo "the model is kept in $d ($(du -sh "$d" 2>/dev/null | cut -f1)); delete it yourself if you want the space"
  exit 0
fi

# The unit, rendered for this box: written to $1.
render_unit(){
  sed -e "s|__USER__|$(id -un)|g" -e "s|__GROUP__|$(id -gn "$(id -un)")|g" -e "s|__HOME__|$HOME|g" \
      -e "s|__IMAGE__|$EMBED_IMAGE|g" -e "s|__HF_CACHE__|$HF_CACHE|g" \
      -e "s|__GGUF_HOST__|$HF_CACHE/$(gguf_rel)|g" -e "s|__GGUF__|/root/.cache/huggingface/$(gguf_rel)|g" \
      -e "s|__EMBED_PORT__|$PORT|g" \
      -e "s|__EMBED_MEMORY__|$EMBED_MEMORY|g" -e "s|__EMBED_CPUS__|$EMBED_CPUS|g" \
      "$HERE/$UNIT.template" > "$1"
  if grep -q '__[A-Z][A-Z0-9_]*__' "$1"; then die "the unit template still holds an unsubstituted placeholder: $(grep -o '__[A-Z][A-Z0-9_]*__' "$1" | sort -u | tr '\n' ' ')"; fi
}

# The one part that needs root: the unit. A lane loaded on demand takes the new unit whenever
# it changes, as the transcribe lane does (lanes.sh's unit_put keeps the note for a serving lane).
install_service(){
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
}

# --stage: the unit for the GGUF in the cache, with no sudo.
if [ "$MODE" = stage ]; then
  render_unit "$STAGE_OUT"
  exit 0
fi

# The room the GGUF needs, checked before its first byte, and the fetch itself: what the
# --fetch mode runs, and what --prepare runs after the image, so the cockpit's first Load
# poses the GGUF the unit's start checks for (the blind review of 2026-11-20: a Load
# that posed the image alone left the start to die at 78 on a box without the model).
fetch_model_with_room(){
  need_gb="$(missing_gb)"
  if [ "$need_gb" -gt 0 ]; then
    need_gib=$(( (need_gb * 1000000000 + 1073741823) / 1073741824 )); free_gib="$(free_gb_at "$HF_CACHE")"
    [ "${free_gib:-0}" -ge "$need_gib" ] \
      || die "${free_gib:-?} GiB free under HF_CACHE=$HF_CACHE, the GGUF needs about $need_gib GiB more. Free some space first: nothing was downloaded."
  fi
  fetch_model
}

# --fetch: the GGUF, for a terminal, with no sudo, the room checked first.
if [ "$MODE" = fetch ]; then
  fetch_model_with_room
  exit 0
fi

step "1/4 Preflight (pplx-embed-v1-0.6b: $EMBED_MODEL @ ${EMBED_REV:0:12})"
case "$(uname -m)" in aarch64|arm64) : ;; *) die "this lane is verified on the DGX Spark's ARM64 GB10 only (this box is $(uname -m))." ;; esac
if [ "$MODE" = units ]; then
  echo "OK: $(uname -m); the image and the GGUF come with the lane's first Load"
  install_service
  step "Done: the embeddings lane is installed; its first Load prepares it"
  echo "  the cockpit: Load on pplx-embed v1 0.6B in the Lanes view pulls llama.cpp's image (about 4.5 GB, 2.7 to"
  echo "               download, already there on a box that loaded another llama.cpp lane) and fetches its GGUF"
  echo "               (about 1.2 GB), then enables it at boot and starts it"
  echo "  a terminal : ./install-embeddings.sh --prepare   (the image and the GGUF, no sudo)"
  exit 0
fi

step "2/4 Image (${EMBED_IMAGE:0:40}...)"
if docker image inspect "$EMBED_IMAGE" >/dev/null 2>&1; then
  echo "already here"
else
  # The room the pull needs, checked before its first byte, the way the GGUF's own fetch checks
  # its own: Docker's disk, not the cache's, and an image already here needs none.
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
  step "3/4 GGUF ($EMBED_MODEL @ ${EMBED_REV:0:12}, resumable)"
  fetch_model_with_room
  step "Done: the embeddings lane's image and GGUF are ready; its Load starts it"
  exit 0
fi

step "3/4 GGUF ($EMBED_MODEL @ ${EMBED_REV:0:12}, resumable)"
fetch_model_with_room

install_service

if [ "$SMOKE" -eq 0 ]; then step "Done (proof skipped)"; exit 0; fi

step "4/4 Proving it embeds (one vector, 1024 dimensions, then the lane as it was)"
# This lane runs beside whichever lane serves: nothing is stopped for the proof, and the lane
# is left as it was found. The engine asks no key, and the proof asks it on 127.0.0.1 alone.
WAS_ACTIVE=0; systemctl is-active --quiet "$UNIT" 2>/dev/null && WAS_ACTIVE=1
KEEP=$WAS_ACTIVE
SMOKE_DIR="$(mktemp -d)"
cleanup(){ rm -rf "${SMOKE_DIR:-}" "${RENDER:-}"; [ "$KEEP" -eq 1 ] || sudo systemctl stop "$UNIT" 2>/dev/null || true; }
trap cleanup EXIT
[ "$WAS_ACTIVE" -eq 1 ] || sudo systemctl start "$UNIT"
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
python3 - "$SMOKE_DIR/vec.json" <<'PY' || die "what came back is not a 1024-dimension vector of norm 1 of the model served: the route answered, not the model."
import json, math, sys
d = json.load(open(sys.argv[1]))
vec = (d.get("data") or [{}])[0].get("embedding") or []
norm = math.sqrt(sum(x * x for x in vec)) if vec else 0.0
print(f"   model: {d.get('model')!r}, {len(vec)} dimensions, norm {norm:.4f}")
if d.get("model") != "pplx-embed-v1-0.6b" or len(vec) != 1024 or abs(norm - 1.0) > 1e-3:
    raise SystemExit("not the normalized vector pplx-embed-v1-0.6b serves")
PY

step "Done: the embeddings lane is installed and proved it embeds, on 127.0.0.1:$PORT"
echo "  through the proxy: POST /v1/embeddings on :30001 with the box's key (docs/embed-lane.md)"
echo "  on this box     : curl http://127.0.0.1:$PORT/v1/embeddings -d '{\"input\":[\"Hello\"],\"model\":\"pplx-embed-v1-0.6b\"}'"
if [ "$KEEP" -eq 1 ]; then
  echo "  it is running, and stays running"
else
  echo "  start/stop : sudo systemctl start $UNIT   (and stop; its Load from the cockpit starts it and enables it at boot)"
fi
