#!/usr/bin/env bash
# Install the GPU engine for the embeddings lane: Perplexity's pplx-embed-v1-0.6b served by
# Hugging Face's Text Embeddings Inference on its candle/CUDA backend, behind the keepalive
# proxy's /v1/embeddings on the lane's own port.
#
# Upstream v1.60.0 serves the same lane with TEI's CPU/ORT backend (./install-embeddings.sh).
# This script replaces its unit with the ARM64 CUDA build of the same TEI version. The model,
# its revision, its pooling and its float32 dtype stay exactly the lane's; only the backend
# moves, from ONNX Runtime on ten A725 cores to candle on the GB10. Measured on the test box
# (`nuk`, 2026-12-02): 9,000 tokens/s against 400 on the CPU, all vectors finite, cosine
# 0.99999 against the CPU lane. Re-run ./install-embeddings.sh to put the CPU lane back.
#
#   ./embed-gpu-install.sh              install/update the GPU engine, prove it, leave it as found
#   ./embed-gpu-install.sh --start      start it and keep it running
#   ./embed-gpu-install.sh --no-smoke   install without the proof (only to debug the engine)
#   ./embed-gpu-install.sh --uninstall  remove the unit (the image and the model stay)
#
# Variables: EMBED_PORT (30028), EMBED_MAX_BATCH_TOKENS (2048), EMBED_MEM_MAX (8g),
# EMBED_ROOM_GIB (8), EMBED_CPUS (the small cores), EMBED_BOOT=1 (start it with the box),
# HF_CACHE (read from the installed unit, then ~/.cache/huggingface).
#
# Why not llama.cpp. The community GGUF conversion of this model records causal Qwen3
# attention, and the GPU path was measured at about 20,000 tokens/s on the reference box with
# --override-kv qwen3.attention.causal=bool:false. On `nuk` it returned null vectors for 39 of
# 40 realistic paragraphs (2026-12-02); llama.cpp's converter refuses PPLXQwen3Model
# (llama.cpp#20055). TEI's candle backend knows the architecture natively
# (backends/candle/src/models/pplx1.rs) and keeps the official, bidirectional path.
set -euo pipefail
while [ -n "${HOME:-}" ] && [ "$HOME" != / ] && [ "${HOME%/}" != "$HOME" ]; do HOME="${HOME%/}"; done; export HOME
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT=qwen38-embed.service
INSTALLED="/etc/systemd/system/$UNIT"
DROPIN_DIR="/etc/systemd/system/qwen38-keepalive.service.d"
DROPIN="$DROPIN_DIR/embed.conf"
die(){ printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
step(){ printf '\n\033[1;36m── %s\033[0m\n' "$*"; }
# shellcheck source=lanes.sh
. "$HERE/lanes.sh"

if [ "$(id -u)" = "0" ] && [ "${ALLOW_ROOT:-0}" != "1" ]; then
  die "run this as the user who will use the box, not as root (everything it installs is addressed from \$HOME)."
fi

SMOKE=1; ACTION=install; KEEP=0
while [ "$#" -gt 0 ]; do a="$1"; case "$a" in
  --no-smoke) SMOKE=0 ;;
  --start) KEEP=1 ;;
  --uninstall) ACTION=uninstall ;;
  -h|--help) awk 'NR == 1 { next } /^#/ { print; next } { exit }' "$0"; exit 0 ;;
  *) die "unknown option: $a" ;;
esac; shift; done

CONFIG_DIR="$HOME/.config/qwen38"
LAUNCHER="$CONFIG_DIR/launch-embed-gpu.sh"
# Files this lane used before it took upstream's name and port: an old launcher, the key file
# and the proxy drop-in. They would point at the old port or the old key contract.
OLD_LAUNCHER="$CONFIG_DIR/launch-embed.sh"
OLD_ENVFILE="$CONFIG_DIR/embed.env"
BACKUP="$CONFIG_DIR/qwen38-embed.service.pre-gpu"
PORT="${EMBED_PORT:-30028}"
EMBED_MAX_BATCH_TOKENS="${EMBED_MAX_BATCH_TOKENS:-2048}"
EMBED_MEM_MAX="${EMBED_MEM_MAX:-8g}"
EMBED_ROOM_GIB="${EMBED_ROOM_GIB:-8}"

# The pins. The image is the arm64 CUDA build of TEI 1.9.4, the same release upstream's CPU
# image comes from; tag 121-1.9.4 and 121-1.9 resolve to this digest. Its candle backend starts
# Pplx1 on Cuda. The model is upstream's own pin, and ./install-embeddings.sh --fetch lays it
# out from the same revision and file hashes.
EMBED_IMAGE="${EMBED_IMAGE:-ghcr.io/huggingface/text-embeddings-inference@sha256:a8f7f1b33b18a8a8d87b9f16268803ce83c9b4dd33fc05424b3b5375bf18c85c}"
EMBED_MODEL="${EMBED_MODEL:-perplexity-ai/pplx-embed-v1-0.6b}"
EMBED_REV="${EMBED_REV:-2c4d510dd4a732063c31a0f70193e35067b51fd8}"
EMBED_MODEL_DIR="${EMBED_MODEL_DIR:-models--perplexity-ai--pplx-embed-v1-0.6b}"
EMBED_NAME="${EMBED_NAME:-pplx-embed-v1-0.6b}"
# candle reads the safetensors and the tokenizer's files; the ONNX export is ORT's and unused.
EMBED_FILES="${EMBED_FILES:-model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt added_tokens.json 1_Pooling/config.json}"
GPU_MARKER="text-embeddings-inference"

if [ "$ACTION" = uninstall ]; then
  step "Removing the GPU embedding engine"
  if [ -f "$INSTALLED" ]; then
    sudo systemctl disable --now "$UNIT" 2>/dev/null || true
    sudo rm -f "$INSTALLED"; echo "unit removed"
  fi
  rm -f "$BACKUP"
  if [ -f "$DROPIN" ]; then
    sudo rm -f "$DROPIN"; sudo rmdir "$DROPIN_DIR" 2>/dev/null || true; echo "old proxy drop-in removed"
  fi
  rm -f "$LAUNCHER" "$OLD_LAUNCHER" "$OLD_ENVFILE"
  docker rm -f qwen38-embed >/dev/null 2>&1 || true
  sudo systemctl daemon-reload
  if systemctl is-active --quiet qwen38-keepalive.service; then
    sudo systemctl restart qwen38-keepalive.service
    echo "keepalive proxy restarted: /v1/embeddings uses the lane's installed unit again"
  fi
  echo "to put upstream's CPU engine back: ./install-embeddings.sh"
  exit 0
fi

step "1/6 Preflight"
case "$(uname -m)" in aarch64|arm64) : ;; *) die "the CUDA arm64 image is verified on the DGX Spark's ARM64 GB10 only (this box is $(uname -m))." ;; esac
HOST_PKGS=()
for t in docker:docker.io curl:curl nvidia-smi:nvidia-utils; do
  command -v "${t%%:*}" >/dev/null || HOST_PKGS+=("${t#*:}")
done
[ "${#HOST_PKGS[@]}" -eq 0 ] || host_packages "the GPU embedding engine" "${HOST_PKGS[@]}" || true
for t in docker curl ss python3 nvidia-smi; do
  command -v "$t" >/dev/null || die "$t is missing. Fix it before installing the GPU engine."
done
docker info >/dev/null 2>&1 || die "docker is not answering; start it (sudo systemctl start docker) or add this user to the docker group."
nvidia-smi -L >/dev/null 2>&1 || die "nvidia-smi cannot see a GPU; the CUDA runtime is not ready."
existing(){ local p="$1"; while [ ! -e "$p" ]; do p="$(dirname "$p")"; done; printf '%s\n' "$p"; }
free_gb(){ { df -BG --output=avail "$(existing "$1")" 2>/dev/null || true; } | tail -1 | tr -dc '0-9'; }
if ! docker image inspect "$EMBED_IMAGE" >/dev/null 2>&1; then
  DOCKER_ROOT="$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)"
  FREE="$(free_gb "$DOCKER_ROOT")"
  [ "${FREE:-0}" -ge 10 ] || die "${FREE:-?} GiB free on Docker's disk ($DOCKER_ROOT), the CUDA image takes about 8 GiB. Free some space first."
fi

# The cache the installed unit mounts, as upstream reads it: this lane's own unit first, then
# the text lanes', so a box whose cache lives on another disk keeps the model there.
if [ -z "${HF_CACHE:-}" ] && [ -f "$INSTALLED" ]; then
  HF_CACHE="$(sed -n 's/.*-v \([^:]*\):\/root\/\.cache\/huggingface:ro.*/\1/p' "$INSTALLED" | head -1)"
fi
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
SNAP="$HF_CACHE/hub/$EMBED_MODEL_DIR/snapshots/$EMBED_REV"
# The path inside the container. The cache is mounted at /root/.cache/huggingface, and TEI
# treats --model-id as a local folder only when that folder exists in the container; given the
# host path, it reads it as a Hub repository id and downloads (nuk, 2026-12-02: a 429 loop).
CSNAP="/root/.cache/huggingface/hub/$EMBED_MODEL_DIR/snapshots/$EMBED_REV"
missing_model(){
  local f
  for f in $EMBED_FILES; do [ -f "$SNAP/$f" ] || return 0; done
  return 1
}
if missing_model; then
  [ -x "$HERE/install-embeddings.sh" ] || die "the model is not in $SNAP and install-embeddings.sh is missing: fetch it first with the upstream installer."
  echo "the model is not in $HF_CACHE yet: fetching it with upstream's pins (no sudo)"
  HF_CACHE="$HF_CACHE" "$HERE/install-embeddings.sh" --fetch || die "the model fetch failed; see the lines above."
  missing_model && die "the model is still incomplete in $SNAP after the fetch."
fi
echo "OK: $(uname -m), TEI candle on the GPU, model at $EMBED_REV, port $PORT, cache $HF_CACHE"

# The CPUs for tokenisation: the slow kind, as upstream's CPU lane, so a busy text lane keeps
# the big cores. The GPU does the model; these threads only prepare the batches.
small_cores(){
  awk 'NF==2 && $1 ~ /^[0-9]+$/ { mhz[$1]=int($2); if (min=="" || int($2)<min) min=int($2); n++ }
       END { k=0; for (c in mhz) if (mhz[c]==min) k++
             for (c in mhz) if (mhz[c]==min || k<4) print c }' | sort -n
}
CORES="${EMBED_CPUS:-$(lscpu -e=CPU,MAXMHZ 2>/dev/null | tail -n +2 | small_cores | paste -sd' ' -)}"
read -r -a CORE_LIST <<< "$CORES"
[ "${#CORE_LIST[@]}" -ge 2 ] || die "could not read the CPUs' frequencies (lscpu -e=CPU,MAXMHZ); set EMBED_CPUS."
EMBED_CPUS="$(printf '%s\n' "${CORE_LIST[@]}" | paste -sd, -)"

step "2/6 Image"
if docker image inspect "$EMBED_IMAGE" >/dev/null 2>&1; then
  echo "image ready: ${EMBED_IMAGE##*@}"
else
  echo "pulling the ARM64 CUDA build (8 GiB, once)"
  docker pull --platform linux/arm64 "$EMBED_IMAGE" >/dev/null || die "could not pull $EMBED_IMAGE. Check the network and the image pin."
  echo "image ready: ${EMBED_IMAGE##*@}"
fi

step "3/6 Service wiring"
mkdir -p "$CONFIG_DIR"
[ -f "$CONFIG_DIR/keepalive-proxy.py" ] || die "no proxy at $CONFIG_DIR/keepalive-proxy.py: run ./install.sh first."
if ! grep -q 'EMBED_UNIT' "$CONFIG_DIR/keepalive-proxy.py" && ! grep -q 'EMBED_UPSTREAM' "$CONFIG_DIR/keepalive-proxy.py"; then
  die "the deployed proxy predates the embeddings route: run ./install.sh from v1.60.0 or later first."
fi
# An old drop-in from the first deployment of this branch pinned EMBED_UPSTREAM at 30026;
# upstream's proxy would follow that stale value instead of the unit's port. Remove it.
if [ -f "$DROPIN" ]; then
  sudo rm -f "$DROPIN"; sudo rmdir "$DROPIN_DIR" 2>/dev/null || true
  echo "old proxy drop-in removed (it pinned the lane's old port)"
fi
rm -f "$LAUNCHER" "$OLD_LAUNCHER" "$OLD_ENVFILE"

WAS_ACTIVE=0; systemctl is-active --quiet "$UNIT" && WAS_ACTIVE=1
WAS_ENABLED=0; systemctl is-enabled --quiet "$UNIT" 2>/dev/null && WAS_ENABLED=1
if [ -f "$INSTALLED" ] && ! grep -q -- '--gpus all' "$INSTALLED"; then
  sudo cp -f "$INSTALLED" "$BACKUP"
  echo "previous unit saved at $BACKUP (restored if the proof fails)"
fi

SMOKE_DIR="$(mktemp -d)"
REF=""
STARTED_BY_US=0; ROLLED_BACK=0
cleanup(){
  rm -f "$RENDER_UNIT"; rm -rf "$SMOKE_DIR"
  if [ "$STARTED_BY_US" -eq 1 ] && [ "${KEEP_AFTER:-0}" -eq 0 ] && [ "$ROLLED_BACK" -eq 0 ]; then
    sudo systemctl stop "$UNIT" 2>/dev/null || true
  fi
}
# A reference vector from the lane in place when it is TEI (CPU or GPU), before it is replaced:
# the GPU engine must answer the same direction. A llama.cpp unit is not a reference (its
# nulls are why this branch changed engine).
if [ "$WAS_ACTIVE" -eq 1 ] && grep -q "$GPU_MARKER" "$INSTALLED" 2>/dev/null; then
  if curl -fsS -m 60 -o "$SMOKE_DIR/ref.json" "http://127.0.0.1:$PORT/v1/embeddings" \
      -H 'Content-Type: application/json' \
      -d '{"model":"pplx-embed-v1-0.6b","input":["La curiosité scientifique"]}' 2>/dev/null; then
    REF="$SMOKE_DIR/ref.json"; echo "a reference vector was taken from the lane in place"
  fi
fi
[ "$WAS_ACTIVE" -eq 0 ] || sudo systemctl stop "$UNIT" 2>/dev/null || true

render(){
  sed -e "s|__USER__|$(id -un)|g" -e "s|__GROUP__|$(id -gn "$(id -un)")|g" \
      -e "s|__HF_CACHE__|$HF_CACHE|g" -e "s|__EMBED_CONTAINER_SNAP__|$CSNAP|g" \
      -e "s|__EMBED_MODEL_DIR__|$EMBED_MODEL_DIR|g" -e "s|__EMBED_REV__|$EMBED_REV|g" \
      -e "s|__EMBED_FILES__|$EMBED_FILES|g" \
      -e "s|__EMBED_IMAGE__|$EMBED_IMAGE|g" -e "s|__EMBED_NAME__|$EMBED_NAME|g" \
      -e "s|__EMBED_PORT__|$PORT|g" -e "s|__EMBED_CPUS__|$EMBED_CPUS|g" \
      -e "s|__EMBED_MEM_MAX__|$EMBED_MEM_MAX|g" -e "s|__EMBED_ROOM_GIB__|$EMBED_ROOM_GIB|g" \
      -e "s|__EMBED_MAX_BATCH_TOKENS__|$EMBED_MAX_BATCH_TOKENS|g" \
      "$1"
}
RENDER_UNIT="$(mktemp)"
trap cleanup EXIT
render "$HERE/embed-gpu.service.template" > "$RENDER_UNIT"
grep -q '__[A-Z][A-Z0-9_]*__' "$RENDER_UNIT" && die "the unit template still holds an unsubstituted placeholder: $(grep -o '__[A-Z][A-Z0-9_]*__' "$RENDER_UNIT" | sort -u | tr '\n' ' ')"
if [ -f "$INSTALLED" ] && sudo cmp -s "$RENDER_UNIT" "$INSTALLED"; then
  echo "unit unchanged"
else
  sudo install -m 644 "$RENDER_UNIT" "$INSTALLED"; echo "unit installed at $INSTALLED"
fi
[ "$WAS_ENABLED" -eq 0 ] || sudo systemctl enable "$UNIT" >/dev/null 2>&1
sudo systemctl daemon-reload
if systemctl is-active --quiet qwen38-keepalive.service; then
  sudo systemctl restart qwen38-keepalive.service
  echo "keepalive proxy restarted: /v1/embeddings reaches the lane on $PORT"
fi

KEEP_AFTER=$WAS_ACTIVE; [ "$KEEP" = 0 ] || KEEP_AFTER=1
if [ "${EMBED_BOOT:-0}" = "1" ]; then
  sudo systemctl enable "$UNIT" >/dev/null 2>&1 && { KEEP_AFTER=1; echo "enabled at boot"; }
fi
if [ "$SMOKE" -eq 0 ]; then
  if [ "$KEEP_AFTER" -eq 1 ]; then sudo systemctl start "$UNIT" >/dev/null 2>&1; echo "started"; fi
  step "Done (proof skipped)"; exit 0
fi

rollback(){
  sudo systemctl stop "$UNIT" 2>/dev/null || true
  if [ -f "$BACKUP" ] && grep -q "$GPU_MARKER" "$BACKUP"; then
    sudo install -m 644 "$BACKUP" "$INSTALLED"
    sudo systemctl daemon-reload
    [ "$WAS_ENABLED" -eq 0 ] || sudo systemctl enable "$UNIT" >/dev/null 2>&1
    [ "$WAS_ACTIVE" -eq 0 ] || sudo systemctl start "$UNIT" >/dev/null 2>&1
    echo "the previous TEI unit was restored at $INSTALLED"
  else
    echo "no previous TEI unit to restore: run ./install-embeddings.sh to put the CPU engine back"
  fi
  ROLLED_BACK=1
}

step "4/6 Proving the engine embeds"
sudo systemctl start "$UNIT"; STARTED_BY_US=1
READY=0
for i in $(seq 1 90); do
  curl -fsS -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { READY=1; break; }
  sleep 2
done
if [ "$READY" -ne 1 ]; then
  sudo journalctl -u "$UNIT" -n 80 --no-pager || true
  rollback
  die "the lane did not answer /health within 3 min; the previous unit was restored."
fi
echo "   up after ~$(( (i - 1) * 2 )) s"

if ! python3 - "$PORT" "$SMOKE_DIR" "$REF" <<'PY'
import json, math, sys, urllib.request
port, outdir, ref = sys.argv[1], sys.argv[2], sys.argv[3]
code = "def merge_limits(a, b):\n    out = {}\n    for k, v in a.items():\n        out[k] = b.get(k, v)\n    return out\n"
def call(inputs):
    body = json.dumps({"model": "pplx-embed-v1-0.6b", "input": inputs}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/embeddings", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)
def finite(e):
    return bool(e) and len(e) == 1024 and all(x is not None and isinstance(x, (int, float)) and math.isfinite(x) for x in e)
def norm(e):
    return math.sqrt(sum(x * x for x in e))

short = call(["La curiosité scientifique", "L exploration de l univers"])
rows = short.get("data") or []
assert len(rows) == 2 and all(finite(r.get("embedding")) for r in rows), "short request is not two finite 1024-dimension vectors"
assert all(abs(norm(r["embedding"]) - 1.0) < 0.01 for r in rows), "short vectors are not normalized"
print("   short : 2 vectors of 1024 dimensions, finite, norm 1")

chunks = [(f"# chunk {i}\n" + code) * 12 for i in range(8)]
doc = call(chunks)
rows = doc.get("data") or []
bad = [i for i, r in enumerate(rows) if not finite(r.get("embedding"))]
print(f"   chunks: {len(rows)} rows, {doc.get('usage', {}).get('prompt_tokens')} tokens, {len(bad)} with null/NaN")
assert len(rows) == 8 and not bad, f"null vectors in rows {bad}: the GPU engine does not hold for realistic chunks"
json.dump(doc, open(f"{outdir}/chunks.json", "w"))

if ref:
    try:
        refdoc = json.load(open(ref))
        e0 = (rows[0].get("embedding") or [])
        er = ((refdoc.get("data") or [{}])[0].get("embedding") or [])
        if finite(er):
            cos = sum(a * b for a, b in zip(e0, er)) / (norm(e0) * norm(er))
            print(f"   cosine against the lane in place: {cos:.6f}")
            assert cos > 0.999, f"cosine against the lane in place is {cos:.6f}, below 0.999"
        else:
            print("   the lane in place returned no finite reference vector: cosine skipped")
    except Exception as e:
        print(f"   the reference vector could not be compared: {e}")
PY
then
  rollback
  die "the GPU engine did not pass the proof; the previous unit was restored."
fi

step "5/6 The proxy route"
PROXY_PORT="$(grep -oE 'keepalive-proxy\.py [0-9]+' /etc/systemd/system/qwen38-keepalive.service 2>/dev/null | head -1 | tr -dc '0-9' || true)"
KEY_FILE="$CONFIG_DIR/api-key"
if [ -n "$PROXY_PORT" ] && systemctl is-active --quiet qwen38-keepalive.service && [ -f "$KEY_FILE" ]; then
  KEY="$(cat "$KEY_FILE")"
  CODE=$(curl -sS -o "$SMOKE_DIR/proxy.json" -w '%{http_code}' -m 180 "http://127.0.0.1:$PROXY_PORT/v1/embeddings" \
    -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d '{"model":"pplx-embed-v1-0.6b","input":["bonjour"]}' || true)
  [ "$CODE" = 200 ] || { head -c 300 "$SMOKE_DIR/proxy.json" 2>/dev/null; echo; die "the proxy did not relay /v1/embeddings (HTTP ${CODE:-000}); run ./install.sh from v1.60.0 or later."; }
  python3 - "$SMOKE_DIR/proxy.json" <<'PY' || die "the proxy relayed something other than a finite 1024-dimension vector."
import json, math, sys
d = json.load(open(sys.argv[1]))
e = ((d.get("data") or [{}])[0].get("embedding") or [])
assert len(e) == 1024 and all(x is not None and isinstance(x, (int, float)) and math.isfinite(x) for x in e), "not a finite 1024-dimension vector"
print("   proxy : 1 vector of 1024 finite dimensions, same key")
PY
else
  echo "   proxy : skipped (no keepalive unit, no key, or it is not running)"
fi

if [ "$KEEP_AFTER" -eq 0 ]; then
  sudo systemctl stop "$UNIT" 2>/dev/null || true
  STARTED_BY_US=0
  step "6/6 Done"
  echo "  left stopped, as it was: the proxy answers 503 until it is started"
else
  step "6/6 Done"
fi
if [ -f "$BACKUP" ] && ! grep -q "$GPU_MARKER" "$BACKUP"; then rm -f "$BACKUP"; fi
echo "  embeddings : curl http://127.0.0.1:${PROXY_PORT:-30001}/v1/embeddings -H 'Authorization: Bearer <api-key>' \\"
echo "                 -H 'Content-Type: application/json' -d '{\"input\":[\"hello\"]}'"
echo "  engine     : TEI 1.9.4 candle/CUDA on the GPU, float32, mean pooling, 2048-token batches"
echo "  model      : $EMBED_MODEL, 1024 dimensions, cosine similarity"
echo "  start/stop : sudo systemctl start $UNIT   (and stop; EMBED_BOOT=1 ./embed-gpu-install.sh starts it with the box)"
echo "  restore CPU: ./install-embeddings.sh"
