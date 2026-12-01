#!/usr/bin/env python3
"""The Clipstral lane's server: Mistral's Multimodal Embed 1B on the CPU, POST /v1/embeddings on loopback.

Texts and images, in one space of 1,024 dimensions, each vector of norm 1. The request is the one of Mistral's own
embeddings API (docs.mistral.ai/api/endpoint/embeddings, read on 2026-12-01): `input` is a string, an image chunk
({"type": "image_url", "image_url": "data:image/png;base64,..."}, or "image_url": {"url": ...}), or a list of both. A
string that is the data: URL of an image is that image too, for the clients whose `input` holds strings alone (OpenAI's
SDK, LiteLLM). An image comes inside the request, in base64: the lane reaches no network, and an http URL is refused.

    python3 -I clipstral-server.py --model-id <the snapshot's folder> [--host 127.0.0.1] [--port 30030] [--threads 10]
                                   [--dtype bf16]

It has no key, and listens on loopback alone: the keepalive proxy on :30001 checks the box's key and relays the requests
that name this model (docs/clipstral-lane.md). One batch is computed at a time, and the batches of two requests take
turns in the order they came: a query waits for one batch of an indexing job, not for the job.
"""
import argparse
import base64
import io
import json
import os
import re
import select
import socket
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NAME = "mistral-multimodal-embed-1b"
DIM = 1024
MAX_BODY = 64 * 1024 * 1024         # one request, its images in base64 included
MAX_INPUTS = 2048                   # as OpenAI's API
MAX_TOKENS = 8192                   # of one text: the attention of a longer one costs the CPU minutes
MAX_PIXELS = 50_000_000             # of one image, decoded
MAX_SIDE = 65_535                   # of one image, JPEG's own: the resize's weights are as wide as it
BATCH_TOKENS = 4096                 # of one batch of texts, padding included
BATCH_IMAGES = 4                    # of one batch of images of one size
FORMATS = ("PNG", "JPEG", "WEBP", "GIF")
TURNS = {2: "FLIP_LEFT_RIGHT", 3: "ROTATE_180", 4: "FLIP_TOP_BOTTOM", 5: "TRANSPOSE", 6: "ROTATE_270", 7: "TRANSVERSE",
         8: "ROTATE_90"}            # what shows an image upright, by the orientation its EXIF says
DATA_URL = re.compile(r"data:image/[a-z0-9.+-]+(?:;[a-z0-9=._+-]+)*;base64,", re.IGNORECASE)


class Bad(Exception):
    """A request this lane does not take, in words for its client."""


class Gone(Exception):
    """The client closed its connection: what is left of its request is not computed."""


def log(line):                      # one line per request; the tests silence it
    sys.stderr.write(line)


# -- the request -----------------------------------------------------------------------------------------------------------
def image_of(url, where):
    """The bytes of a data: URL."""
    m = DATA_URL.match(url)
    if not m:
        raise Bad(f"{where}: image_url takes the image itself, as a data: URL in base64 (data:image/png;base64,...): "
                  "this lane reaches no network")
    try:
        return base64.b64decode("".join(url[m.end():].split()), validate=True)
    except ValueError:
        raise Bad(f"{where}: the data: URL is not valid base64") from None


def inputs_of(req):
    """What a request asks to embed, in its order: ("text", str) and ("image", bytes)."""
    given = req.get("input")
    if isinstance(given, (str, dict)):
        given = [given]
    if not isinstance(given, list) or not given:
        raise Bad("'input' must be a string, an image chunk, or a list of them, and not empty")
    if len(given) > MAX_INPUTS:
        raise Bad(f"'input' holds {len(given)} entries, over {MAX_INPUTS}")
    out = []
    for i, x in enumerate(given):
        where = f"input[{i}]"
        if isinstance(x, dict) and x.get("type") == "text":
            x = x.get("text")
        if isinstance(x, str):
            if DATA_URL.match(x):
                out.append(("image", image_of(x, where)))
            elif x.strip():
                out.append(("text", x))
            else:
                raise Bad(f"{where} is an empty text")
        elif isinstance(x, dict) and x.get("type") == "image_url":
            url = x.get("image_url")
            url = url.get("url") if isinstance(url, dict) else url
            if not isinstance(url, str):
                raise Bad(f"{where}: image_url must be a string, or an object with a 'url'")
            out.append(("image", image_of(url, where)))
        elif isinstance(x, (int, list)):
            raise Bad(f"{where}: token ids are not taken (another model's ids would mean other words here): send the text")
        else:
            raise Bad(f"{where} must be a string or an image chunk ({{\"type\": \"image_url\", ...}})")
    return out


def wants(req):
    """How the vectors are written: "float" or "base64". A vector this model does not make is refused, never approximated."""
    for field in ("dimensions", "output_dimension"):
        if req.get(field) not in (None, DIM):
            raise Bad(f"'{field}' is {req[field]!r}: this model's vectors have {DIM} dimensions")
    if req.get("output_dtype") not in (None, "float"):
        raise Bad(f"'output_dtype' is {req['output_dtype']!r}: this lane writes floats")
    fmt = req.get("encoding_format") or "float"
    if fmt not in ("float", "base64"):
        raise Bad(f"'encoding_format' is {fmt!r}: float or base64")
    return fmt


def batches(lengths, budget):
    """Groups of indices, the near lengths together, so that padding costs little: `budget` at most in each, a longer one
    alone."""
    order, out, group = sorted(range(len(lengths)), key=lambda i: lengths[i]), [], []
    for i in order:
        if group and lengths[i] * (len(group) + 1) > budget:
            out.append(group)
            group = []
        group.append(i)
    return [*out, group] if group else out


class Turn:
    """A lock taken in the order it is asked for: an indexing job's next batch goes behind the query that came meanwhile.
    threading.Lock promises no order, and the thread that gives one back is the likeliest to take it again."""

    def __init__(self):
        self.cond, self.asked, self.served = threading.Condition(), 0, 0

    def __enter__(self):
        with self.cond:
            mine, self.asked = self.asked, self.asked + 1
            while mine != self.served:
                self.cond.wait()

    def __exit__(self, *_):
        with self.cond:
            self.served += 1
            self.cond.notify_all()


# -- the model -------------------------------------------------------------------------------------------------------------
class Engine:
    """Clipstral and its tokenizer, on this process's CPUs."""

    def __init__(self, folder, threads, dtype):
        import torch
        from tokenizers import Tokenizer

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # python -I leaves its folder out
        import clipstral_model
        torch.set_num_threads(threads)
        self.torch, self.lib = torch, clipstral_model
        self.dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        self.tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        # a text is words, never the model's own marks: "</s>" inside one would be where its vector is read
        self.tok.encode_special_tokens = True
        # its longest token, in bytes: a text of more of them than MAX_TOKENS such tokens hold is refused unread
        self.longest = max(map(len, self.tok.get_vocab(with_added_tokens=False)))
        self.model = clipstral_model.Clipstral.load(folder, dtype=self.dtype)
        self.turn = Turn()

    def opened(self, raw, where):
        """An image of the request by its header, nothing of it decoded and none of it kept open: its bytes with the turn
        its EXIF asks for, as any viewer shows it (a phone writes a portrait on its side), and the sides the model takes it
        at."""
        from PIL import Image, UnidentifiedImageError
        Image.MAX_IMAGE_PIXELS = None       # the checks below stand in its place, with their words
        try:
            with Image.open(io.BytesIO(raw), formats=FORMATS) as im:
                w, h = im.size
                try:
                    # Image's own: PngImageFile's decodes the whole image first, to look for an EXIF block behind it
                    turn = Image.Image.getexif(im).get(0x0112)
                except Exception:                     # noqa: BLE001 (an EXIF block that cannot be read turns nothing)
                    turn = None
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError, struct.error):
            raise Bad(f"{where} is not an image this lane reads ({', '.join(FORMATS)})") from None
        if not w * h:
            raise Bad(f"{where} is {w}x{h}: it holds nothing")
        if w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
            raise Bad(f"{where} is {w}x{h}, over {MAX_PIXELS // 1_000_000} million pixels or {MAX_SIDE:,} on a side")
        return (raw, turn), self.lib.sides(*((h, w) if turn in (5, 6, 7, 8) else (w, h)))

    def pixels(self, raw, turn):
        """An image as the model takes it. Nothing of it stays once it is returned."""
        from PIL import Image
        with Image.open(io.BytesIO(raw), formats=FORMATS) as im:
            return self.lib.fit(im.transpose(Image.Transpose[TURNS[turn]]) if turn in TURNS else im).to(self.dtype)

    def images(self, some):
        """The vectors of images of one size, [(where, what opened() gave)]: decoded one by one, so one image is held whole
        at a time."""
        ready = []
        for where, what in some:
            try:
                ready.append(self.pixels(*what))
            except (OSError, ValueError, SyntaxError, struct.error) as e:
                raise Bad(f"{where} cannot be read whole: {type(e).__name__}") from None
        return self.numbers(self.model.images(ready))

    def numbers(self, vectors):
        """The vectors as lists of floats. One that is not a number is an error, never an answer an index would keep."""
        if not self.torch.isfinite(vectors).all():
            raise ArithmeticError("a vector holds a value that is not a number")
        return vectors.tolist()

    def texts(self, ids):
        """The vectors of texts, each the list of its tokens."""
        torch, n = self.torch, max(map(len, ids))
        row = torch.zeros(len(ids), n, dtype=torch.long)
        keep = torch.zeros(len(ids), n, dtype=torch.bool)
        for r, x in enumerate(ids):
            row[r, :len(x)] = torch.tensor(x)
            keep[r, :len(x)] = True
        return self.numbers(self.model.texts(row, keep))

    def encode(self, inputs, gone=lambda: False):
        """Each input's vector (a list of floats) and its tokens, in order. The whole request is read before any of it is
        computed, so that one refused costs nothing."""
        out, tokens, texts, ids, images = [None] * len(inputs), [0] * len(inputs), [], [], {}
        for i, (kind, x) in enumerate(inputs):
            if kind == "text":
                if len(x) > MAX_TOKENS * self.longest:
                    raise Bad(f"input[{i}] is {len(x)} characters, over {MAX_TOKENS} tokens: send it in parts")
                got = self.tok.encode(x).ids
                if len(got) > MAX_TOKENS:
                    raise Bad(f"input[{i}] is {len(got)} tokens, over {MAX_TOKENS}: send it in parts")
                texts.append(i)
                ids.append(got)
                tokens[i] = len(got)
            else:
                what, size = self.opened(x, f"input[{i}]")
                images.setdefault(size, []).append((i, what))
                tokens[i] = size[0] // self.lib.GRID * (size[1] // self.lib.GRID)
        work = [([texts[k] for k in group], self.texts, [ids[k] for k in group])
                for group in batches([len(x) for x in ids], BATCH_TOKENS)]
        for some in images.values():
            work += [([i for i, _ in some[a:a + BATCH_IMAGES]], self.images, [(f"input[{i}]", what) for i, what in some[a:a + BATCH_IMAGES]])
                     for a in range(0, len(some), BATCH_IMAGES)]
        for at, compute, what in work:
            if gone():
                raise Gone
            with self.turn:
                vectors = compute(what)
            for i, v in zip(at, vectors):
                out[i] = v
        return out, tokens


# -- the routes ------------------------------------------------------------------------------------------------------------
def written(vector, fmt):
    """A vector as the answer writes it: base64 of its little-endian float32s, or its floats in the nine digits that give
    each float32 back."""
    if fmt == "base64":
        import array
        a = array.array("f", vector)
        if sys.byteorder != "little":
            a.byteswap()
        return base64.b64encode(a.tobytes()).decode()
    return [float(f"{x:.9g}") for x in vector]


def make_handler(state, name=NAME):
    """`state` holds the engine once it is loaded ("engine"): until then every route answers 503."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "qwen38-clipstral"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):          # one line per request, below
            pass

        def _send(self, code, obj, extra=None, note=""):
            body = json.dumps(obj, ensure_ascii=False).encode()
            unread = self.command == "POST" and not self._read_whole
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            if unread:
                # what is left of the body would be read as the next request of this connection
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            log(f"{self.command} {self.path} {code} {note}{time.time() - self._t0:.2f}s\n")
            if unread:
                self._linger()

        def _linger(self, idle_s=2.0, total_s=10.0):
            """After an answer that leaves a body unread: end our side, then read and drop what its client still sends, for
            a while. Closed at once, the socket answers it with a reset, and the reset takes the answer back."""
            self.close_connection = True
            try:
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(idle_s)
                end = time.monotonic() + total_s
                while time.monotonic() < end and self.connection.recv(65536):
                    pass
            except OSError:
                pass

        def _err(self, code, message, kind="invalid_request_error", extra=None):
            self._send(code, {"error": {"message": message, "type": kind}}, extra)

        def _body(self):
            """The body, or None when it is over the cap or its length is not a length. A body sent in chunks has none:
            the proxy, and every client of /v1/embeddings read for this lane, sends a Content-Length."""
            try:
                n = int(self.headers.get("Content-Length") or -1)
            except ValueError:
                n = -1
            if n < 0 or n > MAX_BODY or self.headers.get("Transfer-Encoding") is not None:
                return None
            self._read_whole = True
            return self.rfile.read(n)

        def _gone(self):
            """Whether the client closed its side while its request waited or was computed."""
            try:
                return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
            except OSError:
                return True

        def do_GET(self):
            self._t0, self._read_whole = time.time(), True
            path = self.path.split("?", 1)[0]
            ready = state.get("engine") is not None
            if path == "/health":
                self._send(200 if ready else 503, {"status": "ok" if ready else "loading"})
            elif path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "mistralai"}]})
            else:
                self._err(404, f"no route {path}")

        def do_POST(self):
            self._t0, self._read_whole = time.time(), False
            path = self.path.split("?", 1)[0]
            if path != "/v1/embeddings":
                return self._err(404, f"no route {path}")
            raw = self._body()
            if raw is None:
                return self._err(413, f"the request body is over {MAX_BODY // (1024 * 1024)} MiB, or has no valid length")
            engine = state.get("engine")
            if engine is None:
                return self._err(503, "the model is loading: try again in a few seconds", "engine_unavailable",
                                 {"Retry-After": "5"})
            try:
                req = json.loads(raw)
                if not isinstance(req, dict):
                    raise ValueError
            except (ValueError, RecursionError):
                return self._err(400, "the body must be a JSON object")
            try:
                fmt = wants(req)
                inputs = inputs_of(req)
                del raw, req                          # the images in base64, twice: not kept while the request waits its turn
                vectors, tokens = engine.encode(inputs, self._gone)
            except Bad as e:
                return self._err(400, str(e))
            except Gone:
                self.close_connection = True
                log(f"POST {path} gone {time.time() - self._t0:.2f}s\n")
                return None
            except Exception as e:                    # noqa: BLE001 (the engine's own message, not a trace)
                return self._err(500, f"the model did not compute it: {type(e).__name__}: {e}", "server_error")
            total, n = sum(tokens), sum(kind == "image" for kind, _ in inputs)
            return self._send(200, {"object": "list", "model": name, "usage": {"prompt_tokens": total, "total_tokens": total},
                                    "data": [{"object": "embedding", "index": i, "embedding": written(v, fmt)}
                                             for i, v in enumerate(vectors)]},
                              note=f"{len(inputs) - n} texts {n} images {total} tokens ")

    return Handler


def main():
    ap = argparse.ArgumentParser(description="the Clipstral lane's server (see the module docstring)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30030)
    ap.add_argument("--model-id", required=True, help="the snapshot's folder: model.safetensors and tokenizer.json")
    ap.add_argument("--revision", help="the snapshot's revision, for the readers of the unit: nothing reads it here")
    ap.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    a = ap.parse_args()
    state = {}
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(state))
    srv.daemon_threads = True

    def load():
        t0 = time.time()
        try:
            state["engine"] = Engine(a.model_id, a.threads, a.dtype)
        except BaseException as e:                    # noqa: BLE001 (said, then the unit ends: systemd starts it again)
            log(f"the model did not load: {type(e).__name__}: {e}\n")
            os._exit(1)
        log(f"{NAME} ready on {a.host}:{a.port}: {a.dtype}, {a.threads} threads, loaded in {time.time() - t0:.1f} s\n")
    threading.Thread(target=load, daemon=True).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
