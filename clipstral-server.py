#!/usr/bin/env python3
"""The Clipstral lane's server: Mistral's Multimodal Embed 1B on the CPU, POST /v1/embeddings on loopback.

Texts and images, in one space of 1,024 dimensions, each vector of norm 1. The request is the one of Mistral's own
embeddings API (docs.mistral.ai/api/endpoint/embeddings, read on 2026-12-01): `input` is a string, an image chunk
({"type": "image_url", "image_url": "data:image/png;base64,..."}, or "image_url": {"url": ...}), or a list of both. A
string that is the data: URL of an image is that image too, for the clients whose `input` holds strings alone (OpenAI's
SDK, LiteLLM). An image comes inside the request, in base64: the lane reaches no network, and an http URL is refused.

    python3 -I clipstral-server.py --model-id <the snapshot's folder> [--host 127.0.0.1] [--port 30030] [--threads 10]
                                   [--products bf16]

It has no key, and listens on loopback alone: the keepalive proxy on :30001 checks the box's key and relays the requests
that name this model (docs/clipstral-lane.md). One batch is computed at a time, and the batches of two requests take
turns in the order they came; a short text passes between two layers of another's batch, so that a query waits for a layer
of an indexing job. Of an image's file the decoder gets its pixels' part alone: what its metadata costs to read is its
sender's to choose.
"""
import argparse
import base64
import io
import json
import os
import queue
import re
import select
import signal
import socket
import struct
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NAME = "mistral-multimodal-embed-1b"
DIM = 1024
MAX_BODY = 64 * 1024 * 1024         # one request, its images in base64 included
MAX_INPUTS = 2048                   # as OpenAI's API
MAX_TOKENS = 8192                   # of one text: the attention of a longer one costs the CPU minutes
MAX_REQUEST_TOKENS = 300_000        # of a request's texts, as OpenAI's API: five minutes of this lane
MAX_REQUEST_IMAGES = 256            # of a request: as long
MAX_IMAGE = 20 * 1024 * 1024        # of one image's file
MAX_PIXELS = 50_000_000             # of one image, decoded
MAX_SIDE = 65_535                   # of one image, JPEG's own: the resize's weights are as wide as it
MAX_PARTS = 100_000                 # segments, chunks or blocks of one image's file: what is read of it costs its size, not their number
MAX_SCANS = 100                     # of one JPEG: a progressive one has ten or so, and each costs a pass over every pixel
BATCH_TOKENS = 4096                 # of one batch of texts, padding included
BATCH_IMAGES = 4                    # of one batch of images of one size
SHORT_TOKENS = 256                  # of a request of one batch of texts that passes between two layers of another's
FORMATS = ("PNG", "JPEG", "WEBP", "GIF")
NOT_PIXELS = {*range(0xE1, 0xEE), 0xEF, 0xFE}       # a JPEG's segments no pixel is read with: EXIF, ICC, XMP, comments and the like
TURNS = {2: "FLIP_LEFT_RIGHT", 3: "ROTATE_180", 4: "FLIP_TOP_BOTTOM", 5: "TRANSPOSE", 6: "ROTATE_270", 7: "TRANSVERSE",
         8: "ROTATE_90"}            # what shows an image upright, by the orientation its EXIF says
DATA_URL = re.compile(r"data:image/[a-z0-9.+-]{1,64}(?:;[a-z0-9=._+-]{1,64}){0,8};base64,", re.IGNORECASE)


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


# -- an image's file -------------------------------------------------------------------------------------------------------
# Pillow reads every piece of metadata of a file it opens, and some of them cost much more than they weigh: an EXIF block of
# 320 KB whose entries all point at the same bytes takes 8 GB, a GIF's comment its length squared (review of v1.60.0).
def upright(tiff):
    """The orientation an EXIF block says, 1 to 8, or None: that entry of its first directory, and nothing else of it."""
    try:
        order = {b"II*\0": "<", b"MM\0*": ">"}[bytes(tiff[:4])]
        at = struct.unpack_from(order + "I", tiff, 4)[0]
        for i in range(min(struct.unpack_from(order + "H", tiff, at)[0], 512)):
            tag, kind, count, value = struct.unpack_from(order + "HHIH", tiff, at + 2 + 12 * i)
            if tag == 0x0112:
                return value if (kind, count) == (3, 1) and 1 <= value <= 8 else None
    except (KeyError, struct.error):
        pass
    return None


# a marker after a JPEG's coded pixels: no stuffed 0xFF, no restart, no fill byte
MARK = re.compile(rb"\xff([^\x00\xd0-\xd7\xff])")


def end_of_jpeg(raw, i):
    """Where a JPEG ends, read from its first scan: at its end mark, as a decoder reads it. What follows is none of its
    pixels: a phone's "motion photo" has its film there, in which the two bytes of a scan come by chance, and over 100
    scans were counted in it (review of v1.60.0)."""
    scans = 0
    for _ in range(MAX_PARTS):
        mark = MARK.search(raw, i)
        if not mark:
            return len(raw)                          # cut short: its decoder's to say
        kind, i = mark.group(1)[0], mark.end()
        if kind == 0xD9:
            return i
        scans += kind == 0xDA
        if scans > MAX_SCANS:
            raise ValueError("more scans than a JPEG has")
        if kind >= 0xC0 and kind != 0xD8:            # what lies in its segment is no marker
            i += int.from_bytes(raw[i:i + 2], "big")
    raise ValueError("more segments than a JPEG has")


def bare_jpeg(raw):
    keep, turn, i = [raw[:2]], None, 2
    for _ in range(MAX_PARTS):
        i = raw.index(b"\xff", i)
        while raw[i + 1] == 0xFF:                    # a marker may be preceded by any number of these
            i += 1
        kind, size = raw[i + 1], int.from_bytes(raw[i + 2:i + 4], "big")
        if kind == 0xDA:                             # the first scan: from here to its end the file is the decoder's
            return b"".join([*keep, raw[i:end_of_jpeg(raw, i)]]), turn
        if kind < 0xC0 or 0xD0 <= kind <= 0xD9:      # alone, with no segment behind it
            i += 2
            continue
        part, i = raw[i:i + 2 + size], i + 2 + size
        if kind == 0xE1 and turn is None and part[4:10] == b"Exif\0\0":
            turn = upright(part[10:])
        if kind not in NOT_PIXELS:
            keep.append(part)
    raise ValueError("more segments than a JPEG has")


def bare_png(raw):
    keep, turn, i = [raw[:8]], None, 8
    for _ in range(MAX_PARTS):
        size, kind = int.from_bytes(raw[i:i + 4], "big"), raw[i + 4:i + 8]
        if kind in (b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND"):
            keep.append(raw[i:i + 12 + size])
        elif kind == b"eXIf" and turn is None:
            turn = upright(raw[i + 8:i + 8 + min(size, 65536)])
        i += 12 + size
        if kind == b"IEND" or i >= len(raw):
            return b"".join(keep), turn
    raise ValueError("more chunks than a PNG has")


def bare_gif(raw):
    """Its first frame: the rest of it, and its comments, are left."""
    def table(flags):
        return 6 << (flags & 7) if flags & 0x80 else 0
    i = 13 + table(raw[10])
    keep, left = [raw[:i]], MAX_PARTS
    while left > 0:
        start, kind, label = i, raw[i], raw[i + 1]
        if kind not in (0x21, 0x2C):
            raise ValueError("no frame")
        i += 2 if kind == 0x21 else 11 + table(raw[i + 9])
        while raw[i] and left > 0:
            i, left = i + raw[i] + 1, left - 1
        i, left = i + 1, left - 1
        if kind == 0x2C or label == 0xF9:            # the frame, and what says which of its colours is transparent
            keep.append(raw[start:i])
        if kind == 0x2C:
            return b"".join(keep) + b";", None
    raise ValueError("more blocks than a GIF's first frame has")


def bare(raw):
    """(the format, the file with what its pixels need alone, the orientation it says). An EXIF block of a WebP is read
    once it is opened, whose decoder takes it as it comes."""
    if raw[:3] == b"\xff\xd8\xff":
        return ("JPEG", *bare_jpeg(raw))
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return ("PNG", *bare_png(raw))
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return ("GIF", *bare_gif(raw))
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "WEBP", raw, None
    raise ValueError("no format this lane reads")


# -- the model -------------------------------------------------------------------------------------------------------------
class Turns:
    """One thread computes, as torch keeps a team of threads for each that does (fifty requests computing on their own reached
    the container's limit, which ends the process): batch after batch, in the order they came. A short one passes sooner,
    between two layers of another."""

    def __init__(self):
        self.thread, self.short = ThreadPoolExecutor(1), queue.SimpleQueue()

    def take(self, work, short):
        """What work() gives, at its turn."""
        done = Future()

        def run():
            try:
                done.set_result(work())
            except BaseException as e:                # noqa: BLE001 (its request's, whoever's layers it passed between)
                done.set_exception(e)
        if short:
            self.short.put(run)
        self.thread.submit(self.let_pass if short else run)
        return done.result()

    def let_pass(self):
        """One of the short batches that wait, if any does: between two layers, or at the turn of the one that found it taken."""
        try:
            run = self.short.get_nowait()
        except queue.Empty:
            return
        run()


class Engine:
    """Clipstral and its tokenizer, on this process's CPUs."""

    def __init__(self, folder, threads, products):
        import torch
        from tokenizers import Tokenizer

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # python -I leaves its folder out
        import clipstral_model
        torch.set_num_threads(threads)
        self.torch, self.lib = torch, clipstral_model
        clipstral_model.MATMUL = {"bf16": "bf16", "fp32": "ieee"}[products]
        self.tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        # a text is words, never the model's own marks: "</s>" inside one would be where its vector is read
        self.tok.encode_special_tokens = True
        # its longest token, in bytes: a text of more of them than MAX_TOKENS such tokens hold is refused unread
        self.longest = max(map(len, self.tok.get_vocab(with_added_tokens=False)))
        self.model = clipstral_model.Clipstral.load(folder)
        self.turns = Turns()

    def opened(self, raw, where):
        """An image of the request by its header, nothing of it decoded and none of it kept open: its file with the turn its
        EXIF asks for, as any viewer shows it (a phone writes a portrait on its side), and the sides the model takes it
        at."""
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None       # the checks below stand in its place, with their words
        if len(raw) > MAX_IMAGE:
            raise Bad(f"{where} is a file of {len(raw)} bytes, over {MAX_IMAGE // (1024 * 1024)} MiB")
        try:
            kind, clean, turn = bare(raw)
            with Image.open(io.BytesIO(clean), formats=(kind,)) as im:
                w, h = im.size
                if kind == "WEBP":
                    turn = upright((im.info.get("exif") or b"")[:65536].removeprefix(b"Exif\0\0"))
        except MemoryError:
            raise
        except Exception:                             # noqa: BLE001 (what a decoder raises on a file that is not one)
            raise Bad(f"{where} is not an image this lane reads ({', '.join(FORMATS)})") from None
        if not w * h:
            raise Bad(f"{where} is {w}x{h}: it holds nothing")
        if w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
            raise Bad(f"{where} is {w}x{h}, over {MAX_PIXELS // 1_000_000} million pixels or {MAX_SIDE:,} on a side")
        return (kind, clean, turn), self.lib.sides(*((h, w) if turn in (5, 6, 7, 8) else (w, h)))

    def decoded(self, kind, clean, turn):
        """An image of the request, whole and upright. A gray one of 16 bits is brought to 8: Pillow makes it white."""
        from PIL import Image
        im = Image.open(io.BytesIO(clean), formats=(kind,))
        im.load()
        if im.mode.startswith("I"):
            im = im.convert("I").point(lambda v: v * (1 / 257)).convert("L")
        return im.transpose(Image.Transpose[TURNS[turn]]) if turn in TURNS else im

    def images(self, some, between=None):
        """The vectors of images of one size, [(where, what opened() gave)]: decoded one by one, so one image is held whole
        at a time. between() is called after each, and after each layer."""
        ready = []
        for where, what in some:
            try:
                im = self.decoded(*what)
            except MemoryError:
                raise
            except Exception as e:                    # noqa: BLE001 (what a decoder raises on a file that is not whole)
                raise Bad(f"{where} cannot be read whole: {type(e).__name__}") from None
            ready.append(self.lib.fit(im))
            del im
            if between:
                between()
        return self.numbers(self.model.images(ready, between))

    def numbers(self, vectors):
        """The vectors as lists of floats. One that is not a number is an error, never an answer an index would keep."""
        if not self.torch.isfinite(vectors).all():
            raise ArithmeticError("a vector holds a value that is not a number")
        return vectors.tolist()

    def texts(self, ids, between=None):
        """The vectors of texts, each the list of its tokens."""
        torch, n = self.torch, max(map(len, ids))
        row = torch.zeros(len(ids), n, dtype=torch.long)
        keep = torch.zeros(len(ids), n, dtype=torch.bool)
        for r, x in enumerate(ids):
            row[r, :len(x)] = torch.tensor(x)
            keep[r, :len(x)] = True
        return self.numbers(self.model.texts(row, keep, between))

    def encode(self, inputs, gone=lambda: False):
        """Each input's vector (a list of floats) and its tokens, in order. The whole request is read before any of it is
        computed, so that one refused costs nothing."""
        out, tokens, texts, ids, images = [None] * len(inputs), [0] * len(inputs), [], [], {}
        total, pictures = 0, sum(kind == "image" for kind, _ in inputs)
        if pictures > MAX_REQUEST_IMAGES:
            raise Bad(f"this request holds {pictures} images, over {MAX_REQUEST_IMAGES}: send its inputs in several")
        for i, (kind, x) in enumerate(inputs):
            if kind == "text":
                if len(x) > MAX_TOKENS * self.longest:
                    raise Bad(f"input[{i}] is {len(x)} characters, over {MAX_TOKENS} tokens: send it in parts")
                try:
                    x.encode()
                except UnicodeEncodeError:
                    raise Bad(f"input[{i}] holds half a character (a surrogate alone): cut texts between characters") from None
                got = self.tok.encode(x).ids
                if len(got) > MAX_TOKENS:
                    raise Bad(f"input[{i}] is {len(got)} tokens, over {MAX_TOKENS}: send it in parts")
                texts.append(i)
                ids.append(got)
                tokens[i] = len(got)
                total += len(got)
                if total > MAX_REQUEST_TOKENS:
                    raise Bad(f"this request holds over {MAX_REQUEST_TOKENS} tokens of text: send its inputs in several")
            else:
                what, size = self.opened(x, f"input[{i}]")
                images.setdefault(size, []).append((i, what))
                tokens[i] = size[0] // self.lib.GRID * (size[1] // self.lib.GRID)
        work = [([texts[k] for k in group], self.texts, [ids[k] for k in group])
                for group in batches([len(x) for x in ids], BATCH_TOKENS)]
        for some in images.values():
            work += [([i for i, _ in some[a:a + BATCH_IMAGES]], self.images, [(f"input[{i}]", what) for i, what in some[a:a + BATCH_IMAGES]])
                     for a in range(0, len(some), BATCH_IMAGES)]
        short = len(work) == 1 and not images and sum(map(len, ids)) <= SHORT_TOKENS
        between = None if short else self.turns.let_pass
        for at, compute, what in work:
            for i, v in zip(at, self.turns.take(lambda: self.one(compute, what, gone, between), short)):
                out[i] = v
        return out, tokens

    @staticmethod
    def one(compute, what, gone, between):
        """A batch at its turn, unless its client left while it waited."""
        if gone():
            raise Gone
        return compute(what, between)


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
    """`state` holds the engine once it is loaded ("engine"): until then /health and /v1/embeddings answer 503."""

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
            try:
                self.end_headers()
                self.wfile.write(body)
            except OSError:                           # its client left meanwhile
                self.close_connection, unread, code = True, False, f"{code} gone"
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
            """The body, or None once refused: over the cap, or with no length. A body sent in chunks has none: the proxy, and
            every client of /v1/embeddings read for this lane, sends a Content-Length."""
            try:
                n = int(self.headers.get("Content-Length") or -1)
            except ValueError:
                n = -1
            if n < 0 or self.headers.get("Transfer-Encoding") is not None:
                return self._err(411, "the request has no Content-Length, or not one")
            if n > MAX_BODY:
                return self._err(413, f"the request body is over {MAX_BODY // (1024 * 1024)} MiB")
            self._read_whole = True
            return self.rfile.read(n)

        def _gone(self):
            """Whether the client closed its side while its request waited or was computed."""
            try:
                poller = select.poll()                # select() refuses a descriptor past 1024
                poller.register(self.connection, select.POLLIN)
                return bool(poller.poll(0)) and not self.connection.recv(1, socket.MSG_PEEK)
            except (OSError, ValueError):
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
                return None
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


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128            # Python's 5: the sixth connection of a burst waited a second for its SYN to be sent again


def main():
    ap = argparse.ArgumentParser(description="the Clipstral lane's server (see the module docstring)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30030)
    ap.add_argument("--model-id", required=True, help="the snapshot's folder: model.safetensors and tokenizer.json")
    ap.add_argument("--revision", help="the snapshot's revision, for the readers of the unit: nothing reads it here")
    ap.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--products", choices=("bf16", "fp32"), default="bf16",
                    help="how the matrices are multiplied: on the cores' bf16 instructions, or in float32")
    a = ap.parse_args()
    # The container's first process, which the kernel gives no default for SIGTERM: without this docker stop waited its
    # 20 s and killed it, and systemd read that exit, 137, as a failure at every stop of the lane.
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    state = {}
    srv = Server((a.host, a.port), make_handler(state))

    def load():
        t0 = time.time()
        try:
            state["engine"] = Engine(a.model_id, a.threads, a.products)
        except BaseException as e:                    # noqa: BLE001 (said, then the unit ends: systemd starts it again)
            log(f"the model did not load: {type(e).__name__}: {e}\n")
            os._exit(1)
        log(f"{NAME} ready on {a.host}:{a.port}: products in {a.products}, {a.threads} threads, loaded in {time.time() - t0:.1f} s\n")
    threading.Thread(target=load, daemon=True).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
