#!/usr/bin/env python3
"""The Clipstral lane's server (clipstral-server.py), its model replaced by one that answers at once: what it takes, what
it refuses and in which words, the order of its answers, and what it does while the model loads or when its client
leaves. The model itself is proved on a box (install-clipstral.sh): CI has no torch."""
import base64
import http.client
import importlib.util
import json
import pathlib
import struct
import sys
import threading
import time
import types
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("clipstral_server", REPO / "clipstral-server.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
PNG = base64.b64encode(b"\x89PNG not read by these tests").decode()
URL = "data:image/png;base64," + PNG
CHUNK = {"type": "image_url", "image_url": URL}


class Words:
    """A tokenizer that counts words, with the two marks the model's adds."""

    def encode(self, text):
        return type("Enc", (), {"ids": [1, *range(3, 3 + len(text.split())), 2]})()


class Lib:
    GRID = 28

    @staticmethod
    def sides(w, h):
        return w, h


class Fake(S.Engine):
    """The engine with everything but its arithmetic: a text's vector says its length, an image's its place."""

    def __init__(self):     # noqa: super().__init__ reads the model
        self.tok, self.lib, self.turn, self.longest = Words(), Lib(), S.Turn(), 9
        self.calls, self.sizes = [], {}

    def opened(self, raw, where):
        if raw == b"broken":
            raise S.Bad(f"{where} is not an image this lane reads")
        return raw, self.sizes.get(raw, (56, 84))

    def images(self, some):
        self.calls.append(("images", [w for w, _ in some]))
        return [[float(w[6:-1]) + 0.5] * S.DIM for w, _ in some]

    def texts(self, ids):
        self.calls.append(("texts", [len(x) for x in ids]))
        return [[float(len(x))] * S.DIM for x in ids]


class WhatARequestAsks(unittest.TestCase):
    def test_a_text_an_image_and_a_list_of_both_in_order(self):
        raw = base64.b64decode(PNG)
        for given, want in (("a", [("text", "a")]), (["a", "b"], [("text", "a"), ("text", "b")]),
                            (CHUNK, [("image", raw)]), (URL, [("image", raw)]), (URL.upper().replace(PNG.upper(), PNG), [("image", raw)]),
                            ({"type": "image_url", "image_url": {"url": URL, "detail": "low"}}, [("image", raw)]),
                            ([CHUNK, "a", {"type": "text", "text": "b"}, URL],
                             [("image", raw), ("text", "a"), ("text", "b"), ("image", raw)]),
                            ("data:image/png;charset=utf-8;base64," + PNG[:8] + "\n " + PNG[8:], [("image", raw)]),
                            ("a page that quotes " + URL, [("text", "a page that quotes " + URL)])):
            with self.subTest(str(given)[:60]):
                self.assertEqual(S.inputs_of({"input": given}), want)

    def test_what_it_refuses_names_the_entry_and_why(self):
        for given, words in ((None, "'input' must be"), ([], "not empty"), (3, "'input' must be"), ("", "input[0] is an empty text"),
                             (["a", "  \n"], "input[1] is an empty text"), ([1, 2], "token ids"), ([["a"]], "token ids"),
                             (["a", {"type": "input_audio", "input_audio": "x"}], "input[1] must be a string or an image chunk"),
                             ({"type": "image_url"}, "image_url must be a string"), ([None], "input[0] must be"),
                             ({"type": "image_url", "image_url": "https://x.org/a.png"}, "this lane reaches no network"),
                             ({"type": "image_url", "image_url": "data:image/png,raw"}, "in base64"),
                             ({"type": "image_url", "image_url": "data:text/html;base64,AAAA"}, "data:image/png;base64"),
                             (CHUNK | {"image_url": "data:image/png;base64,%%%"}, "not valid base64"),
                             (["a"] * (S.MAX_INPUTS + 1), f"over {S.MAX_INPUTS}")):
            with self.subTest(str(given)[:60]):
                with self.assertRaises(S.Bad) as e:
                    S.inputs_of({"input": given} if given is not None else {})
                self.assertIn(words, str(e.exception))

    def test_the_vectors_it_makes_and_no_other(self):
        for ok in ({}, {"dimensions": 1024}, {"output_dimension": None, "output_dtype": "float"}, {"encoding_format": None}):
            self.assertEqual(S.wants(ok), "float")
        self.assertEqual(S.wants({"encoding_format": "base64"}), "base64")
        for bad in ({"dimensions": 256}, {"output_dimension": 1023}, {"output_dtype": "int8"}, {"encoding_format": "hex"},
                    {"dimensions": True}):
            with self.subTest(bad), self.assertRaises(S.Bad):
                S.wants(bad)


class HowItIsComputed(unittest.TestCase):
    def test_a_batch_holds_its_budget_and_every_input_is_in_one(self):
        lengths = [5, 900, 30, 4000, 31, 6, 9000, 900, 1]
        groups = S.batches(lengths, 4096)
        self.assertEqual(sorted(i for g in groups for i in g), list(range(len(lengths))))
        for g in groups:
            self.assertTrue(len(g) == 1 or max(lengths[i] for i in g) * len(g) <= 4096, g)
        self.assertEqual(S.batches([], 10), [])
        self.assertIn([6], groups, "one over the budget is computed, alone")

    def test_the_answers_keep_the_order_of_the_inputs(self):
        e = Fake()
        a, b = b"first", b"second"
        e.sizes = {a: (28, 28), b: (56, 56)}
        out, tokens = e.encode([("text", "one two three"), ("image", a), ("text", "one"), ("image", b), ("image", a)])
        self.assertEqual([v[0] for v in out], [5.0, 1.5, 3.0, 3.5, 4.5])
        self.assertEqual(tokens, [5, 1, 3, 4, 1])
        self.assertEqual([c for c in e.calls if c[0] == "images"], [("images", ["input[1]", "input[4]"]), ("images", ["input[3]"])],
                         "images of one size go together")

    def test_images_go_a_few_at_a_time(self):
        e = Fake()
        e.encode([("image", b"x")] * (2 * S.BATCH_IMAGES + 1))
        self.assertEqual([len(c[1]) for c in e.calls], [S.BATCH_IMAGES, S.BATCH_IMAGES, 1])

    def test_a_request_refused_costs_nothing(self):
        e = Fake()
        for bad in ([("text", "a"), ("text", "word " * S.MAX_TOKENS)], [("text", "a"), ("image", b"broken")]):
            with self.assertRaises(S.Bad):
                e.encode(bad)
        self.assertEqual(e.calls, [])

    def test_what_a_client_that_left_asked_is_not_computed(self):
        e, seen = Fake(), []

        def gone():
            seen.append(1)
            return len(seen) > 1
        with self.assertRaises(S.Gone):
            e.encode([("image", b"x")] * (3 * S.BATCH_IMAGES), gone)
        self.assertEqual(len(e.calls), 1)

    def test_turns_are_taken_in_the_order_they_are_asked(self):
        turn, order = S.Turn(), []

        def job(n):
            with turn:
                order.append(n)
        with turn:
            threads = []
            for n in range(6):
                t = threading.Thread(target=job, args=(n,))
                t.start()
                threads.append(t)
                end = time.monotonic() + 5
                while turn.asked < n + 2 and time.monotonic() < end:
                    time.sleep(0.001)
            time.sleep(0.05)
            self.assertEqual(order, [], "one at a time")
        for t in threads:
            t.join(5)
        self.assertEqual(order, list(range(6)))

    def test_a_vector_is_written_to_the_float(self):
        v = [0.1, -1.0, 3.0517578125e-05, 1 / 3]
        singles = list(struct.unpack("<4f", struct.pack("<4f", *v)))
        self.assertEqual(list(struct.unpack("<4f", base64.b64decode(S.written(singles, "base64")))), singles)
        back = S.written(singles, "float")
        self.assertEqual(list(struct.unpack("<4f", struct.pack("<4f", *back))), singles)
        self.assertLess(max(len(repr(x)) for x in back), 18)


class Opened:
    """What Pillow gives for an image of the request, as far as this lane reads it: b"<width>x<height> <what its EXIF says>"."""

    alive = []

    def __init__(self, raw):
        self.raw, (size, self.exif, *self.cut) = raw, raw.decode().split()
        self.size, self.decoded, self.closed = tuple(map(int, size.split("x"))), False, False
        self.alive.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def getexif(self):              # as PngImageFile's: the image is decoded first, to look behind it
        self.decoded = True
        return {}

    def transpose(self, how):
        self.decoded = True
        if self.cut:
            raise OSError("image file is truncated")
        return self, how


class AnImageOfTheRequest(unittest.TestCase):
    """What the lane reads of an image before its turn, and what it keeps of one after it, with Pillow's own ways (12.3.0): an
    image of a PNG's size was decoded at its opening, before any check of it, and kept so until the request ended
    (2026-12-01)."""

    def setUp(self):
        Opened.alive = []

        class Image:
            @staticmethod
            def getexif(im):
                if im.exif == "torn":
                    raise SyntaxError("not a TIFF file")
                return {} if im.exif == "none" else {0x0112: int(im.exif)}

        def opening(fp, formats=None):
            self.assertEqual(formats, S.FORMATS)
            raw = fp.read()
            if b"x" not in raw:
                raise pil.UnidentifiedImageError("cannot identify image file")
            return Opened(raw)
        pil, image = types.ModuleType("PIL"), types.ModuleType("PIL.Image")
        pil.UnidentifiedImageError = type("UnidentifiedImageError", (OSError,), {})
        image.open, image.Image, image.Transpose = opening, Image, {x: x.lower() for x in S.TURNS.values()}
        pil.Image = image
        patched = mock.patch.dict(sys.modules, {"PIL": pil, "PIL.Image": image})
        patched.start()
        self.addCleanup(patched.stop)
        self.e = object.__new__(S.Engine)
        self.e.dtype, self.fitted = "bf16", []

        class Pixels:
            def to(self, dtype):
                return self, dtype

        class Fits(Lib):
            @staticmethod
            def fit(im):
                self.fitted.append(im)
                return Pixels()
        self.e.lib = Fits()
        self.e.model = types.SimpleNamespace(images=lambda ready: Vectors([[0.5]] * len(ready)))
        self.e.torch = types.SimpleNamespace(isfinite=lambda v: types.SimpleNamespace(all=lambda: v.whole))

    def test_it_is_opened_by_its_header_and_let_go(self):
        (raw, turn), size = self.e.opened(b"640x480 none", "input[0]")
        self.assertEqual((raw, turn, size), (b"640x480 none", None, (640, 480)))
        self.assertEqual([(o.decoded, o.closed) for o in Opened.alive], [(False, True)])

    def test_its_sides_are_those_it_is_shown_with(self):
        for exif, size in (("1", (640, 480)), ("3", (640, 480)), ("6", (480, 640)), ("8", (480, 640)), ("5", (480, 640)),
                           ("torn", (640, 480)), ("77", (640, 480))):
            with self.subTest(exif):
                self.assertEqual(self.e.opened(b"640x480 " + exif.encode(), "input[0]")[1], size)
        self.assertFalse(any(o.decoded for o in Opened.alive))

    def test_one_too_large_is_refused_by_its_header(self):
        for raw, words in ((b"40000x40000 none", "40000x40000, over 50 million pixels"), (b"70000x10 none", "65,535 on a side"),
                           (b"0x9 none", "it holds nothing"), (b"nothing", "is not an image this lane reads")):
            with self.subTest(raw), self.assertRaises(S.Bad) as e:
                self.e.opened(raw, "input[3]")
            self.assertIn("input[3] is ", str(e.exception))
            self.assertIn(words, str(e.exception))
        self.assertFalse(any(o.decoded for o in Opened.alive))

    def test_it_is_decoded_at_its_turn_shown_upright_and_let_go(self):
        self.assertEqual(self.e.images([("input[0]", (b"640x480 none", None)), ("input[1]", (b"640x480 6", 6))]), [[0.5], [0.5]])
        first, second = Opened.alive
        self.assertEqual(self.fitted, [first, (second, "rotate_270")])
        self.assertTrue(first.closed and second.closed)
        with self.assertRaises(S.Bad) as e:
            self.e.images([("input[0]", (b"64x48 6 cut", 6))])
        self.assertEqual(str(e.exception), "input[0] cannot be read whole: OSError")

    def test_a_vector_that_is_not_a_number_is_never_an_answer(self):
        self.e.model = types.SimpleNamespace(images=lambda ready: Vectors([[float("nan")]], whole=False))
        with self.assertRaises(ArithmeticError):
            self.e.images([("input[0]", (b"640x480 none", None))])

    def test_a_text_no_token_could_hold_is_refused_unread(self):
        e = Fake()
        e.tok = types.SimpleNamespace(encode=lambda x: self.fail("it was read"))
        with self.assertRaises(S.Bad) as bad:
            e.encode([("text", "x" * (S.MAX_TOKENS * e.longest + 1))])
        self.assertIn(f"over {S.MAX_TOKENS} tokens", str(bad.exception))


class Vectors:
    def __init__(self, rows, whole=True):
        self.rows, self.whole = rows, whole

    def tolist(self):
        return self.rows


class OverHttp(unittest.TestCase):
    def setUp(self):
        self.lines, self.was, S.log = [], S.log, lambda line: self.lines.append(line)
        self.addCleanup(setattr, S, "log", self.was)
        self.engine = Fake()
        self.state = {"engine": self.engine}
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(self.state))
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.conn = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=10)
        self.addCleanup(self.conn.close)

    def ask(self, body, path="/v1/embeddings", headers=None):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.conn.request("POST", path, raw, {"Content-Type": "application/json", **(headers or {})})
        r = self.conn.getresponse()
        return r.status, json.loads(r.read()), r

    def get(self, path):
        self.conn.request("GET", path)
        r = self.conn.getresponse()
        return r.status, json.loads(r.read())

    def test_the_answer_is_the_openai_shape(self):
        st, d, _ = self.ask({"model": "whatever", "input": ["one two", CHUNK]})
        self.assertEqual((st, d["object"], d["model"]), (200, "list", S.NAME))
        self.assertEqual([(x["object"], x["index"], len(x["embedding"])) for x in d["data"]],
                         [("embedding", 0, 1024), ("embedding", 1, 1024)])
        self.assertEqual(d["usage"], {"prompt_tokens": 4 + 6, "total_tokens": 10})
        st, b, _ = self.ask({"input": ["one two", CHUNK], "encoding_format": "base64"})
        for x, y in zip(d["data"], b["data"]):
            self.assertEqual(list(struct.unpack("<1024f", base64.b64decode(y["embedding"]))), x["embedding"])

    def test_a_refusal_is_a_400_and_the_connection_goes_on(self):
        for body, words in (({"input": []}, "not empty"), (b"[1]", "a JSON object"), (b"{", "a JSON object"),
                            (b"[" * 100_000, "a JSON object"), ({"input": "a", "dimensions": 8}, "1024 dimensions"),
                            ({"input": "word " * S.MAX_TOKENS}, f"over {S.MAX_TOKENS}")):
            with self.subTest(words):
                st, d, _ = self.ask(body)
                self.assertEqual((st, d["error"]["type"]), (400, "invalid_request_error"))
                self.assertIn(words, d["error"]["message"])
        self.assertEqual(self.ask({"input": "still here"})[0], 200)

    def test_a_body_with_no_length_or_too_long_is_refused_unread(self):
        for headers in ({"Content-Length": str(S.MAX_BODY + 1)}, {"Content-Length": "-1"}, {"Content-Length": "x"}):
            with self.subTest(headers):
                c = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=10)
                c.putrequest("POST", "/v1/embeddings")
                for k, v in headers.items():
                    c.putheader(k, v)
                c.endheaders()
                r = c.getresponse()
                self.assertEqual((r.status, r.getheader("Connection")), (413, "close"))
                self.assertIn("64 MiB", json.loads(r.read())["error"]["message"])
                c.close()
        st, d, _ = self.ask(b"", headers={"Transfer-Encoding": "chunked"})
        self.assertEqual(st, 413)

    def test_while_the_model_loads(self):
        self.state.clear()
        self.assertEqual(self.get("/health"), (503, {"status": "loading"}))
        st, d, r = self.ask({"input": "a"})
        self.assertEqual((st, d["error"]["type"], r.getheader("Retry-After")), (503, "engine_unavailable", "5"))
        self.state["engine"] = self.engine
        self.assertEqual(self.get("/health"), (200, {"status": "ok"}))
        self.assertEqual(self.ask({"input": "a"})[0], 200)

    def test_its_other_routes(self):
        st, d = self.get("/v1/models")
        self.assertEqual((st, [m["id"] for m in d["data"]]), (200, [S.NAME]))
        self.assertEqual(self.get("/nothing")[0], 404)
        self.assertEqual(self.ask({"input": "a"}, "/v1/chat/completions")[0], 404)

    def test_what_the_model_could_not_compute_is_said_in_a_line(self):
        self.engine.texts = lambda ids: (_ for _ in ()).throw(RuntimeError("no memory"))
        st, d, _ = self.ask({"input": "a"})
        self.assertEqual((st, d["error"]["type"], d["error"]["message"]),
                         (500, "server_error", "the model did not compute it: RuntimeError: no memory"))
        del self.engine.texts
        self.assertEqual(self.ask({"input": "a"})[0], 200, "the turn was given back")

    def test_a_client_that_leaves_stops_its_job(self):
        started, go = threading.Event(), threading.Event()
        real = Fake.images

        def slow(some):
            started.set()
            go.wait(5)
            return real(self.engine, some)
        self.engine.images = slow
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=10)
        c.request("POST", "/v1/embeddings", json.dumps({"input": [CHUNK] * (3 * S.BATCH_IMAGES)}).encode())
        self.assertTrue(started.wait(5))
        c.sock.close()
        c.close()
        go.set()
        end = time.monotonic() + 5
        while not any("gone" in x for x in self.lines) and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual(len(self.engine.calls), 1, "it was computed for nobody")
        self.assertTrue(any("gone" in x for x in self.lines), self.lines)


if __name__ == "__main__":
    unittest.main(verbosity=2)
