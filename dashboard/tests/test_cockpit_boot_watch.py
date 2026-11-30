#!/usr/bin/env python3
"""A start the cockpit follows: the stage it keeps, how far it is, when it barely moves, and what it leaves behind.

On 2026-11-29 the Inkling 2 Mini lane, under NVIDIA driver 615.71.09, sat in its weights for 7 min 33 s, then for
6 min 41 s: no log line, 3 MiB/s of memory, the GPU at rest, and the page said "starting, about 0 s left". The
collector is run here with every read a table's (cockpit.run), its files in a directory of this test's own (cgroup,
meminfo, the driver's version), and the box's clock a test's.
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
DASH = HERE.parents[1]
REPO = HERE.parents[2]
FIX = HERE.parent / "fixtures"
CLOSED = "http://127.0.0.1:1"
ENV_BEFORE = {}


def setUpModule():
    ENV_BEFORE.update(os.environ)


def tearDownModule():
    for name in set(os.environ) - set(ENV_BEFORE):
        del os.environ[name]
    os.environ.update(ENV_BEFORE)


def fixture(name: str) -> list[str]:
    return (FIX / name).read_text().splitlines()


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Path(tempfile.mkdtemp(prefix="cockpit-boot-"))
        os.environ.update(COCKPIT_DRY_RUN="1", COCKPIT_CONFIG_DIR=str(cls.box), COCKPIT_REPO_DIR=str(REPO),
                          COCKPIT_PORT="0", COCKPIT_AGENT_PORT="0", COCKPIT_AUTOHEAL="0", HOME=str(cls.box),
                          COCKPIT_SYSTEMD_DIR=str(cls.box / "units"), COCKPIT_ENGINE=CLOSED, COCKPIT_PROXY=CLOSED,
                          COCKPIT_IMAGE=CLOSED, COCKPIT_IMAGE_H3=CLOSED, COCKPIT_TRANSCRIBE=CLOSED, COCKPIT_VIDEO=CLOSED)
        (cls.box / "units").mkdir()
        (cls.box / "api-key").write_text("test-key-of-no-box\n")
        sys.path.insert(0, str(DASH))
        spec = importlib.util.spec_from_file_location("cockpit_boot_watch_under_test", DASH / "cockpit.py")
        cls.ck = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ck)
        cls.real_run = staticmethod(cls.ck.run)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.box, ignore_errors=True)

    def setUp(self):
        self.ck.run = type(self).real_run


class TheStageIsKeptOnEveryLane(Base):
    """Within one activation a boot does not go back to "starting". The SGLang text lanes and the video lane kept the
    last stage their log proved; the others read the last 300 lines alone, and 13 of the Bolt lane's boots went from
    "allocating the KV pool" back to "starting" under its compile (the reference box's timeline, 2026-10-15 to
    2026-11-23), as the image lane's went back twice under the cockpit's own /health lines (2026-09-22)."""
    FLOOD = ["(EngineCore pid=170) INFO 11-23 14:54:00 [plugin.py:1] a line that names no stage"] * 300

    def lanes(self):
        ck = self.ck
        vllm = lambda u: (lambda lines, key: self.state(ck.nemotron_engine_state, u, key, "_nemotron_log", lines))
        return {
            "kolibri": (lambda lines, key: self.state(ck.kolibri_engine_state, ck.KOLIBRI_UNIT, key, "_kolibri_log", lines),
                        fixture("kolibri-boot.log"), "Loading weights took", "allocating-kv"),
            "nemotron": (vllm(ck.NEMOTRON_UNIT), fixture("nemotron-boot.log"), "Model loading took", "allocating-kv"),
            "nemotron-super": (vllm(ck.NEMOTRON_SUPER_UNIT), fixture("nemotron-super-boot.log"), "Model loading took",
                               "allocating-kv"),
            "flash-local": (vllm(ck.FLASH_LOCAL_UNIT), fixture("flash-local-boot.log"), "Model loading took", "allocating-kv"),
            "ornith": (vllm(ck.ORNITH_UNIT), fixture("ornith-boot.log"), "Model loading took", "allocating-kv"),
            "flash-unsloth": (lambda lines, key: self.state(ck.llamacpp_engine_state, ck.FLASH_UNSLOTH_UNIT, key,
                                                            "_llamacpp_log", lines),
                              fixture("flash-unsloth-boot.log"), "loading draft model", "loading-draft"),
            "transcribe": (lambda lines, key: self.state(ck.transcribe_engine_state, ck.TRANSCRIBE_UNIT, key,
                                                         "_llamacpp_log", lines),
                           fixture("flash-unsloth-boot.log"), "load_model: loading model", "loading-weights"),
            "image": (lambda lines, key: self.state(ck.image_engine_state, ck.IMAGE_UNIT, key, "_image_journal", lines),
                      fixture("image-boot.log"), "Starting FastAPI server", "warming-up"),
            "image-h3": (lambda lines, key: self.state(ck.image_engine_state, ck.IMAGE_H3_UNIT, key, "_image_journal", lines),
                         fixture("image-h3-boot.log"), "Starting FastAPI server", "warming-up"),
        }

    def state(self, read, unit, key, log, lines):
        ck = self.ck
        ck.run = lambda argv, **kw: "abc\n" if argv[:2] == ["docker", "ps"] else ""
        ck.kolibri_healthy = ck.transcribe_healthy = lambda: False
        ck.image_healthy = lambda unit=None: False
        setattr(ck, log, lambda *a: list(lines))
        st, _, _ = read(unit, active="active", sub="running", prev_state="starting", enter_key=key)
        return st["state"]

    def test_a_flood_inside_one_boot_keeps_the_stage_it_had_reached(self):
        for lane, (read, lines, needle, stage) in self.lanes().items():
            upto = next(i for i, ln in enumerate(lines) if needle in ln) + 1
            with self.subTest(lane=lane):
                self.assertEqual(read(lines[:upto], "7000"), stage)
                self.assertEqual(read(self.FLOOD, "7000"), stage, "back to starting under a log that names no stage")
                self.assertEqual(read(self.FLOOD, "7000"), stage)

    def test_a_new_activation_starts_from_what_its_own_log_says(self):
        for lane, (read, lines, needle, stage) in self.lanes().items():
            upto = next(i for i, ln in enumerate(lines) if needle in ln) + 1
            with self.subTest(lane=lane):
                self.assertEqual(read(lines[:upto], "8000"), stage)
                self.assertEqual(read(self.FLOOD, "9000"), "starting")

    def test_evidence_always_wins_over_what_was_seen(self):
        for lane, (read, lines, needle, stage) in self.lanes().items():
            upto = next(i for i, ln in enumerate(lines) if needle in ln) + 1
            with self.subTest(lane=lane):
                self.assertEqual(read(lines[:upto], "10000"), stage)
                self.assertEqual(read(lines, "10000"), "warming-up")

    def test_an_activation_systemd_does_not_date_keeps_nothing(self):
        # a unit that is not active yet reads 0: what one start said is not another's
        read, lines, needle, stage = self.lanes()["kolibri"]
        upto = next(i for i, ln in enumerate(lines) if needle in ln) + 1
        self.assertEqual(read(lines[:upto], "0"), stage)
        self.assertEqual(read(self.FLOOD, "0"), "starting")


if __name__ == "__main__":
    unittest.main()
