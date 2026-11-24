#!/usr/bin/env python3
"""The cockpit follows the embeddings lane on its own facts (v1.60).

Perplexity's pplx-embed-v1-0.6b in an F16 GGUF served by llama.cpp's server on the GPU, on a port of its own (30028 by
default, its unit's --port) and on 127.0.0.1 alone, with no key: a lane beside every lane, like the speech lane, that
takes no turn on the GPU and stops nothing. Its card appears once its unit is installed, ready when it runs (its engine
answers /health itself: no boot to parse, no belt to feed), its Load prepares it (llama.cpp's image, the GGUF) then
enables and starts it without
touching the lane that serves, and the page's Load journey says exactly that. The module is imported with its
environment pointed at a throwaway box; the unit is the one its installer renders (--stage, no sudo).
"""
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
DASH = HERE.parents[1]
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import pagejs  # noqa: E402

U = "qwen38-embed.service"
INSTALLER = (REPO / "install-embeddings.sh").read_text()
IMAGE = re.search(r'^EMBED_IMAGE="([^"]+)"', INSTALLER, re.M).group(1)
MODEL = re.search(r'^EMBED_MODEL="([^"]+)"', INSTALLER, re.M).group(1)
REV = re.search(r'^EMBED_REV="([0-9a-f]{40})"', INSTALLER, re.M).group(1)
GGUF, SHA = re.search(r'^EMBED_FILE="([^"=]+)=([0-9a-f]{64}):\d+"', INSTALLER, re.M).groups()
SUDOERS = (DASH / "sudoers-cockpit.template").read_text()
ENV_BEFORE = {}


def setUpModule():
    ENV_BEFORE.update(os.environ)


def tearDownModule():
    for name in set(os.environ) - set(ENV_BEFORE):
        del os.environ[name]
    os.environ.update(ENV_BEFORE)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Path(tempfile.mkdtemp(prefix="cockpit-embed-"))
        cls.systemd = cls.box / "systemd"
        cls.systemd.mkdir()
        cls.hf = cls.box / "hf"
        os.environ.update(COCKPIT_DRY_RUN="1", COCKPIT_SYSTEMD_DIR=str(cls.systemd), COCKPIT_CONFIG_DIR=str(cls.box),
                          COCKPIT_REPO_DIR=str(REPO), COCKPIT_PORT="0", COCKPIT_AGENT_PORT="0", COCKPIT_AUTOHEAL="0",
                          COCKPIT_ENGINE="http://127.0.0.1:1", COCKPIT_PROXY="http://127.0.0.1:1")
        (cls.box / "api-key").write_text("test-key\n")
        sys.path.insert(0, str(DASH))
        spec = importlib.util.spec_from_file_location("cockpit_embed_under_test", DASH / "cockpit.py")
        cls.ck = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ck)
        # its unit as its installer renders it for this box (--stage: no sudo, no download)
        cls.unit = cls.systemd / U
        staged = cls.box / "staged-unit"
        subprocess.run(["bash", str(REPO / "install-embeddings.sh"), "--stage", str(staged)],
                      check=True, capture_output=True, text=True,
                      env=dict(os.environ, HF_CACHE=str(cls.hf), HOME=os.environ["HOME"]))
        cls.unit_text = staged.read_text()
        cls.real_run = cls.ck.run

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.box, ignore_errors=True)

    def setUp(self):
        self.ck.run = self.real_run
        self.ck.UNIT_TARGET_CACHE.clear()

    def install_unit(self):
        self.unit.write_text(self.unit_text)

    def whole_model(self):
        """The model whole in the cache its unit mounts: the GGUF its engine reads, a link of the snapshot
        to its blob, as gguf-fetch.py lays it out."""
        repo = self.hf / "hub" / f"models--{MODEL.replace('/', '--')}"
        snap, blobs = repo / "snapshots" / REV, repo / "blobs"
        snap.mkdir(parents=True, exist_ok=True)
        blobs.mkdir(parents=True, exist_ok=True)
        (blobs / SHA).write_bytes(b"weights")
        link = snap / GGUF
        if not link.is_symlink():
            link.symlink_to(f"../../blobs/{SHA}")

    def show(self, active):
        """run() as collect_lifecycle sees it: systemd's answer for the embed unit alone."""
        return lambda argv, **kw: (f"ActiveState={active}\nSubState=running\n"
                                  if argv[:3] == ["systemctl", "show", U] else "")


class ItsUnit(Base):
    def test_the_unit_its_installer_renders_holds_the_lane_s_promise(self):
        t = self.unit_text
        self.assertIn("--host 127.0.0.1", t)
        self.assertNotIn("api-key", t)                      # no key: loopback alone, the proxy is the door
        self.assertNotIn("\nConflicts=", t)              # beside every lane, like the speech lane
        self.assertIn("--memory 7680m --memory-swap 7680m", t)  # the cgroup cap, equal swap: no spill to the box
        self.assertIn("--cpuset-cpus 0-4,10-14", t)         # the A725 cores, never the X925
        self.assertIn("--gpus all", t)
        self.assertIn("--override-kv qwen3.attention.causal=bool:false", t)   # without it, wrong vectors
        self.assertIn("--alias pplx-embed-v1-0.6b", t)
        self.assertIn(f"-v {self.hf}:/root/.cache/huggingface:ro", t)
        self.assertIn(f"-m /root/.cache/huggingface/hub/models--{MODEL.replace('/', '--')}/snapshots/{REV}/{GGUF}", t)
        self.assertIn(f"{IMAGE}", t)

    def test_its_card_names_the_repository_its_unit_serves(self):
        self.install_unit()
        self.addCleanup(self.unit.unlink)
        self.assertEqual(self.ck.unit_target(U), {"model": MODEL, "target": "embeddings"})

    def test_it_is_a_prepare_target_a_unit_the_page_may_drive_and_a_container_it_lists(self):
        ck = self.ck
        self.assertEqual(ck.target_lane("embeddings"), "embeddings")
        self.assertIn("embeddings", ck.ACTIONS["prepare"]["params"]["target"])
        self.assertNotIn("embeddings", ck.ACTIONS["switch"]["params"]["target"], "no switch ever drives it")
        self.assertEqual(ck.ACTIONS["prepare"]["argv"]({"target": "embeddings"})[-1], "embeddings")
        self.assertIn(U, ck.SERVING_UNITS)
        self.assertIn(U, ck.JOURNAL_UNITS)
        self.assertIn("qwen38-embed", ck.CONTAINERS)
        self.assertEqual(ck.UNIT2CONT[U], "qwen38-embed")
        self.assertIn("journal-embed.txt", (DASH / "cockpit.py").read_text(), "its journal is in the bundle")
        for verb in ("start", "stop", "restart", "enable", "disable"):
            self.assertIn(f"/usr/bin/systemctl {verb} {U}", SUDOERS, verb)

    def test_the_unit_s_path_is_the_one_the_cockpit_reads(self):
        self.assertEqual(self.ck.EMBED_UNIT_PATH, self.unit)


class ItsState(Base):
    def test_no_unit_no_card(self):
        self.ck.run = self.show("active")
        d = self.ck.collect_lifecycle()
        d = d.get("data", d)
        self.assertNotIn(U, d["engines"], "a lane not installed wears no card")

    def test_running_it_is_ready_and_stopped_it_is_stopped(self):
        self.install_unit()
        for active, state in (("active", "ready"), ("inactive", "stopped"), ("failed", "stopped")):
            with self.subTest(active):
                self.ck.run = self.show(active)
                d = self.ck.collect_lifecycle()
                d = d.get("data", d)
                self.assertEqual(d["engines"][U]["state"], state)

    def test_it_wears_none_of_the_text_belts_and_blocks_no_lane(self):
        ck = self.ck
        self.assertNotIn(U, ck.lc.ENGINE_UNITS, "no SGLang belt: llama-server answers /health itself")
        self.assertNotIn(U, ck.lc.TEXT_UNITS)
        # beside every lane: its start is not held by a lane that serves, and it holds no start back
        self.assertFalse(ck.lc.blocked_reasons("unit", {"unit": U, "verb": "start"}, {"qwen38-sglang.service": "ready"}))
        self.assertFalse(ck.lc.blocked_reasons("unit", {"unit": "qwen38-sglang.service", "verb": "start"}, {U: "ready"}))


class ItsPreparation(Base):
    def setUp(self):
        super().setUp()
        self.install_unit()
        shutil.rmtree(self.hf, ignore_errors=True)   # the box starts with no model, whatever an earlier test fetched
        self.image_here = lambda argv, **kw: (
            "sha256:abc\n" if argv[:3] == ["docker", "image", "inspect"] and argv[-1] == IMAGE else "")

    def test_prepared_once_the_image_is_here_and_the_model_whole(self):
        self.whole_model()
        self.ck.run = self.image_here
        self.assertTrue(self.ck.lane_prepared("embeddings"))
        self.assertIn("embeddings", self.ck.collect_lanes_ready())

    def test_the_image_gone_or_the_model_gone_holds_it_back(self):
        self.ck.run = self.image_here
        self.assertFalse(self.ck.lane_prepared("embeddings"), "the model is not in the cache yet")
        self.whole_model()
        self.ck.run = lambda argv, **kw: ""
        self.assertFalse(self.ck.lane_prepared("embeddings"), "llama.cpp's image is not pulled yet")


HELPERS = r"""
const wrap = o => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, {data: v, ts: Date.now() / 1000}]));
const feed = o => apply(wrap(o));
const txt = id => ($(id) ? $(id).textContent : null);
const CONFIG = {version: '1.1.2', dry_run: false, usable_frac: 0.92, periods: {}};
const UNITS = {units: {'qwen38-sglang.service': {active: 'active', enabled: 'enabled'},
                       'qwen38-embed.service': {active: 'inactive', enabled: 'disabled'},
                       'qwen38-keepalive.service': {active: 'active', enabled: 'enabled'}}};
const life = (engines, extra) => Object.assign({engines, events: [], blocked: {}}, extra || {});
const eng = (state, extra) => Object.assign({state, target: 'stock', elapsed: 600}, extra || {});
"""


class ItsLoadStopsNothing(unittest.TestCase):
    """The lane's Load (its card's Load, the page's journey): prepare what it lacks, enable it at
    boot, start it. No switch drives it and no unit stops: the lane that serves serves throughout,
    which is the point of a lane on the CPU beside every lane (decisions 1323 and 1494)."""

    def journey(self, ready, pending=None):
        return pagejs.run(self, HELPERS + r"""
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-sglang.service': eng('ready')}),
              lanes_ready: {embeddings: %s}%s});
        askJourney('embeddings');
        const steps = [...$('sh-journey').children].map(li => li.textContent);
        report({steps, open: !$('scrim').hidden, serving: txt('serving-sub')});
        """ % ("true" if ready else "false",
               ", pending: {'qwen38-embed.service': %s}" % (pending and repr(pending) or "undefined")))

    def test_its_first_load_downloads_enables_and_starts_and_stops_nothing(self):
        r = self.journey(False)
        self.assertTrue(r["open"], r)
        self.assertEqual(len(r["steps"]), 3, r["steps"])
        self.assertIn("Download", r["steps"][0])
        self.assertIn("Enable", r["steps"][1])
        self.assertIn("Start", r["steps"][2])
        for step in r["steps"]:
            self.assertNotIn("Stop", step, step)
            self.assertNotIn("switch-model", step, step)
            self.assertNotIn("27B", step, step)

    def test_prepared_its_load_enables_and_starts_only(self):
        r = self.journey(True)
        self.assertEqual(len(r["steps"]), 2, r["steps"])
        self.assertIn("Enable", r["steps"][0])
        self.assertIn("Start", r["steps"][1])

    def test_an_update_that_waited_goes_in_place_before_it_starts(self):
        r = self.journey(True, pending=["its new image"])
        self.assertEqual(len(r["steps"]), 4, r["steps"])
        self.assertIn("Download", r["steps"][0])
        self.assertIn("Put in place", r["steps"][1])
        self.assertIn("Enable", r["steps"][2])
        self.assertIn("Start", r["steps"][3])


if __name__ == "__main__":
    unittest.main()
