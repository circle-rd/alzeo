#!/usr/bin/env python3
"""The embeddings lane (install-embeddings.sh): the unit its --stage writes, its pins, and the
shape its engine runs in.

pplx-embed-v1-0.6b in bowang0911's F16 GGUF, served by llama.cpp's own server on the GPU with
x42en's recipe (discussion #69), beside every lane: no Conflicts=, no key, 127.0.0.1 alone, the
override that makes its attention bidirectional, its container capped by its cgroup and its
threads on the A725 cores, the Hugging Face cache mounted read-only. --stage runs the installer
as written, in a throwaway home, with no sudo and no docker.
"""
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
INSTALLER = REPO / "install-embeddings.sh"
TEXT = INSTALLER.read_text()
UNIT = "qwen38-embed.service"
TEMPLATE = (REPO / "qwen38-embed.service.template").read_text()
PINS = {k: v.strip('"') for k, v in (ln.split("=", 1) for ln in TEXT.splitlines()
                                     if re.match(r"^EMBED_[A-Z_]+=", ln))}
MODEL = PINS["EMBED_MODEL"]
REV = PINS["EMBED_REV"]
IMAGE = PINS["EMBED_IMAGE"]
GGUF = PINS["EMBED_FILE"].split("=", 1)[0]
DOC = (REPO / "docs" / "embed-lane.md").read_text()
MODEL_PAGE = (REPO / "docs" / "models" / "pplx-embed-v1-0.6b.md").read_text()


def exec_command(unit: str) -> str:
    """The ExecStart command as systemd runs it: the lines a backslash ends joined."""
    i = unit.index("ExecStart=/bin/bash -c")
    return unit[i:unit.index("\n", unit.index("--port", i))].replace("\\\n", " ")


def flat(text: str) -> str:
    return " ".join(text.split())


class TheStagedUnit(unittest.TestCase):
    def setUp(self):
        self.t = pathlib.Path(tempfile.mkdtemp(prefix="embed-stage-"))
        self.addCleanup(shutil.rmtree, self.t, True)
        self.home = self.t / "home"
        self.cfg = self.home / ".config" / "qwen38"
        self.cfg.mkdir(parents=True)
        (self.cfg / "api-key").write_text("test-key\n")
        self.units = self.t / "units"
        self.units.mkdir()
        self.hf = self.t / "hf"
        self.out = self.t / "stage.service"

    def stage(self, env=None):
        e = {"PATH": "/usr/bin:/bin", "HOME": str(self.home), "LANES_UNIT_DIR": str(self.units), **(env or {})}
        r = subprocess.run(["bash", str(INSTALLER), "--stage", str(self.out)],
                           capture_output=True, text=True, env=e, timeout=120)
        return r.returncode, r.stdout + r.stderr

    def a_unit_mounting(self, unit, cache):
        (self.units / unit).write_text(
            f"ExecStart=/bin/bash -c 'exec /usr/bin/docker run --rm --name {unit[:-len('.service')]} "
            f"-v {cache}:/root/.cache/huggingface:ro x'\n")

    def staged(self, env=None):
        rc, out = self.stage(env)
        self.assertEqual(rc, 0, out)
        return self.out.read_text()

    def test_it_serves_the_pinned_gguf_on_the_gpu_with_llama_server(self):
        cmd = exec_command(self.staged())
        self.assertIn(IMAGE, cmd)
        self.assertIn("--gpus all", cmd)
        self.assertIn(f"-m /root/.cache/huggingface/hub/models--{MODEL.replace('/', '--')}/snapshots/{REV}/{GGUF}", cmd)
        self.assertIn("--alias pplx-embed-v1-0.6b", cmd)

    def test_x42ens_recipe_and_its_override_whose_absence_embeds_wrong_vectors(self):
        """The GGUF records causal attention, and the model is bidirectional: without the override the
        vectors are wrong (x42en, discussion #69: cosine 0.58 against TEI, 0.9994 with it). Every flag of
        his measured command line is in the unit, the override first among them."""
        cmd = exec_command(self.staged())
        self.assertIn("--override-kv qwen3.attention.causal=bool:false", cmd)
        for flags in ("--embedding", "--pooling mean", "-c 8192", "-b 8192", "-ub 8192", "-ngl 999", "-fa on",
                      "-t 4", "--embd-normalize 2", "--metrics", "--no-ui"):
            self.assertRegex(cmd, rf"(?<!\S){re.escape(flags)}(?!\S)", flags)

    def test_no_key_and_loopback_only(self):
        """No key is asked of a request, so the engine never listens beyond this box: the proxy is the
        only door to it from the network, with the box's key."""
        unit = self.staged()
        self.assertNotIn("api-key", unit)
        self.assertNotIn("API_KEY", unit)
        cmd = exec_command(unit)
        self.assertIn("--host 127.0.0.1", cmd)
        self.assertIn("-e LLAMA_ARG_HOST=127.0.0.1", cmd)
        for bind in re.findall(r"(?:--host(?:name)?\s+|Host=|LLAMA_ARG_HOST=)(?!127\.0\.0\.1)\S+", unit):
            self.fail(f"the lane listens beyond loopback: {bind}")

    def test_its_container_is_capped_by_its_cgroup_and_its_threads_on_the_small_cores(self):
        cmd = exec_command(self.staged())
        mem = re.search(r"--memory (\S+) --memory-swap (\S+)", cmd)
        self.assertIsNotNone(mem, "the container has no cgroup memory cap")
        self.assertEqual(mem.group(1), mem.group(2), "--memory and --memory-swap differ: the cap would swap, not kill")
        self.assertEqual(mem.group(1), PINS["EMBED_MEMORY"])
        self.assertIn(f"--cpuset-cpus {PINS['EMBED_CPUS']}", cmd)

    def test_the_cache_is_mounted_read_only(self):
        unit = self.staged()
        m = re.search(r"-v (\S+):/root/\.cache/huggingface:ro", unit)
        self.assertIsNotNone(m, "the Hugging Face cache is not mounted read-only")
        self.assertEqual(m.group(1), str(self.home / ".cache" / "huggingface"))

    def test_it_runs_beside_every_lane_and_holds_no_lanes_start_back(self):
        """No Conflicts=: nothing stops for it and it stops for nothing. And neither the memory guard of
        the engine lanes, which waits while another engine holds GPU memory (this lane's normal case),
        nor the check of their files, whose name makes the guard of the other lanes count this lane's
        GPU memory as what is left of an engine (tests/test_engine_preflight.py)."""
        unit = self.staged()
        self.assertNotIn("\nConflicts=", "\n" + unit)
        self.assertNotIn("engine-preflight.sh", unit)
        self.assertNotIn("llamacpp-files.sh", unit)

    def test_it_starts_after_the_network_and_docker_like_every_docker_unit(self):
        self.assertIn("After=network-online.target docker.service", self.staged())

    def test_the_port_and_its_override(self):
        self.assertIn("--port 30028", exec_command(self.staged()))
        self.assertIn("--port 30128", exec_command(self.staged(env={"EMBED_PORT": "30128"})))
        # the proxy follows a port taken here: it reads the --port of the installed unit, not a
        # port written in advance (the blind review of 2026-11-20), and the doc says so
        self.assertIn("The proxy reads the lane's port from its unit", flat(DOC))

    def test_its_main_process_checks_the_gguf_and_leaves_the_unit_failed_without_it(self):
        """A GGUF that is not there is a start with no reason to retry: the head of ExecStart, the unit's
        main process, the only one RestartPreventExitStatus holds for, exits 78 with the line that says
        what to do."""
        unit = self.staged()
        head = exec_command(unit).split("exec /usr/bin/docker run", 1)[0]
        self.assertIn(f'gguf="{self.home}/.cache/huggingface/hub/models--{MODEL.replace("/", "--")}/snapshots/{REV}/{GGUF}"',
                      head)
        self.assertIn('[ -s "$$gguf" ]', head)
        self.assertIn("exit 78", head)
        self.assertIn("RestartPreventExitStatus=78", unit)

    def test_the_cache_the_text_lanes_mount_is_the_one_it_fetches_into(self):
        """A box whose cache lives on another disk (docs/external-disk.md: HF_CACHE=/mnt/ssd/huggingface
        ./install.sh) keeps the GGUF there, read the way the lanes beside it read theirs."""
        self.a_unit_mounting("qwen38-sglang.service", "/mnt/ssd/huggingface")
        self.assertEqual(re.search(r"-v (\S+):/root/\.cache/huggingface:ro", self.staged()).group(1),
                         "/mnt/ssd/huggingface")

    def test_its_own_unit_keeps_priority_over_the_text_lanes(self):
        self.a_unit_mounting(UNIT, "/mnt/own/huggingface")
        self.a_unit_mounting("qwen38-sglang.service", "/mnt/ssd/huggingface")
        self.assertEqual(re.search(r"-v (\S+):/root/\.cache/huggingface:ro", self.staged()).group(1),
                         "/mnt/own/huggingface")

    def test_hf_cache_in_the_environment_wins_over_every_unit(self):
        self.a_unit_mounting("qwen38-sglang.service", "/mnt/ssd/huggingface")
        unit = self.staged(env={"HF_CACHE": "/mnt/asked/huggingface"})
        self.assertEqual(re.search(r"-v (\S+):/root/\.cache/huggingface:ro", unit).group(1), "/mnt/asked/huggingface")


class TheStaticChecks(unittest.TestCase):
    def test_the_installer_passes_shellcheck_as_the_ci_runs_it(self):
        """The CI checks every script together, which is what made lanes.sh's arrays leak into this
        installer's variables (the blind review of 2026-11-19): this pair reproduces it."""
        r = subprocess.run(["shellcheck", "-S", "warning", str(INSTALLER), str(REPO / "lanes.sh")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class ThePrepare(unittest.TestCase):
    """--prepare is what the cockpit's first Load runs (prepare-lane.sh embeddings runs it): it pulls the
    image, its room checked on Docker's disk before docker pull, then fetches the GGUF, its room checked
    on the cache's disk before its first byte (a Load that posed the image alone left the start to die at
    78, the blind review of 2026-11-20). gguf-fetch.py checks what the cache holds and fetches the rest."""

    def prepare(self, free_gib, image_here=False):
        d = pathlib.Path(tempfile.mkdtemp(prefix="embed-prepare-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "docker-root").mkdir()
        (d / "home").mkdir()
        bindir = d / "bin"
        bindir.mkdir()
        pull_log, fetch_log = d / "pull.log", d / "fetch.log"
        (bindir / "df").write_text(f"#!/bin/sh\necho Avail\necho {free_gib}G\n")
        (bindir / "getent").write_text("#!/bin/sh\nexit 2\n")
        (bindir / "id").write_text(
            "#!/bin/sh\ncase $1 in"
            " -u) echo 1000 ;; -G) echo 1000 ;; -un|-gn) echo user ;; -nG) echo user ;;"
            " *) exit 1 ;; esac\n")
        (bindir / "docker").write_text(
            "#!/bin/sh\n"
            '[ "$1" = info ] && { echo "' + str(d / "docker-root") + '"; exit 0; }\n'
            f'[ "$1 $2" = "image inspect" ] && exit {0 if image_here else 1}\n'
            f'[ "$1" = pull ] && {{ echo "pull $*" >> "{pull_log}"; exit 0; }}\n'
            "exit 0\n")
        # the fetch goes through python3 -I gguf-fetch.py: a stand-in records it and answers 0,
        # so no network is asked and the room checks are the ones under test
        (bindir / "python3").write_text(
            "#!/bin/sh\n"
            f'[ "$1" = -I ] && [ "$2" = "{REPO / "gguf-fetch.py"}" ] '
            f'&& {{ echo "fetch $*" >> "{fetch_log}"; exit 0; }}\n'
            'exec /usr/bin/python3 "$@"\n')
        for f in ("df", "getent", "id", "docker", "python3"):
            (bindir / f).chmod(0o755)
        r = subprocess.run(["bash", str(INSTALLER), "--prepare"], capture_output=True, text=True,
                           env={"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(d / "home"),
                                "LANES_UNIT_DIR": str(d / "units")},
                           timeout=60)
        return r.returncode, r.stdout + r.stderr, pull_log, fetch_log

    def test_a_disk_too_full_for_the_image_refuses_before_the_pull(self):
        rc, out, pull_log, _ = self.prepare(free_gib=0)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("nothing was pulled", out)
        self.assertFalse(pull_log.exists(), "docker pull ran although the disk was refused")

    def test_it_pulls_the_image_then_fetches_the_pinned_gguf(self):
        rc, out, pull_log, fetch_log = self.prepare(free_gib=8)
        self.assertEqual(rc, 0, out)
        self.assertIn(IMAGE, pull_log.read_text())
        asked = fetch_log.read_text()
        self.assertIn(f"{MODEL} {REV} {PINS['EMBED_FILE']}", asked)

    def test_an_image_already_here_needs_no_room_and_no_pull(self):
        rc, out, pull_log, fetch_log = self.prepare(free_gib=8, image_here=True)
        self.assertEqual(rc, 0, out)
        self.assertFalse(pull_log.exists(), out)
        self.assertTrue(fetch_log.exists(), out)

    def test_a_disk_too_full_for_the_gguf_refuses_before_the_fetch(self):
        rc, out, _, fetch_log = self.prepare(free_gib=0, image_here=True)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("nothing was downloaded", out)
        self.assertFalse(fetch_log.exists(), "gguf-fetch.py ran although the disk was refused")


class TheUpdateSeesALoadedLane(unittest.TestCase):
    """install.sh tells a lane a first Load began (its image here, its GGUF's folder in the cache its unit
    mounts) from one never loaded, by side_begun (side_gguf_begun for this lane): begun, a run updates it
    and its summary says it is up to date; not begun, its units only and "its first Load ... fetches its
    weights" (a TEI unit that named its snapshot as a folder read as never loaded, the review of v1.60.0)."""

    def begun(self, with_repo):
        t = pathlib.Path(tempfile.mkdtemp(prefix="embed-begun-"))
        self.addCleanup(shutil.rmtree, t, True)
        home, hf, bindir = t / "home", t / "hf", t / "bin"
        (home / ".config" / "qwen38").mkdir(parents=True)
        bindir.mkdir()
        (bindir / "docker").write_text("#!/bin/bash\nexit 0\n")       # the image is here
        (bindir / "docker").chmod(0o755)
        unit = t / UNIT
        r = subprocess.run(["bash", str(INSTALLER), "--stage", str(unit)], capture_output=True, text=True,
                           env={"PATH": "/usr/bin:/bin", "HOME": str(home), "HF_CACHE": str(hf),
                                "LANES_UNIT_DIR": str(t)}, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        if with_repo:
            (hf / "hub" / f"models--{MODEL.replace('/', '--')}" / "snapshots" / REV).mkdir(parents=True)
        sh = (REPO / "install.sh").read_text()
        start = sh.index("side_gguf_begun(){")
        fn = sh[start:sh.index("\n}\n", start) + 3]
        r = subprocess.run(["bash", "-c", f'. "{REPO}/lanes.sh"\n{fn}side_gguf_begun "{unit}"'],
                           capture_output=True, text=True, timeout=60,
                           env={"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(home)})
        return r.returncode

    def test_a_loaded_lane_is_begun_and_one_never_loaded_is_not(self):
        self.assertEqual(self.begun(with_repo=True), 0)
        self.assertNotEqual(self.begun(with_repo=False), 0)


class ThePages(unittest.TestCase):
    PLACES = {"install-embeddings.sh": TEXT, "qwen38-embed.service.template": TEMPLATE,
              "docs/embed-lane.md": DOC, "docs/models/pplx-embed-v1-0.6b.md": MODEL_PAGE}

    def test_x42en_is_credited_for_the_recipe_the_gguf_and_his_measures(self):
        """The lane runs x42en's published recipe (discussion #69, 2026-11-19): the lane's pages and the
        CHANGELOG name him, and his figures are said to be his, on his own GB10."""
        changelog = (REPO / "CHANGELOG.md").read_text().split("\n## v1.58.0", 1)[0]
        for name, text in {"install-embeddings.sh": TEXT, "docs/embed-lane.md": DOC,
                           "docs/models/pplx-embed-v1-0.6b.md": MODEL_PAGE, "CHANGELOG.md": changelog}.items():
            with self.subTest(name):
                f = flat(text.replace("#", " "))
                self.assertIn("x42en", f)
                self.assertIn("discussion 69", f)
                self.assertIn("qwen3.attention.causal=bool:false", f)
        for name, text in {"docs/embed-lane.md": DOC, "CHANGELOG.md": changelog}.items():
            with self.subTest(name):
                self.assertIn("his own GB10", flat(text))

    def test_one_engine_tei_is_gone_from_the_lane(self):
        """One engine: llama.cpp on the GPU. TEI is named only where the pages say why it is not the lane."""
        for name, text in {"install-embeddings.sh": TEXT, "qwen38-embed.service.template": TEMPLATE}.items():
            with self.subTest(name):
                self.assertNotIn("text-embeddings-inference", text)
                self.assertNotIn("--served-model-name", text)
                self.assertNotIn("--max-batch-tokens", text)
        self.assertIn("about 50 times slower", flat(DOC))

    def test_mib_and_cosine(self):
        """The lane's pages said "Mio" and "cosinus", French for MiB and cosine (the review of v1.60.0)."""
        places = dict(self.PLACES, **{"README.md": (REPO / "README.md").read_text(),
                                      "CHANGELOG.md": (REPO / "CHANGELOG.md").read_text().split("\n## v1.58.0", 1)[0]})
        for name, text in places.items():
            with self.subTest(name):
                self.assertIsNone(re.search(r"\bMio\b|\bcosinus\b", text))

    def test_a_stopped_lane_leaves_the_route_to_the_text_engine(self):
        """What the proxy answers on /v1/embeddings with the lane stopped is the text engine's own 400
        (the lane's proof of 2026-11-20, before the lane and after its stop: the same answer both times).
        The 503 engine_unavailable is the unit active with its engine not answering yet."""
        self.assertIn("a stopped lane leaves the route to the text engine, whose own answer is a 400", flat(DOC))
        self.assertNotIn("a stopped lane answers 503", flat(DOC))

    def test_the_licences_are_named(self):
        """The model's licence, MIT (its card), on the model's page and on the cockpit's card (decision
        1489); the GGUF's card says apache-2.0, said beside it."""
        self.assertIn("Its licence is MIT", MODEL_PAGE)
        self.assertIn("apache-2.0", MODEL_PAGE)
        base = (REPO / "dashboard" / "static" / "js" / "base.js").read_text()
        card = re.search(r"\[EMBED_UNIT\]: \{title: 'pplx-embed v1 0\.6B'.*?desc: '([^']+)'", base, re.S)
        self.assertIsNotNone(card, "the embeddings card has no description")
        self.assertIn("(MIT)", card.group(1))


class ThePins(unittest.TestCase):
    def test_the_pins_stand_at_column_0(self):
        for name in ("EMBED_MODEL", "EMBED_REV", "EMBED_IMAGE", "EMBED_FILE", "EMBED_MEMORY", "EMBED_CPUS"):
            self.assertIn(name, PINS, f"{name} is not pinned at column 0")

    def test_the_gguf_is_bowang0911s_f16_at_its_revision_by_its_sha256_and_size(self):
        """Read from the Hub's API at that revision (2026-11-24): pplx-embed-v1-0.6b-f16.gguf, 1,198,177,888
        bytes, the sha256 x42en gave in discussion #69."""
        self.assertEqual(MODEL, "bowang0911/pplx-embed-v1-0.6b-gguf")
        self.assertEqual(REV, "ab95a3d1159624bed3ff10ae4821ff2ae2ada2ce")
        self.assertEqual(PINS["EMBED_FILE"], "pplx-embed-v1-0.6b-f16.gguf="
                         "08ba3d20e89fe98cd8d129381424dfba1951d35de32a7ec7869fd77733c300eb:1198177888")

    def test_the_image_is_the_llama_cpp_lanes_one_pin(self):
        """b12316, the image x42en measured on: the Unsloth GGUF lane's pin, which check-pins.sh asks."""
        unsloth = re.search(r'^FLASH_UNSLOTH_IMAGE="([^"]+)"', (REPO / "install-flash-unsloth.sh").read_text(), re.M)
        self.assertEqual(IMAGE, unsloth.group(1))
        self.assertEqual(IMAGE, "ghcr.io/ggml-org/llama.cpp@sha256:"
                                "a5600a59c704208491adbb96505454a8d3d4cd3a9db48b03cf2760b660b7fd16")

    def test_the_cpus_are_the_a725_cores_lscpu_lists(self):
        """The A725 cores are 0-4 and 10-14 (lscpu on the box: the ten cores at 2.8 GHz, the X925 at
        3.9 GHz are 5-9 and 15-19), x42en's set too."""
        self.assertEqual(PINS["EMBED_CPUS"], "0-4,10-14")

    def test_the_uninstall_keeps_the_model_and_says_so(self):
        self.assertIn("the model is kept", TEXT)


if __name__ == "__main__":
    unittest.main()
