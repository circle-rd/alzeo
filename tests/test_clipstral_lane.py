#!/usr/bin/env python3
"""The Mistral Multimodal Embed 1B lane (install-clipstral.sh): the unit its --stage writes, its pins, the code its unit
runs, the room its first Load asks, and the check that proves its vectors (clipstral-check.py).

This repo's own server on the CPU, in the 27B lane's image, beside every lane: no Conflicts=, no key, 127.0.0.1 alone, no
GPU, a container that writes nothing and has no rights but to read, capped by its cgroup and pinned to the A725 cores.
--stage runs the installer as written, in a throwaway home, with no sudo and no docker."""
import base64
import hashlib
import http.server
import importlib.util
import json
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
import zlib

REPO = pathlib.Path(__file__).resolve().parents[1]
INSTALLER = REPO / "install-clipstral.sh"
TEXT = INSTALLER.read_text()
UNIT = "qwen38-clipstral.service"
TEMPLATE = (REPO / f"{UNIT}.template").read_text()
PINS = {k: v.strip('"') for k, v in (ln.split("=", 1) for ln in TEXT.splitlines() if re.match(r"^CLIPSTRAL_[A-Z_]+=", ln))}
MODEL, REV, IMAGE = PINS["CLIPSTRAL_MODEL"], PINS["CLIPSTRAL_REV"], PINS["CLIPSTRAL_IMAGE"]
CODE = ("clipstral-server.py", "clipstral_model.py")
CODE_ID = hashlib.sha256(b"".join((REPO / f).read_bytes() for f in CODE)).hexdigest()[:12]
REPO_DIR = "models--" + PINS["CLIPSTRAL_MODEL"].replace("/", "--")
PREFLIGHT = r'snap="([^"]+)"; for f in ([^;]+); do \[ -f "\$snap/\$f" \]'
_spec = importlib.util.spec_from_file_location("clipstral_check", REPO / "clipstral-check.py")
CHECK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CHECK)


def command(unit):
    """The ExecStart command as systemd runs it: the lines a backslash ends joined."""
    i = unit.index("exec /usr/bin/docker run")
    return unit[i:unit.index("'\n", unit.index("--port", i))].replace("\\\n", " ")


class Staged(unittest.TestCase):
    def setUp(self):
        self.t = pathlib.Path(tempfile.mkdtemp(prefix="clipstral-stage-"))
        self.addCleanup(shutil.rmtree, self.t, True)
        self.home, self.units, self.hf, self.out = self.t / "home", self.t / "units", self.t / "hf", self.t / "stage.service"
        self.cfg = self.home / ".config" / "qwen38"
        self.cfg.mkdir(parents=True)
        self.units.mkdir()

    def stage(self, **env):
        r = subprocess.run(["bash", str(INSTALLER), "--stage", str(self.out)], capture_output=True, text=True, timeout=120,
                           env={"PATH": "/usr/bin:/bin", "HOME": str(self.home), "LANES_UNIT_DIR": str(self.units),
                                "HF_CACHE": str(self.hf), **env})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return self.out.read_text()


class ItsUnit(Staged):
    def test_it_runs_this_repos_server_on_the_27b_lanes_image_and_the_pinned_model(self):
        unit = self.stage()
        cmd = command(unit)
        self.assertEqual(IMAGE, re.search(r'^IMAGE="\$\{IMAGE:-([^}]+)\}"', (REPO / "install.sh").read_text(), re.M).group(1),
                         "the 27B lane's image, by its digest")
        self.assertIn(f"--entrypoint python3 {IMAGE} ", re.sub(r"\s+", " ", cmd))
        self.assertIn("-I -B /clipstral/clipstral-server.py", cmd)
        self.assertIn(f"--model-id /root/.cache/huggingface/hub/models--{MODEL.replace('/', '--')}/snapshots/{REV} --revision {REV}", cmd)
        self.assertRegex(REV, r"^[0-9a-f]{40}$")
        self.assertIn(f"--threads {PINS['CLIPSTRAL_THREADS']} --products {PINS['CLIPSTRAL_PRODUCTS']}", cmd)
        self.assertNotIn("__", re.sub(r"__pycache__", "", unit))

    def test_the_code_it_runs_is_the_copy_named_by_its_content(self):
        self.assertIn(f"--mount type=bind,source={self.cfg}/clipstral/{CODE_ID},target=/clipstral,readonly", command(self.stage()))
        # a bind by --mount: a source that is not there fails the start, where -v makes a root-owned folder in its place
        self.assertNotIn(":/clipstral", TEMPLATE)

    def test_no_key_loopback_only_and_no_gpu(self):
        (self.cfg / "api-key").write_text("secret-of-the-box\n")
        unit = self.stage()
        cmd = command(unit)
        self.assertNotIn("secret-of-the-box", unit)
        self.assertNotIn("api-key", cmd)
        self.assertIn("--host 127.0.0.1 --port 30030", cmd)
        self.assertNotIn("--gpus", cmd)
        self.assertIn("-e CUDA_VISIBLE_DEVICES= ", cmd)
        self.assertNotIn("0.0.0.0", unit)

    def test_its_container_writes_nothing_and_reads_what_it_is_given(self):
        cmd = re.sub(r"\s+", " ", command(self.stage()))
        for flag in ("--rm", "--read-only", "--cap-drop ALL", "--cap-add DAC_OVERRIDE", "--security-opt no-new-privileges", "--no-healthcheck",
                     "--tmpfs /tmp:size=64m", "-e HF_HUB_OFFLINE=1",
                     f"--mount type=bind,source={self.hf}/hub/{REPO_DIR},target=/root/.cache/huggingface/hub/{REPO_DIR},readonly"):
            self.assertIn(flag, cmd, flag)
        self.assertEqual(re.findall(r"--cap-add (\S+)", cmd), ["DAC_OVERRIDE"], "one right given back")
        # the model's folder alone: the root of the cache holds the account's token (review of v1.60.0)
        self.assertEqual(re.findall(r"-v \S+", cmd), [])
        self.assertEqual(re.findall(r"source=([^,]+),", cmd), [f"{self.hf}/hub/{REPO_DIR}", f"{self.cfg}/clipstral/{CODE_ID}"])

    def test_capped_by_its_cgroup_and_pinned_to_the_small_cores(self):
        cmd = command(self.stage())
        self.assertIn(f"--memory {PINS['CLIPSTRAL_MEMORY']} --memory-swap {PINS['CLIPSTRAL_MEMORY']}", cmd)
        self.assertRegex(PINS["CLIPSTRAL_MEMORY"], r"^\d+m$")
        self.assertIn(f"--cpuset-cpus {PINS['CLIPSTRAL_CPUS']}", cmd)
        embed = re.search(r"^EMBED_CPUS=(\S+)$", (REPO / "install-embeddings.sh").read_text(), re.M).group(1)
        self.assertEqual(PINS["CLIPSTRAL_CPUS"], embed, "the embeddings lane's cores")
        cores = sum(int(b) - int(a) + 1 for a, b in re.findall(r"(\d+)-(\d+)", PINS["CLIPSTRAL_CPUS"]))
        self.assertEqual(PINS["CLIPSTRAL_THREADS"], str(cores), "a thread a core")

    def test_it_runs_beside_every_lane(self):
        unit = self.stage()
        self.assertNotIn("Conflicts=", "\n".join(ln for ln in unit.splitlines() if not ln.startswith("#")))
        self.assertIn("Requires=docker.service", unit)
        self.assertIn("After=network-online.target docker.service", unit)
        self.assertIn("Restart=on-failure", unit)
        self.assertIn("RestartPreventExitStatus=78", unit)

    def test_the_port_its_override_and_the_one_the_unit_in_place_says(self):
        self.assertIn("--port 30130", command(self.stage(CLIPSTRAL_PORT="30130")))
        (self.units / UNIT).write_text("ExecStart=/usr/bin/docker run x --host 127.0.0.1 --port 30131\n")
        self.assertIn("--port 30131", command(self.stage()))
        r = subprocess.run(["bash", str(INSTALLER), "--stage", str(self.out)], capture_output=True, text=True, timeout=60,
                           env={"PATH": "/usr/bin:/bin", "HOME": str(self.home), "LANES_UNIT_DIR": str(self.units), "CLIPSTRAL_PORT": "x"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("CLIPSTRAL_PORT takes a number", r.stdout + r.stderr)

    def test_its_preflight_checks_every_file_its_server_reads_and_leaves_it_failed(self):
        unit = self.stage()
        m = re.search(PREFLIGHT, unit)
        self.assertEqual(m.group(1), f"{self.hf}/hub/models--{MODEL.replace('/', '--')}/snapshots/{REV}")
        fetched = [PINS[k].split("=", 1)[0] for k in ("CLIPSTRAL_FILE", "CLIPSTRAL_TOKENIZER")]
        self.assertEqual(m.group(2).split(), fetched)
        server, model = (REPO / CODE[0]).read_text(), (REPO / CODE[1]).read_text()
        self.assertIn('"tokenizer.json"', server)
        self.assertIn('"model.safetensors"', model)
        head = re.search(r"ExecStart=/bin/bash -c '(.*?)exec /usr/bin/docker run ", unit, re.S).group(1).replace("\\\n", " ")
        self.assertEqual([ln for ln in unit.splitlines() if ln.startswith("ExecStartPre=") and "exit 78" in ln], [],
                         "the check is a start step, whose 78 systemd starts again every 10 s")
        # it waits 90 s for a disk mounted late, then a second for its word to reach the journal, then 78; with every file there the server
        # runs at once
        head = head.replace("/proc/meminfo", str(self.meminfo(64)))
        for have, rc, waits in (((), 78, 31), (fetched[:1], 78, 31), (fetched, 0, 0)):
            shutil.rmtree(self.hf, True)
            snap = pathlib.Path(m.group(1))
            snap.mkdir(parents=True)
            for f in have:
                (snap / f).write_text("x")
            r = subprocess.run(["bash", "-c", "sleep(){ echo waited; }; " + head + " exit 0"], capture_output=True, text=True)
            self.assertEqual((r.returncode, r.stdout.count("waited")), (rc, waits), (have, r.stderr))
            if rc:
                self.assertIn("preflight: qwen38-clipstral.service lacks its model: ", r.stderr)
                self.assertIn("./install-clipstral.sh --fetch", r.stderr)

    def meminfo(self, gib):
        f = self.t / "meminfo"
        f.write_text(f"MemTotal:       127535932 kB\nMemFree:         1048576 kB\nMemAvailable:   {int(gib * 1048576)} kB\n")
        return f

    def test_it_starts_with_the_memory_it_takes_or_says_so(self):
        """tests/test_embed_lane.py, whose words these are: its cap bounds its growth, not what its start takes."""
        unit, room = self.stage(), int(PINS["CLIPSTRAL_ROOM_GIB"])
        snap = pathlib.Path(re.search(PREFLIGHT, unit).group(1))
        snap.mkdir(parents=True)
        for f in re.search(PREFLIGHT, unit).group(2).split():
            (snap / f).write_text("x")
        head = re.search(r"ExecStart=/bin/bash -c '(.*?)exec /usr/bin/docker run ", unit, re.S).group(1).replace("\\\n", " ")
        self.assertNotIn("${", head, "systemd would read it as a variable of its own")
        self.assertNotIn("%", head, "systemd would read it as a specifier")
        head = head.replace("/proc/meminfo", str(self.t / "meminfo")).replace("/etc/systemd/system/qwen38-kolibri.service", str(self.t / "kolibri"))
        def fake(up=(), boot=(), n=0):
            return (f"systemctl(){{ case \"$*\" in \"show -p NRestarts --value {UNIT}\") echo {n} ;; "
                    + "".join(f"\"-q is-active {u}\") return 0 ;; " for u in up) + "".join(f"\"-q is-enabled {u}\") return 0 ;; " for u in boot)
                    + "*) return 3 ;; esac; }; sleep(){ echo waited; }; ")

        def starts(**kw):
            r = subprocess.run(["bash", "-c", fake(**kw) + head + " exit 0"], capture_output=True, text=True)
            return r.returncode, r.stdout.count("waited"), r.stderr
        for gib, rc in ((room + 0.1, 0), (room, 0), (room - 0.1, 78), (1, 78)):
            self.meminfo(gib)
            got, waited, said = starts()
            self.assertEqual((got, waited), (rc, 11 if rc else 0), (gib, said))
            if rc:
                self.assertIn(f"preflight: {UNIT} lacks room: the box had {int(gib)} GiB of memory available and this lane starts "
                              f"with {room} GiB at least", said)
        # systemd starts it again after a death with a smaller question: what the lane holds, and the 3 GiB, beside any lane
        again = int(PINS["CLIPSTRAL_AGAIN_GIB"])
        self.assertEqual(again, 5 + 3)
        for gib, rc in ((again, 0), (again - 0.1, 78)):
            self.meminfo(gib)
            self.assertEqual(starts(n=2, up=("qwen38-flash.service",))[0], rc, gib)
        # three lanes leave the box 6.9 to 10.9 GiB under their longest prompts and more at rest, which is what MemAvailable says:
        # beside the flash lane at rest (16.6 GiB) it started, and 1.9 were left under its prompts (review of v1.60.0)
        self.meminfo(40)
        flash, vl, kolibri, stock = ("qwen38-flash.service", "qwen38-nemotron-super.service", "qwen38-kolibri.service", "qwen38-sglang.service")
        (self.t / "kolibri").write_text("  --gpu-memory-utilization 0.80 --max-num-seqs 16 \\\n")
        for kw, unit in (({"up": (flash,)}, flash), ({"up": (vl,)}, vl), ({"up": (kolibri,)}, kolibri), ({"boot": (vl,)}, vl), ({"boot": (kolibri,)}, kolibri)):
            got, waited, said = starts(**kw)
            self.assertEqual((got, waited), (78, 1), kw)
            self.assertIn(f"preflight: {UNIT} lacks room: {unit} leaves the box 6.9 to 10.9 GiB at its lowest, and this lane holds 5: ", said)
        # beside any other lane, before the flash lane the box boots (it sizes itself by what is left), beside Kolibri-1 in NVFP4
        for kw in ({"up": (stock,)}, {"boot": (flash,)}, {"boot": (stock,)}):
            self.assertEqual(starts(**kw)[0], 0, kw)
        (self.t / "kolibri").write_text("  --gpu-memory-utilization 0.55 --max-num-seqs 16 \\\n")
        self.assertEqual(starts(up=(kolibri,), boot=(kolibri,))[0], 0)
        self.assertIn('KOLIBRI_FP8_GMU="0.80"', (REPO / "install-kolibri.sh").read_text())
        self.assertIn('KOLIBRI_NVFP4_GMU="0.55"', (REPO / "install-kolibri.sh").read_text())
        self.assertEqual(room, -(-int(PINS["CLIPSTRAL_MEMORY"].rstrip("m")) // 1024) + 3)
        self.assertIn(f"[CLIPSTRAL_UNIT]: {room}}}", (REPO / "dashboard/static/js/base.js").read_text().split("BESIDE_ROOM_GIB = ")[1][:60])
        self.assertIn("BESIDE_HOLDS_GIB = {[EMBED_UNIT]: 2.9, [CLIPSTRAL_UNIT]: 5}", (REPO / "dashboard/static/js/base.js").read_text())
        self.assertIn(f"{room} GiB of memory available", " ".join((REPO / "docs/clipstral-lane.md").read_text().split()))

    def test_what_it_lacks_is_named_to_an_update_and_to_the_cockpit(self):
        """lanes.sh's unit_needs: the image, the snapshot, each file its preflight checks, and the folder of its code."""
        bin_ = self.t / "bin"
        bin_.mkdir()
        (bin_ / "docker").write_text("#!/bin/sh\nexit 0\n")
        (bin_ / "docker").chmod(0o755)
        self.stage()

        def needs():
            r = subprocess.run(["bash", "-c", f'. "{REPO}/lanes.sh"; unit_needs "{self.out}"'], capture_output=True, text=True,
                               env={"PATH": f"{bin_}:/usr/bin:/bin", "HOME": str(self.home), "LANES_UNIT_DIR": str(self.units)})
            self.assertEqual(r.returncode, 0, r.stderr)
            return r.stdout.split("\n")[:-1]
        code = f"{self.cfg}/clipstral/{CODE_ID}"
        self.assertIn(f"path {code}", needs())
        self.assertTrue(any(MODEL.split("/")[1] in x for x in needs()), needs())
        snap = self.hf / "hub" / f"models--{MODEL.replace('/', '--')}" / "snapshots" / REV
        snap.mkdir(parents=True)
        (snap / "model.safetensors").write_text("x")
        os.makedirs(code)
        self.assertEqual(needs(), [f"path {snap}/tokenizer.json"])
        (snap / "tokenizer.json").write_text("x")
        self.assertEqual(needs(), [])

    def test_the_cache_it_fetches_into_is_the_one_the_text_lanes_mount(self):
        (self.units / "qwen38-sglang.service").write_text(
            "ExecStart=/bin/bash -c 'exec /usr/bin/docker run --rm --name qwen38-sglang -v /mnt/disk/hf:/root/.cache/huggingface:ro x'\n")
        r = subprocess.run(["bash", str(INSTALLER), "--stage", str(self.out)], capture_output=True, text=True, timeout=60,
                           env={"PATH": "/usr/bin:/bin", "HOME": str(self.home), "LANES_UNIT_DIR": str(self.units)})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"source=/mnt/disk/hf/hub/{REPO_DIR},", command(self.out.read_text()))
        # where its readers find the cache in it (its own unit first, at the next run)
        r = subprocess.run(["bash", "-c", f'. "{REPO}/lanes.sh"; unit_hf_cache "{self.out}"'], capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), "/mnt/disk/hf")


class ItsCode(unittest.TestCase):
    """Each release's code is a folder of its own, so that a unit waiting for its Load leaves the one in place whole."""

    def run_fn(self, cfg, installed):
        body = TEXT[TEXT.index("CODE_FILES=("):TEXT.index("missing_gb(){")]
        script = f'set -euo pipefail\nHERE="{REPO}"; CONFIG_DIR="{cfg}"; INSTALLED="{installed}"; UNIT={UNIT}\n{body}\nput_code; drop_old_code\n'
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_it_is_copied_and_only_what_no_unit_names_goes(self):
        t = pathlib.Path(tempfile.mkdtemp(prefix="clipstral-code-"))
        self.addCleanup(shutil.rmtree, t, True)
        cfg, installed = t / "cfg", t / UNIT
        for name in ("inplace00000", "waiting00000", "nobody000000"):
            (cfg / "clipstral" / name).mkdir(parents=True)
            (cfg / "clipstral" / name / "clipstral-server.py").write_text("x")
        (cfg / "pending").mkdir()
        installed.write_text(f"--mount type=bind,source={cfg}/clipstral/inplace00000,target=/clipstral,readonly\n")
        (cfg / "pending" / UNIT).write_text(f"--mount type=bind,source={cfg}/clipstral/waiting00000,target=/clipstral,readonly\n")
        self.run_fn(cfg, installed)
        self.assertEqual(sorted(p.name for p in (cfg / "clipstral").iterdir()), sorted([CODE_ID, "inplace00000", "waiting00000"]))
        for f in CODE:
            self.assertEqual((cfg / "clipstral" / CODE_ID / f).read_bytes(), (REPO / f).read_bytes())
            self.assertEqual((cfg / "clipstral" / CODE_ID / f).stat().st_mode & 0o777, 0o644)
        # a second run moves nothing
        was = (cfg / "clipstral" / CODE_ID / CODE[0]).stat().st_mtime_ns
        self.run_fn(cfg, installed)
        self.assertEqual((cfg / "clipstral" / CODE_ID / CODE[0]).stat().st_mtime_ns, was)

    def test_a_box_with_no_folder_yet(self):
        t = pathlib.Path(tempfile.mkdtemp(prefix="clipstral-code-"))
        self.addCleanup(shutil.rmtree, t, True)
        self.run_fn(t / "cfg", t / "absent")
        self.assertEqual([p.name for p in (t / "cfg/clipstral").iterdir()], [CODE_ID])

    def test_the_folder_its_code_names_itself_by_is_the_one_python_reads(self):
        server = (REPO / CODE[0]).read_text()
        self.assertIn("sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))", server)   # python -I leaves it out
        self.assertIn("import clipstral_model", server)

    def test_the_installers_and_the_scripts_hold_to_shellcheck(self):
        r = subprocess.run(["shellcheck", "-S", "warning", str(INSTALLER), str(REPO / "lanes.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class ItsFirstLoad(unittest.TestCase):
    """--prepare is what the cockpit's first Load runs: the image, then the model, the room of each checked before its
    first byte, and nothing of either asked when it is here."""

    def prepare(self, free_gib, image_here=False):
        d = pathlib.Path(tempfile.mkdtemp(prefix="clipstral-prepare-"))
        self.addCleanup(shutil.rmtree, d, True)
        for f in ("docker-root", "home", "bin"):
            (d / f).mkdir()
        b, log = d / "bin", d / "log"
        log.write_text("")
        (b / "df").write_text(f"#!/bin/sh\necho Avail\necho {free_gib}G\n")
        (b / "getent").write_text("#!/bin/sh\nexit 2\n")
        (b / "id").write_text("#!/bin/sh\ncase $1 in -u) echo 1000 ;; -G) echo 1000 ;; -un|-gn) echo user ;; -nG) echo user ;; *) exit 1 ;; esac\n")
        (b / "docker").write_text(f'#!/bin/sh\n[ "$1" = info ] && {{ echo "{d}/docker-root"; exit 0; }}\n'
                                  f'[ "$1 $2" = "image inspect" ] && exit {0 if image_here else 1}\n'
                                  f'[ "$1" = pull ] && {{ echo "pull $2" >> "{log}"; exit 0; }}\nexit 0\n')
        (b / "python3").write_text(f'#!/bin/sh\n[ "$1 $2" = "-I {REPO}/gguf-fetch.py" ] && {{ echo "fetch $*" >> "{log}"; exit 0; }}\n'
                                   'exec /usr/bin/python3 "$@"\n')
        for f in b.iterdir():
            f.chmod(0o755)
        r = subprocess.run(["bash", str(INSTALLER), "--prepare"], capture_output=True, text=True, timeout=60,
                           env={"PATH": f"{b}:/usr/bin:/bin", "HOME": str(d / "home"), "LANES_UNIT_DIR": str(d / "units")})
        return r.returncode, r.stdout + r.stderr, log.read_text().splitlines()

    def test_the_image_then_the_model_by_their_pins(self):
        rc, out, log = self.prepare(free_gib=100)
        self.assertEqual(rc, 0, out)
        self.assertEqual(log[0], f"pull {IMAGE}")
        self.assertTrue(log[1].startswith(f"fetch -I {REPO}/gguf-fetch.py "), log)
        for part in (MODEL, REV, PINS["CLIPSTRAL_FILE"], PINS["CLIPSTRAL_TOKENIZER"]):
            self.assertIn(f" {part}", log[1] + " ")
        self.assertEqual(len(log), 2)

    def test_the_image_already_here_is_not_pulled_nor_its_room_asked(self):
        rc, out, log = self.prepare(free_gib=8, image_here=True)
        self.assertEqual(rc, 0, out)
        self.assertEqual([x.split()[0] for x in log], ["fetch"])

    def test_a_disk_too_full_is_refused_before_the_first_byte(self):
        rc, out, log = self.prepare(free_gib=20)
        self.assertNotEqual(rc, 0)
        self.assertIn("nothing was pulled", out)
        rc, out, log2 = self.prepare(free_gib=1, image_here=True)
        self.assertNotEqual(rc, 0)
        self.assertIn("nothing was downloaded", out)
        self.assertEqual((log, log2), ([], []))

    def test_a_64_gb_box_refuses_it(self):
        self.assertIn('lane_fits clipstral || die "The Mistral Multimodal Embed 1B lane needs a 128 GB DGX Spark', TEXT)


def vec(*some):
    v = list(some) + [0.0] * (1024 - len(some))
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def b64(v):
    return base64.b64encode(struct.pack(f"<{len(v)}f", *v)).decode()


class ItsProof(unittest.TestCase):
    """clipstral-check.py: the vectors that come back are the published code's, or the install says it is not proved."""

    REF = {"model": "m", "least": {"texts": 0.999, "images": 0.99}, "texts": [{"text": "a", "vector": b64(vec(1, 2))}, {"text": "é", "vector": b64(vec(0, 1))}],
           "images": [{"name": "a disc", "png": base64.b64encode(b"png").decode(), "vector": b64(vec(3, 1, 4))}]}
    GOOD = [vec(1, 2), vec(0, 1), vec(3, 1, 4)]

    def ask(self, vectors, status=200, model="m", key=None, shuffle=False):
        seen = {}

        class Server(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                seen["auth"] = self.headers.get("Authorization")
                seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                data = [{"object": "embedding", "index": i, "embedding": b64(v) if isinstance(v, list) else v} for i, v in enumerate(vectors)]
                out = json.dumps({"model": model, "data": data[::-1] if shuffle else data}).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        lines = []
        os.environ.pop("CLIPSTRAL_KEY", None)
        if key:
            os.environ["CLIPSTRAL_KEY"] = key
            self.addCleanup(os.environ.pop, "CLIPSTRAL_KEY", None)
        return CHECK.check(f"http://127.0.0.1:{srv.server_port}/", self.REF, lines.append), lines, seen

    def test_the_same_vectors_are_proved_in_one_mixed_request(self):
        ok, lines, seen = self.ask(self.GOOD)
        self.assertTrue(ok, lines)
        self.assertEqual(seen["body"]["model"], "m")
        self.assertEqual(seen["body"]["input"][:2], ["a", "é"])
        self.assertEqual(seen["body"]["input"][2]["image_url"], "data:image/png;base64," + base64.b64encode(b"png").decode())
        self.assertIsNone(seen["auth"])
        self.assertTrue(self.ask(self.GOOD, shuffle=True)[0], "by their index, not by their place")

    def test_what_is_not_the_published_models_is_not(self):
        near = vec(1, 2.02)
        self.assertTrue(self.ask([near, *self.GOOD[1:]])[0], "within the cosine it asks")
        for bad in ([vec(2, 1), *self.GOOD[1:]], self.GOOD[:2], [*self.GOOD[:2], vec(1, 1, 1)], [[x * 2 for x in self.GOOD[0]], *self.GOOD[1:]],
                    [self.GOOD[0][:512], *self.GOOD[1:]], ["", *self.GOOD[1:]], [None, *self.GOOD[1:]], [[0.0] * 1024, *self.GOOD[1:]],
                    [[float("nan")] * 1024, *self.GOOD[1:]], [self.GOOD[1], self.GOOD[0], self.GOOD[2]]):
            ok, lines, _ = self.ask(bad)
            self.assertIs(ok, False, lines)
            self.assertTrue(lines)
        self.assertFalse(self.ask(self.GOOD, model="another")[0])
        ok, lines, _ = self.ask(self.GOOD, status=503)
        self.assertIs(ok, False)
        self.assertIn("HTTP 503", lines[0])

    def test_no_answer_is_said(self):
        lines = []
        self.assertFalse(CHECK.check("http://127.0.0.1:9", self.REF, lines.append))
        self.assertIn("no answer", lines[0])

    def test_a_key_is_read_from_the_environment_alone(self):
        _, _, seen = self.ask(self.GOOD, key="k1")
        self.assertEqual(seen["auth"], "Bearer k1")
        self.assertNotIn("argv[3]", (REPO / "clipstral-check.py").read_text())

    def test_a_text_and_an_image_have_their_own_floor(self):
        self.assertFalse(self.ask([vec(1, 2.4), *self.GOOD[1:]])[0], "0.999 is asked of a text here, and it is 0.998")
        self.assertTrue(self.ask([*self.GOOD[:2], vec(3, 1, 4.4)])[0], "an image of 0.999")

    def test_its_reference_is_the_pinned_models_and_whole(self):
        """What the published code gave, once: without the file every install of the lane ended "not proved" (review of v1.60.0)."""
        d = json.loads((REPO / "clipstral-reference.json").read_text(encoding="utf-8"))
        self.assertEqual((d["repository"], d["revision"], d["model"]), (MODEL, REV, "mistral-multimodal-embed-1b"))
        self.assertEqual(d["least"], {"texts": 0.9999, "images": 0.9995})
        self.assertGreaterEqual((len(d["texts"]), len(d["images"])), (5, 4))
        self.assertTrue(any(not t["text"].isascii() for t in d["texts"]) and all(t["text"].strip() for t in d["texts"]))
        for x in (*d["texts"], *d["images"]):
            v = CHECK.floats(x["vector"])
            self.assertEqual(len(v), 1024)
            self.assertAlmostEqual(math.sqrt(math.fsum(a * a for a in v)), 1, places=5)
        shapes = set()
        for x in d["images"]:
            raw = base64.b64decode(x["png"])
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n", x["name"])
            w, h = struct.unpack(">II", raw[16:24])
            self.assertIn(f"{w}x{h}", x["name"])
            data, i = b"", 8
            while i < len(raw):
                n, kind = struct.unpack(">I", raw[i:i + 4])[0], raw[i + 4:i + 8]
                self.assertEqual(struct.unpack(">I", raw[i + 8 + n:i + 12 + n])[0], zlib.crc32(raw[i + 4:i + 8 + n]), (x["name"], kind))
                data, i = data + (raw[i + 8:i + 8 + n] if kind == b"IDAT" else b""), i + 12 + n
            self.assertEqual(len(zlib.decompress(data)), h * (1 + 3 * w), x["name"])
            shapes.add(max(w, h) > 448)
        self.assertEqual(shapes, {True, False}, "one made smaller and one made larger")

    def test_an_install_without_what_it_needs_beside_it_says_which(self):
        end = TEXT.index("is missing next to this script")
        loop = TEXT[TEXT.rindex("for f in ", 0, end):end]
        for name in ('"${CODE_FILES[@]}"', "clipstral-check.py", "clipstral-reference.json", '"$UNIT.template"'):
            self.assertIn(name, loop)
        self.assertIn("CODE_FILES=(" + " ".join(CODE) + ")", TEXT)

    def test_the_installer_ends_on_it(self):
        self.assertIn('python3 -I "$HERE/clipstral-check.py" "http://127.0.0.1:$PORT" "$HERE/clipstral-reference.json"', TEXT)
        self.assertIn("the lane is installed, and not proved", TEXT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
