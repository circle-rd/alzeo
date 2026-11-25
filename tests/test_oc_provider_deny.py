#!/usr/bin/env python3
"""OpenCode's hosted provider and its free models stay listed beside this box's (decision 1595, 2026-11-25).

1.x lists opencode's own provider and its free models (big-pickle and the others) in the Agent tab's
picker, beside this box's lanes. From v1.56.0 to v1.59.0 the config install.sh generates for OpenCode 2
denied that provider ("policies": provider.use on "opencode"), and a fresh install copied the deny into
the user's global config, which opencode reads too: on 2.x the free models were gone from the picker,
and nobody had decided it (the owner found it on the reference box, 2026-11-25). The generated config
denies no provider now (tests/test_install_oc_artifact.py), and an update takes that exact deny back
out of the global config: --remove-provider-deny. A deny of the person's own stays, and
"disabled_providers": ["opencode"], which 2.x reads as that same deny (config/normalize.ts of 2.3.2),
is how a person keeps the provider out: nothing here ever touches it."""
import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO / "oc-merge-limits.py"
INSTALL = REPO / "install.sh"
DENY = {"action": "provider.use", "resource": "opencode", "effect": "deny"}
BOX = {"qwen38": {"npm": "@ai-sdk/openai-compatible", "name": "Qwen3.8-27B (DGX Spark)",
                  "models": {"qwen3.8-27b": {"name": "Qwen3.8-27B (local)"}}}}


def ocm():
    spec = importlib.util.spec_from_file_location("ocm_provider_deny", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def the_copy(**changes) -> dict:
    """The global config a fresh v1.56.0 to v1.59.0 install of OpenCode 2 left: its generated config."""
    doc = {"$schema": "https://opencode.ai/config.json", "provider": BOX,
           "compaction": {"keep": {"tokens": 132000}, "background": True},
           "model": "qwen38/qwen3.8-27b", "small_model": "qwen38/qwen3.8-27b",
           "policies": [DENY], "share": "disabled", "websearch": False, "update": "disable"}
    doc.update(changes)
    return doc


# the same copy, edited by its person: a comment, a key of theirs, a trailing comma
EDITED = ('{\n'
          '  "$schema": "https://opencode.ai/config.json",\n'
          '  // mine: keep this line\n'
          '  "provider": ' + json.dumps(BOX) + ',\n'
          '  "model": "qwen38/qwen3.8-27b",\n'
          '  "policies": [\n'
          '    {"action": "provider.use", "resource": "opencode", "effect": "deny"}  /* the copy\'s */\n'
          '  ],\n'
          '  "share": "disabled",\n'
          '  "plugin": ["mine.js"],\n'
          '}\n')


def run(path):
    r = subprocess.run([sys.executable, str(SCRIPT), str(path), "--remove-provider-deny"],
                       capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr


class TheDenyACopyCarriedGoes(unittest.TestCase):

    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix="oc-provider-deny-"))
        self.cfg = self.dir / "opencode.json"

    def backups(self):
        return sorted(self.dir.glob("opencode.json.bak-*"))

    def test_the_exact_deny_goes_and_nothing_else_moves(self):
        m = ocm()
        for name, text in (("the copy", json.dumps(the_copy(), indent=2) + "\n"), ("edited by its person", EDITED)):
            with self.subTest(name):
                for b in self.backups():
                    b.unlink()
                self.cfg.write_text(text)
                rc, out = run(self.cfg)
                self.assertEqual(rc, 0, out)
                self.assertIn("free models are listed again", out)
                after = self.cfg.read_text()
                want = m.load(text)
                del want["policies"]
                self.assertEqual(m.load(after), want)
                self.assertNotIn("provider.use", after)
                # every line outside the policies member is as it was, in its order
                kept = [ln for ln in text.splitlines()
                        if not any(w in ln for w in ('"policies"', "provider.use", '"action"', '"resource"',
                                                      '"effect"', "    {", "    }", "  ],"))]
                self.assertEqual([ln for ln in after.splitlines() if ln in kept], kept)
                if name == "edited by its person":
                    self.assertIn("  // mine: keep this line\n", after)
                    self.assertIn('  "plugin": ["mine.js"],\n}', after)
                # one backup, holding the file as it was
                self.assertEqual([b.read_text() for b in self.backups()], [text])

    def test_a_second_run_changes_nothing(self):
        self.cfg.write_text(json.dumps(the_copy(), indent=2) + "\n")
        self.assertEqual(run(self.cfg)[0], 0)
        once = self.cfg.read_text()
        rc, out = run(self.cfg)
        self.assertEqual(rc, 0, out)
        self.assertIn("unchanged", out)
        self.assertEqual(self.cfg.read_text(), once)
        self.assertEqual(len(self.backups()), 1, "no backup for a run that changes nothing")

    def test_policies_of_the_persons_own_stay(self):
        anthropic = {"action": "provider.use", "resource": "anthropic", "effect": "deny"}
        for pol, said in (([DENY, anthropic], "rules of yours"), ([anthropic, DENY], "rules of yours"),
                          ([DENY, DENY], "rules of yours"),
                          ([{"action": "provider.use", "resource": "*", "effect": "deny"}], "not the one this box wrote"),
                          ([{**DENY, "effect": "allow"}], "not the one this box wrote"),
                          ([], "not the one this box wrote"),
                          ({"provider.use": "deny"}, "not the one this box wrote")):
            with self.subTest(pol=pol):
                text = json.dumps(the_copy(policies=pol), indent=2) + "\n"
                self.cfg.write_text(text)
                rc, out = run(self.cfg)
                self.assertEqual(rc, 0, out)
                self.assertIn(said, out)
                self.assertEqual(self.cfg.read_text(), text)
                self.assertEqual(self.backups(), [])

    def test_disabled_providers_is_never_touched(self):
        # how a person keeps opencode's provider out: 2.x reads it as the same deny, and no update takes it out
        text = json.dumps(the_copy(policies=None, disabled_providers=["opencode"]), indent=2) + "\n"
        text = text.replace('  "policies": null,\n', "")
        self.assertNotIn("policies", text)
        self.cfg.write_text(text)
        rc, out = run(self.cfg)
        self.assertEqual(rc, 0, out)
        self.assertIn("unchanged", out)
        self.assertEqual(self.cfg.read_text(), text)
        self.assertEqual(self.backups(), [])

    def test_a_file_it_cannot_read_is_left_as_it_is(self):
        for text in ('{"policies": [', "[1, 2]\n"):
            with self.subTest(text=text):
                self.cfg.write_text(text)
                rc, out = run(self.cfg)
                self.assertEqual(rc, 1, out)
                self.assertEqual(self.cfg.read_text(), text)
                self.assertEqual(self.backups(), [])

    def test_the_deny_is_the_one_the_releases_wrote(self):
        # v1.56.0 to v1.59.0 wrote exactly this (install.sh, the generated v2 config); the purge of
        # uninstall.sh still counts it as this box's in a copy made then
        self.assertEqual(ocm().PROVIDER_DENY_V156, [DENY])


class TheInstallTakesItOutOfTheGlobalConfig(unittest.TestCase):
    """install.sh runs it on the user's global config when that one already lists this box's providers, as
    the copy of a fresh v1.56.0 to v1.59.0 install does, whichever major the box serves. The installer's
    own lines, run as written."""

    def block(self):
        text = INSTALL.read_text()
        start = text.index('OC_USER_CFG="$HOME/.config/opencode/opencode.json"\n# A box with no opencode config')
        end = text.index("\nfi\n", text.index("block from $CONFIG_DIR/opencode.json into it", start)) + 4
        return text[start:end]

    def run_it(self, existing: str, serve_major: str):
        home = pathlib.Path(tempfile.mkdtemp(prefix="oc-provider-deny-home-"))
        cfg_dir = home / ".config" / "qwen38"
        cfg_dir.mkdir(parents=True)
        generated = the_copy()
        del generated["policies"]
        (cfg_dir / "opencode.json").write_text(json.dumps(generated, indent=2) + "\n")
        user = home / ".config" / "opencode" / "opencode.json"
        user.parent.mkdir(parents=True)
        user.write_text(existing)
        prelude = f'CONFIG_DIR="{cfg_dir}"; REPO_DIR="{REPO}"; OC_SERVE_MAJOR={serve_major}\n'
        r = subprocess.run(["bash", "-c", "set -euo pipefail\n" + prelude + self.block()],
                           capture_output=True, text=True, timeout=120,
                           env={"HOME": str(home), "PATH": "/usr/bin:/bin"})
        return r.returncode, r.stdout + r.stderr, user

    def test_an_update_takes_the_copys_deny_out(self):
        for serve_major in ("2", "1"):
            with self.subTest(serve_major=serve_major):
                rc, out, user = self.run_it(json.dumps(the_copy(), indent=2) + "\n", serve_major)
                self.assertEqual(rc, 0, out)
                doc = json.loads(user.read_text())
                self.assertNotIn("policies", doc)
                self.assertIn("free models are listed again", out)
                # the rest of the copy is kept
                self.assertEqual((doc["model"], doc["small_model"], doc["share"], doc["websearch"], doc["update"]),
                                 ("qwen38/qwen3.8-27b", "qwen38/qwen3.8-27b", "disabled", False, "disable"))

    def test_a_deny_of_the_persons_own_stays(self):
        anthropic = {"action": "provider.use", "resource": "anthropic", "effect": "deny"}
        rc, out, user = self.run_it(json.dumps(the_copy(policies=[anthropic, DENY]), indent=2) + "\n", "2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(json.loads(user.read_text())["policies"], [anthropic, DENY])
        self.assertIn("rules of yours", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
