#!/usr/bin/env python3
"""What the page says it does, and does: the promises an audit of 2026-11-30 found not kept.

Each class is one of them, reproduced before it was fixed. The page's scripts run in node on a DOM
built from the page's own markup (pagejs.py); what needs the two halves reads the other from its
source.
"""
import pathlib
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pagejs  # noqa: E402
from test_page_behaviour import run  # noqa: E402

REPO = pagejs.DASH.parent
HTML = (pagejs.STATIC / "index.html").read_text()


class ThePortsOfTheBox(unittest.TestCase):
    """PORT= and PROXY_PORT= are options of the installer: the page said :30000 and :30001 on every box, next to a
    "Connect a client" that named the real one."""

    def test_the_page_says_the_ports_the_cockpit_read(self):
        r = run(self, r"""
        feed({config: Object.assign({}, CONFIG, {ports: {engine: 31000, proxy: 31001}}), units: UNITS,
              lifecycle: life({'qwen38-sglang.service': eng('ready')}), feed: {rows: []}});
        const text = [$('view-lanes').textContent, $('view-traffic').textContent].join(' ');
        LCARDS.get('qwen38-sglang.service').stop.click();
        const stop = txt('sh-warns'); closeSheet();
        askAction('unit', {verb: 'stop', unit: PROXY_UNIT}, []);
        report({text, stop, proxy: txt('sh-lede'), empty: txt('feed-empty')});
        """)
        for said in (r["text"], r["stop"], r["proxy"], r["empty"]):
            self.assertIn(":31001", said)
        self.assertIn(":31000", r["text"])
        self.assertNotRegex(" ".join(r.values()), r"3000[01]")


class TheLoadSheetSaysItsDownload(unittest.TestCase):
    """A Load of a version this box does not have said "about 13 min in all" over 133 GB of download, its step "Verifies the
    checkpoint", and four lanes' notes named no size at all. The server knows what is here, as Library does, and the room
    on its disk: the sheet says both, before the first click."""

    SHEET = r"""
    const U = JSON.parse(JSON.stringify(UNITS));
    const plan = %s;
    __fetch = async url => String(url).startsWith('/api/load-plan') ? (window.__asked = String(url), plan ? __response(200, plan) : __response(500, {error: 'x'})) : new Promise(() => {});
    feed({config: CONFIG, units: U, machine: {mem: {}, disks: {docker: {free: 128e9, total: 1e12}}}, lanes_ready: {flash: true}, lanes_startable: {flash: true},
          lifecycle: life({'qwen38-sglang.service': eng('ready', {target: 'stock'}), 'qwen38-flash.service': eng('stopped', {target: 'flash'})})});
    askJourney('flash-nvda');
    const before = {status: txt('sh-status'), step: $('sh-journey').children[0].querySelector('.d').textContent};
    await __settle(); await __settle();
    report({before, asked: window.__asked, status: txt('sh-status'), step: $('sh-journey').children[0].querySelector('.d').textContent, warns: txt('sh-warns')});
    """

    def sheet(self, plan):
        return run(self, self.SHEET % plan)

    def test_before_the_server_answers_it_promises_no_time_in_all(self):
        r = self.sheet("null")
        self.assertNotIn("in all", r["before"]["status"])
        self.assertIn("what this box lacks of its checkpoint downloads first", r["before"]["status"])
        self.assertIn("downloads what this box lacks of it", r["before"]["step"])
        self.assertEqual(r["asked"], "/api/load-plan?target=flash-nvda")
        self.assertEqual((r["status"], r["step"]), (r["before"]["status"], r["before"]["step"]))      # no answer: these words stay

    def test_a_checkpoint_not_here_is_said_with_its_size_and_the_room(self):
        r = self.sheet("{target: 'flash-nvda', state: 'absent', mount: '/mnt/ssd', free: 200e9}")
        self.assertRegex(r["status"], r"^\d+ steps: about 133 GB to download first, then it answers in about .+\. Free now: 200\.0 GB on /mnt/ssd")
        self.assertIn("Downloads the checkpoint (about 133 GB)", r["step"])
        self.assertNotIn("Free some room", r["warns"])

    def test_one_begun_says_the_rest(self):
        r = self.sheet("{target: 'flash-nvda', state: 'incomplete', mount: '/mnt/ssd', free: 200e9}")
        self.assertIn("the rest of about 133 GB to download first", r["status"])
        self.assertIn("Downloads the rest of the checkpoint", r["step"])

    def test_one_here_is_said_here_and_timed(self):
        r = self.sheet("{target: 'flash-nvda', state: 'complete', mount: '/mnt/ssd', free: 2e9}")
        self.assertRegex(r["status"], r"^\d+ steps, about .+ in all$")
        self.assertIn("already on this box", r["step"])
        self.assertNotIn("Free some room", r["warns"])

    def test_a_disk_too_full_is_said_before_the_first_click(self):
        # the scripts refuse it, once the Load has begun: nothing said it before (visual audit, 2026-11-30)
        r = self.sheet("{target: 'flash-nvda', state: 'absent', mount: '/mnt/ssd', free: 2e9}")
        self.assertIn("Its checkpoint takes about 133 GB, and /mnt/ssd has 2.0 GB free", r["warns"])

    def test_every_version_names_what_its_first_switch_downloads(self):
        r = run(self, "report(Object.fromEntries(Object.values(LANE_TARGETS).flat().map(t => [t, targetGB(t)])));")
        self.assertEqual([t for t, gb in r.items() if not gb], [], "no size in the note")
        # the sizes the installers ask room for, where they name one in GB (the Flash-Next FP4-Local's is rounded up)
        for script, var, target in (("install-kolibri.sh", "KOLIBRI_FP8_GB", "kolibri"), ("install-kolibri.sh", "KOLIBRI_NVFP4_GB", "kolibri-nvfp4"),
                                    ("install-nemotron.sh", "NEMOTRON_BOLT_GB", "nemotron"), ("install-nemotron-super.sh", "NEMOTRON_SUPER_GB", "nemotron-super"),
                                    ("install-ornith-122b.sh", "ORNITH_122B_GB", "ornith-122b"), ("install-flash-unsloth.sh", "FLASH_UNSLOTH_GB", "flash-unsloth"),
                                    ("install-flash-unsloth.sh", "FLASH_UNSLOTH_IQ3_GB", "flash-unsloth-iq3"), ("install-transcribe.sh", "TRANSCRIBE_GB", "transcribe"),
                                    ("install-lfm25.sh", "LFM25_GB", "lfm25"), ("install-lfm3.sh", "LFM3_GB", "lfm3"), ("install-inkling.sh", "INKLING_GB", "inkling")):
            m = re.search(rf'^{var}="(\d+)"', (REPO / script).read_text(), re.M)
            self.assertEqual(r[target], int(m.group(1)), target)


class DecideLoadsTheVersionItsLaneIsSetTo(unittest.TestCase):
    """The note's button loaded Qwen3.8 Flash-Next's default version on every box: one whose flash lane is on another version
    had its boot pointed elsewhere and 136 GB downloaded, under a button that named neither."""

    BODY = r"""
    const U = JSON.parse(JSON.stringify(UNITS)); %s
    __fetch = async url => url === '/api/systemone' ? __response(200, {available: false, reason: 'no text lane is serving'}) : new Promise(() => {});
    feed({config: CONFIG, units: U, lifecycle: life(%s)});
    showView('decide'); await __settle();
    report($('s1-note').querySelector('button').textContent);
    """

    def test_the_flash_lanes_own_version(self):
        r = run(self, self.BODY % ("", "{'qwen38-flash.service': eng('stopped', {target: 'flash-uncensored'}), 'qwen38-sglang.service': eng('stopped')}"))
        self.assertEqual(r, "Load Qwen3.8 Flash-Next abliterated NVFP4 · dealignai")

    def test_the_27b_on_a_box_without_the_flash_lane(self):
        r = run(self, self.BODY % ("U.units['qwen38-flash.service'] = {active: 'inactive', enabled: ''};", "{'qwen38-sglang.service': eng('stopped', {target: 'fp8'})}"))
        self.assertEqual(r, "Load Qwen3.8 27B FP8 · Qwen")


class LogsWithNothingServing(unittest.TestCase):
    """With nothing serving, Logs opened on the 27B's container, which is gone with its lane: docker's own error in red, on
    the first screen of whoever wanted to know why their lane was down."""

    BODY = r"""
    const U = JSON.parse(JSON.stringify(UNITS)); U.units['qwen38-sglang.service'] = {active: 'inactive', enabled: 'disabled'};
    const asked = [];
    __fetch = async url => { asked.push(String(url)); return String(url) === '/api/logs/qwen38-sglang' ? __response(200, {lines: ['Error response from daemon: No such container: qwen38-sglang']}) : __response(200, {lines: ['a line', 'error: another']}); };
    const L = life({'qwen38-sglang.service': eng('stopped'), 'qwen38-inkling.service': eng('stopped'), 'qwen38-flash.service': eng('stopped')},
                   {events: [{ts: 1, kind: 'state', msg: 'qwen38-flash ready \u2192 stopping'}, {ts: 2, kind: 'state', msg: 'qwen38-inkling stopping \u2192 stopped'}, {ts: 3, kind: 'job', msg: 'stop qwen38-flash: done'}]});
    """

    def test_it_opens_on_the_journal_of_the_lane_that_stopped_last(self):
        r = run(self, self.BODY + r"""
        feed({config: CONFIG, units: U, lifecycle: L});
        showView('logs'); await __settle();
        report({src: $('log-src').value, asked, view: txt('log-view')});
        """)
        self.assertEqual((r["src"], r["asked"]), ("qwen38-inkling.service", ["/api/logs/qwen38-inkling.service"]))
        self.assertIn("a line", r["view"])

    def test_a_container_gone_with_its_lane_is_said_in_words_and_not_in_red(self):
        r = run(self, self.BODY + r"""
        feed({config: CONFIG, units: U, lifecycle: L});
        showView('logs'); await __settle();
        $('log-src').value = 'qwen38-sglang'; await tailLog(); await __settle();
        const gone = {text: txt('log-view'), red: $('log-view').querySelectorAll('.l-err').length};
        $('log-src').value = 'qwen38-sglang.service'; await tailLog(); await __settle();
        report({gone, red: $('log-view').querySelectorAll('.l-err').length});
        """)
        self.assertEqual(r["gone"]["red"], 0)
        self.assertNotIn("Error response", r["gone"]["text"])
        self.assertIn("Qwen3.8 27B is not running, and its container went with it. Its last lines are in its journal", r["gone"]["text"])
        self.assertEqual(r["red"], 1)      # an error of the journal's own stays red

    def test_opened_before_the_first_state_it_picks_its_source_again(self):
        r = run(self, self.BODY + r"""
        showView('logs'); await __settle();
        feed({config: CONFIG, units: UNITS, lifecycle: life({'qwen38-flash.service': eng('ready', {target: 'flash'}), 'qwen38-sglang.service': eng('stopped')})});
        await __settle();
        const at = $('log-src').value;
        feed({lifecycle: L}); await __settle();
        report({at, later: $('log-src').value, n: asked.length});
        """)
        self.assertEqual((r["at"], r["later"], r["n"]), ("qwen38-flash", "qwen38-flash", 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
