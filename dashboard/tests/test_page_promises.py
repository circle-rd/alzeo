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


if __name__ == "__main__":
    unittest.main(verbosity=2)
