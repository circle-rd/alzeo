#!/usr/bin/env python3
"""A start, watched: the pure rules of lifecycle.py that say how long it takes, whether it moves, why it may not.

The numbers are the reference box's own: its boot history (cockpit-history.json, 2026-11-30), its telemetry, a line
every 2 s from 2026-10-31 on, and the starts of 2026-11-29 under NVIDIA drivers 615.71.09 and 595.99.02.
"""
import csv
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
FIX = HERE.parent / "fixtures"
sys.path.insert(0, str(HERE.parents[1]))
import lifecycle as lc  # noqa: E402

INKLING = "qwen38-inkling.service"
# what the reference box had recorded on 2026-11-30 (cockpit-history.json), by unit and target
HISTORY = {
    "qwen38-inkling.service:boot:inkling": [377.0, 232.9, 231.1, 232.0, 231.9],
    "qwen38-sglang.service:boot:stock": [217.5, 216.0, 227.1, 229.8, 208.0, 209.8, 210.6, 211.6, 213.5, 214.6, 209.3, 210.8],
    "qwen38-flash.service:boot:flash": [744.0, 963.5, 1469.6, 741.1, 733.7, 896.3, 856.4, 744.7, 766.3, 836.3, 770.6, 943.4],
    "qwen38-image.service:boot:image": [72.4, 171.3, 87.0, 75.7, 73.5, 74.1, 89.8, 81.3, 125.2, 191.8, 79.7, 117.8],
    "qwen38-lfm3.service:boot:lfm3": [98.3, 95.9, 117.6, 100.2, 92.4, 95.1, 103.1, 95.5, 98.5, 96.5, 95.1, 171.9],
    "qwen38-flash-unsloth.service:boot:flash-unsloth": [48.8, 49.5, 49.1, 50.0, 49.5, 48.5, 165.7, 215.3, 167.3, 49.2, 49.2, 50.5],
    "qwen38-ornith-122b.service:boot:ornith-122b": [359.1, 151.3, 150.9, 151.2, 151.2, 150.5, 150.9, 150.3, 151.8, 152.9, 151.2, 154.1],
    "qwen38-transcribe.service:boot:transcribe": [21.9, 22.1, 21.8, 21.8],
    "qwen38-sglang.service:boot:fp8": [489.9, 493.5],
    "qwen38-flash-local.service:boot:flash-local": [336.8, 348.3, 338.0, 337.0, 339.8, 341.9, 341.5, 342.0, 339.4, 391.7, 329.2, 384.1],
    "qwen38-lfm25.service:boot:lfm25": [293.3, 292.0, 307.2],
}


def usual(unit, target):
    return lc.boot_usual(HISTORY, unit, target)


class WhatAStartUsuallyTakes(unittest.TestCase):
    def test_it_is_the_median_of_the_starts_recorded_here_and_how_many(self):
        self.assertEqual((usual(INKLING, "inkling")["s"], usual(INKLING, "inkling")["n"]), (232.0, 5))
        u = usual("qwen38-sglang.service", "stock")
        self.assertEqual((round(u["s"], 2), u["n"]), (212.55, 12))

    def test_one_start_that_went_wrong_does_not_hide_the_next(self):
        # 377 s, its first start, and 171.9 s under driver 615.71.09 are the slowest of their series
        self.assertEqual(usual(INKLING, "inkling")["long"], 290.0)
        self.assertEqual(usual("qwen38-lfm3.service", "lfm3")["long"], 129.4)
        self.assertLess(usual("qwen38-lfm3.service", "lfm3")["long"], 171.9)
        self.assertEqual(usual("qwen38-ornith-122b.service", "ornith-122b")["long"], 189.0)

    def test_the_spread_of_a_lane_counts(self):
        # the flash lane: every start but the slowest, a tenth over; the image lane's 171 s was no accident
        self.assertEqual(usual("qwen38-flash.service", "flash")["long"], 1059.9)
        self.assertEqual(usual("qwen38-image.service", "image")["long"], 188.4)
        # a GGUF read from the disk instead of the page cache takes three times as long, as it did twice
        self.assertEqual(usual("qwen38-flash-unsloth.service", "flash-unsloth")["long"], 184.0)

    def test_a_steady_lane_gets_a_quarter_and_a_short_one_half_a_minute(self):
        self.assertEqual(usual("qwen38-sglang.service", "stock")["long"], 265.7)
        self.assertEqual(usual("qwen38-transcribe.service", "transcribe")["long"], 51.9)
        self.assertEqual(usual("qwen38-sglang.service", "fp8")["long"], 614.6, "two starts: none is set aside")

    def test_a_box_that_recorded_none_gets_the_reference_box_and_twice_that(self):
        self.assertEqual(lc.boot_usual({}, INKLING, "inkling"), {"s": 240.0, "n": 0, "long": 480.0})
        self.assertEqual(lc.boot_usual({}, "qwen38-new.service"), {"s": 600.0, "n": 0, "long": 1200.0})
        # a 15 s lane whose 36.5 GB come from a cold disk the first time
        self.assertEqual(lc.boot_usual({}, "qwen38-transcribe.service"), {"s": 15.0, "n": 0, "long": 135.0})

    def test_the_units_own_series_speaks_for_a_target_that_has_none(self):
        self.assertEqual(lc.boot_usual({INKLING: [100.0, 100.0]}, INKLING, "another"), {"s": 100.0, "n": 2, "long": 130.0})

    def test_it_is_never_under_the_median_nor_under_a_start_that_is_not_the_slowest(self):
        for key, vals in HISTORY.items():
            unit, target = key.split(":boot:")
            u = usual(unit, target)
            self.assertGreater(u["long"], u["s"], key)
            self.assertGreater(u["long"], sorted(vals)[-2], key)

    def test_what_is_no_number_in_a_history_is_left_out(self):
        self.assertEqual(lc.boot_usual({INKLING: [100.0, None, "x", {"s": 1}, 100.0]}, INKLING)["n"], 2)

    def test_the_pages_table_and_the_servers_are_one(self):
        base = (REPO / "dashboard/static/js/base.js").read_text()
        const = dict(re.findall(r"(\w+) = '(qwen38-[\w-]+\.service)'", base))
        line = re.search(r"const READY_DEFAULT = \{(.*?)\};", base).group(1)
        page = {const[name]: float(v) for name, v in re.findall(r"\[(\w+)\]: (\d+)", line)}
        self.assertEqual(page, lc.REFERENCE_BOOT_S)
        self.assertEqual(set(lc.REFERENCE_BOOT_S), set(lc.ENGINE_UNITS))


# each start of the replay: its lane and target
REPLAY = {"inkling-615-1": (INKLING, "inkling"), "inkling-615-2": (INKLING, "inkling"), "inkling-595-low": (INKLING, "inkling"),
          "inkling-595": (INKLING, "inkling"), "inkling-1130": (INKLING, "inkling"),
          "lfm3-615": ("qwen38-lfm3.service", "lfm3"), "lfm3-1130": ("qwen38-lfm3.service", "lfm3"),
          "27b-1130": ("qwen38-sglang.service", "stock"), "flash-local-1130": ("qwen38-flash-local.service", "flash-local"),
          "flash-unsloth-1130": ("qwen38-flash-unsloth.service", "flash-unsloth"),
          "lfm25-1130": ("qwen38-lfm25.service", "lfm25")}


class TheReferenceBoxsStartsAreReplayed(unittest.TestCase):
    """Eleven starts of the reference box, a row every 4 s (fixtures/boot-replay.csv): the two of Inkling under driver
    615.71.09 that never got past their weights and LFM3's that took 171 s for 97; Inkling's under 595.99.02 with the
    clock still held, stopped by hand, and after the power cut, which served; and the six lanes started under 595 on
    2026-11-30, all normal. Each row: the stage its log proved, how many lines its log had, the box's available memory,
    the GPU's power, clock, use and limits. The lane's own disk and memory were not recorded then: they are taken as
    still, the worst case for a false alarm (and the truth of the two that were: the box lost 1.2 GiB in 384 s)."""

    @classmethod
    def setUpClass(cls):
        cls.rows = {}
        with open(FIX / "boot-replay.csv", newline="") as f:
            for r in csv.DictReader(f):
                cls.rows.setdefault(r["boot"], []).append(r)

    def replay(self, name, **still):
        """[(seconds, state, level, held)] of one start."""
        unit, target = REPLAY[name]
        use, watch, reads, out, busy_at = usual(unit, target), {}, [], [], None
        for r in self.rows[name]:
            t = float(r["s"])
            reads.append({"t": t, "mhz": int(r["mhz"]), "max_mhz": 3003, "watts": float(r["watts"]), "use": int(r["use"]),
                          "reasons": int(r["mask"])})
            busy = "loading" if r["state"] != "starting" else None
            busy_at = (busy_at if busy_at is not None else t) if busy else None
            held = lc.gpu_held(reads, t, busy=busy, since=busy_at)
            sample = {"t": t, "avail": int(r["avail_mib"]) * 2 ** 20, "read": 0, "written": 0, "own": 0, "gpu_mem": 0,
                      "use": int(r["use"]), "watts": float(r["watts"]), "line": int(r["lines"]), **still}
            w = lc.boot_watch(watch, sample, state=r["state"], elapsed=t, usual=use, fault=bool(held))
            out.append((t, r["state"], w["level"], held))
        return out

    def first(self, out, pred):
        return next((t for t, state, level, held in out if pred(level, held)), None)

    def weights_at(self, out):
        return next(t for t, state, _, _ in out if state == "loading-weights")

    def test_the_starts_that_never_got_past_their_weights_are_said_within_a_minute_of_them(self):
        for name in ("inkling-615-1", "inkling-615-2"):
            with self.subTest(start=name):
                out = self.replay(name)
                w = self.weights_at(out)
                said = self.first(out, lambda level, held: held)
                still = self.first(out, lambda level, held: level == "still")
                self.assertLessEqual(said - w, 40, "its clock is held: said in tens of seconds")
                self.assertLessEqual(still - w, 72, "it barely moves")
                tail = [level for t, _, level, _ in out if t >= still]
                self.assertEqual(set(tail), {"still"}, "once said, it stays said while nothing moves")
                held = out[-1][3]
                self.assertEqual((held["mhz"], held["reasons"]), (942, 0x400))

    def test_with_no_fault_beside_it_a_still_start_is_said_past_its_usual_time(self):
        # the same rows on a GPU whose clock reads high: what moves is the same, nothing
        unit, target = REPLAY["inkling-615-1"]
        use, watch, out = usual(unit, target), {}, []
        for r in self.rows["inkling-615-1"]:
            t = float(r["s"])
            sample = {"t": t, "avail": int(r["avail_mib"]) * 2 ** 20, "read": 0, "written": 0, "own": 0, "gpu_mem": 0,
                      "use": int(r["use"]), "watts": float(r["watts"]), "line": int(r["lines"])}
            out.append((t, lc.boot_watch(watch, sample, state=r["state"], elapsed=t, usual=use)["level"]))
        still = next(t for t, level in out if level == "still")
        self.assertGreater(still, use["long"])
        self.assertLess(still, use["long"] + 5)
        self.assertNotIn("long", [level for t, level in out if t > still])

    def test_a_clock_held_low_is_said_of_a_start_that_moves_and_no_more(self):
        for name in ("inkling-595-low", "lfm3-615"):
            with self.subTest(start=name):
                out = self.replay(name)
                self.assertIsNotNone(self.first(out, lambda level, held: held))
                self.assertIsNone(self.first(out, lambda level, held: level == "still"))
        # under 595 the driver gave no reason for the same 942 MHz
        self.assertEqual(self.replay("inkling-595-low")[-1][3]["reasons"], 0)
        # LFM3 took 171 s where 97 is usual: long, from 129 s on
        out = self.replay("lfm3-615")
        self.assertEqual(self.first(out, lambda level, held: level == "long"), 132.0)

    def test_the_seven_normal_starts_say_nothing_at_all(self):
        for name in ("inkling-595", "27b-1130", "inkling-1130", "flash-local-1130", "flash-unsloth-1130", "lfm25-1130",
                     "lfm3-1130"):
            with self.subTest(start=name):
                out = self.replay(name)
                self.assertGreater(len(out), 10)
                self.assertEqual({level for _, _, level, _ in out}, {"normal"})
                self.assertEqual([held for _, _, _, held in out if held], [])

    def test_what_was_not_read_is_never_taken_for_still(self):
        for gone in ("read", "own", "gpu_mem", "avail", "use", "watts", "line"):
            with self.subTest(unread=gone):
                out = self.replay("inkling-615-1", **{gone: None})
                self.assertIsNone(self.first(out, lambda level, held: level == "still"), gone)

    def test_a_lane_whose_own_bytes_move_is_not_still(self):
        # 168 MB/s of the lane's own memory, as the 27B's loader takes it, the box's memory and its log standing still
        unit, target = REPLAY["inkling-615-1"]
        for key in ("read", "written", "own", "gpu_mem"):
            watch, levels = {}, set()
            for r in self.rows["inkling-615-1"]:
                t = float(r["s"])
                sample = {"t": t, "avail": 0, "read": 0, "written": 0, "own": 0, "gpu_mem": 0, "use": 1, "watts": 5.0, "line": 1}
                sample[key] = int(168e6 * t)
                levels.add(lc.boot_watch(watch, sample, state="loading-weights", elapsed=t, usual=usual(unit, target),
                                         fault=True)["level"])
            self.assertNotIn("still", levels, key)

    def test_a_silent_compile_a_capture_a_warmup_and_a_held_start_are_never_still(self):
        unit, target = REPLAY["inkling-615-1"]
        for state, held in (("starting", False), ("allocating-kv", False), ("capturing-graphs", False),
                            ("warming-up", False), ("loading-weights", True)):
            watch, levels = {}, []
            for t in range(0, 1200, 4):
                sample = {"t": float(t), "avail": 0, "read": 0, "written": 0, "own": 0, "gpu_mem": 0, "use": 0, "watts": 5.0,
                          "line": 1}
                levels.append(lc.boot_watch(watch, sample, state=state, elapsed=float(t), usual=usual(unit, target),
                                            fault=True, held=held)["level"])
            self.assertNotIn("still", levels, state)
            self.assertEqual("long" in levels, not held, state)

    def test_once_still_another_programs_memory_does_not_unsay_it(self):
        watch, levels = {}, []
        for t in range(0, 240, 4):
            sample = {"t": float(t), "avail": 5 * 2**30 if t > 120 else 0, "read": 0, "written": 0, "own": 0, "gpu_mem": 0,
                      "use": 0, "watts": 5.0, "line": 1}
            levels.append((t, lc.boot_watch(watch, sample, state="loading-weights", elapsed=float(t), fault=True,
                                            usual=usual(INKLING, "inkling"))["level"]))
        self.assertEqual({x for t, x in levels if t >= 64}, {"still"})
        sample["line"] = 2
        self.assertEqual(lc.boot_watch(watch, {**sample, "t": 240.0}, state="loading-weights", elapsed=240.0, fault=True,
                                       usual=usual(INKLING, "inkling"))["level"], "normal", "a line of its log does")

    def test_a_cockpit_that_stood_still_proves_nothing_of_the_lane(self):
        watch, levels = {}, []
        for t in list(range(0, 40, 2)) + list(range(90, 130, 2)):      # no read for 50 s
            sample = {"t": float(t), "avail": 0, "read": 0, "written": 0, "own": 0, "gpu_mem": 0, "use": 0, "watts": 5.0, "line": 1}
            levels.append(lc.boot_watch(watch, sample, state="loading-weights", elapsed=float(t), fault=True,
                                        usual=usual(INKLING, "inkling"))["level"])
        self.assertEqual(set(levels), {"normal"})


class WhatMoves(unittest.TestCase):
    def test_the_lanes_counters_that_went_back_are_unread(self):
        s = {"t": 0.0, "avail": 0, "read": 10, "written": 0, "own": 0, "gpu_mem": 0, "use": 0, "watts": 5.0, "line": 1}
        self.assertIsNone(lc.boot_moved([s, {**s, "t": 2.0, "read": 0}])["disk"])

    def test_one_read_of_a_working_gpu_is_work_even_among_reads_that_failed(self):
        s = {"t": 0.0, "avail": 0, "read": 0, "written": 0, "own": 0, "gpu_mem": 0, "use": None, "watts": None, "line": 1}
        self.assertEqual(lc.boot_moved([s, {**s, "watts": 60.0}])["gpu"], "work")
        self.assertEqual(lc.boot_moved([s, {**s, "use": 96}])["gpu"], "work")
        self.assertIsNone(lc.boot_moved([s, {**s, "use": 0, "watts": 4.0}])["gpu"])
        self.assertEqual(lc.boot_moved([]), {"disk": None, "own": None, "gpu_mem": None, "box": None, "gpu": None, "line": None})

    def test_the_rates_are_the_lanes_own_and_the_boxs_when_unknown(self):
        mk = lambda t, own, avail: {"t": float(t), "read": 5 * 10**8 + 155 * 10**6 * t, "written": 0, "own": own, "avail": avail}
        out = lc.boot_rates([mk(t, 168 * 10**6 * t, 10**11) for t in range(0, 30, 2)], 28.0)
        self.assertAlmostEqual(out["read"], 155e6)
        self.assertAlmostEqual(out["memory"], 168e6)
        # a loader fills a shard's buffer and gives it back: what it gained, not what it has
        saw = [mk(t, 168 * 10**6 * (t % 10), 0) for t in range(0, 30, 2)]
        self.assertGreater(lc.boot_rates(saw, 28.0)["memory"], 1e8)
        out = lc.boot_rates([mk(t, None, 10**11 - 3 * 10**6 * t) for t in range(0, 30, 2)], 28.0)
        self.assertAlmostEqual(out["memory"], 3e6)
        self.assertEqual(lc.boot_rates([mk(0, 0, 0)], 0.0), {"read": None, "memory": None})
        self.assertIsNone(lc.boot_rates([mk(t, None, None) for t in range(0, 30, 2)], 28.0)["memory"])

    def test_the_pace_is_the_whole_checkpoints_at_the_faster_of_the_two(self):
        self.assertEqual(lc.boot_pace({"read": 0.0, "memory": 3.2e6}, 20_400_000_000), 6375)
        self.assertEqual(lc.boot_pace({"read": 155e6, "memory": 10e6}, 15_500_000_000), 100)
        for rates, size in (({"read": None, "memory": None}, 10**10), ({"read": 0, "memory": 4e5}, 10**10),
                            ({"read": 1e8, "memory": None}, None), ({"read": 1e8, "memory": None}, 0)):
            self.assertIsNone(lc.boot_pace(rates, size))

    def test_the_last_line_that_says_something(self):
        lines = ["[2026-11-29 02:34:53 PID135] Found local HF snapshot for x", "\x1b[32m\x1b[0m", "   ", "=====",
                 '[2026-11-29 17:39:03] INFO:     127.0.0.1:58454 - "GET /health HTTP/1.1" 503 Service Unavailable']
        self.assertEqual(lc.last_log_line(lines), lines[0])
        self.assertEqual(lc.last_log_line(["shards:  10%\rshards:  40% | 36/90"]), "shards:  40% | 36/90")
        self.assertEqual(lc.last_log_line(["\x1b[2mLoading transformer\x1b[0m"]), "Loading transformer")
        self.assertEqual(lc.last_log_line([]), "")
        self.assertEqual(len(lc.last_log_line(["x" * 900])), 200)


class TheGpusClock(unittest.TestCase):
    def test_each_bit_has_nvmls_name_and_one_with_none_its_number(self):
        self.assertEqual(lc.clock_reasons(0x400), ["reliability policy (0x400)"])
        self.assertEqual(lc.clock_reasons(0x200), ["board limit policy (0x200)"])
        self.assertEqual(lc.clock_reasons(0x68), ["hardware slowdown", "software thermal slowdown", "hardware thermal slowdown"])
        self.assertEqual(lc.clock_reasons(0x804), ["software power cap", "a reason with no name known (0x800)"])
        for none in (0, None, -1, "0x400"):
            self.assertEqual(lc.clock_reasons(none), [])

    def test_at_rest_idle_and_the_power_cap_are_no_limit(self):
        self.assertEqual(lc.clock_limits(0x5, True), [])
        self.assertEqual(lc.clock_limits(0x4, False), ["software power cap"])
        self.assertEqual(lc.clock_limits(0x400, True), ["reliability policy (0x400)"], "615 gave it at rest too, all day")
        self.assertEqual(lc.clock_limits(None, True), [])

    def reads(self, **kw):
        return [{"t": float(t), "mhz": 942, "max_mhz": 3003, "watts": 5.0, "use": 1, "reasons": 0x400, **kw} for t in range(0, 60, 3)]

    def test_held_low_while_a_lane_loads(self):
        self.assertEqual(lc.gpu_held(self.reads(), 57.0, busy="loading", since=20.0),
                         {"mhz": 942, "max_mhz": 3003, "watts": 5.0, "reasons": 0x400})
        self.assertIsNone(lc.gpu_held(self.reads(), 57.0, busy=None, since=0.0))
        self.assertIsNone(lc.gpu_held(self.reads(), 57.0, busy="loading", since=40.0), "17 s in: not yet")
        self.assertIsNone(lc.gpu_held(self.reads(mhz=None), 57.0, busy="loading", since=0.0))
        self.assertIsNone(lc.gpu_held(self.reads(mhz=1989), 57.0, busy="loading", since=0.0), "the cap of 2,000 MHz")
        one_high = self.reads()
        one_high[-4]["mhz"] = 2411
        self.assertIsNone(lc.gpu_held(one_high, 57.0, busy="loading", since=0.0))
        self.assertIsNotNone(lc.gpu_held(self.reads(max_mhz=None), 57.0, busy="loading", since=0.0))
        self.assertIsNone(lc.gpu_held(self.reads()[:2], 57.0, busy="loading", since=0.0), "the last read is 54 s old")

    def test_a_lane_that_serves_counts_only_at_work(self):
        # LFM3 under 615 (2026-11-29 03:46:05, 2 min 38): 910 to 929 MHz at 7 to 17 W
        self.assertIsNotNone(lc.gpu_held(self.reads(mhz=929, watts=8.2, use=96), 57.0, busy="serving", since=0.0))
        self.assertIsNone(lc.gpu_held(self.reads(mhz=208, watts=4.0, use=0), 57.0, busy="serving", since=0.0), "at rest")
        self.assertIsNone(lc.gpu_held(self.reads(mhz=208, watts=4.0, use=96), 57.0, busy="serving", since=0.0),
                          "nvidia-smi's frozen use")


class WhyAndWhatToDo(unittest.TestCase):
    HELD = {"mhz": 942, "max_mhz": 3003, "watts": 5.1, "reasons": 0x400}
    LAST = {"driver": "580.178.04", "kernel": "6.17.0-1032-nvidia", "day": "2026-11-24"}

    def causes(self, **kw):
        base = dict(held=None, driver="595.99.02", kernel="6.17.0-1032-nvidia", last=None, smi=None, foreign=[], xid=None,
                    refused=0, disk=None)
        return lc.boot_causes(**{**base, **kw})

    def test_the_615_case_whole(self):
        out = self.causes(held=self.HELD, driver="615.71.09", last=self.LAST)
        self.assertEqual(out, ["The GPU's clock is held at 942 MHz of 3,003, 5 W, while this lane loads; the driver says "
                               "what limits it: reliability policy (0x400).",
                               "The NVIDIA driver is 615.71.09; this lane last started under 580.178.04, on 2026-11-24."])
        todo = lc.boot_todo(held=self.HELD, driver="615.71.09", kernel=self.LAST["kernel"], last=self.LAST)
        self.assertEqual(len(todo), 3)
        self.assertIn("go back to NVIDIA driver 580.178.04: the one thing read here that changed", todo[1])
        self.assertIn("cut its power for a minute", todo[2])

    def test_a_driver_and_a_kernel_that_both_changed_are_not_one_change(self):
        out = self.causes(driver="615.71.09", kernel="7.0.0-1024-nvidia", last=self.LAST)
        self.assertEqual(len(out), 2)
        todo = lc.boot_todo(held=None, driver="615.71.09", kernel="7.0.0-1024-nvidia", last=self.LAST)
        self.assertIn("it and the kernel are what changed", todo[1])

    def test_the_rest_one_fact_each(self):
        out = self.causes(held={"mhz": 942, "max_mhz": None, "watts": None, "reasons": 0}, xid={"n": 2, "last": "79, GPU has fallen off the bus"},
                          refused=1, smi="Failed to initialize NVML: Driver/library version mismatch",
                          foreign=[{"name": "python3", "pid": 4242, "bytes": 24e9}],
                          disk={"rate": 3.2e6, "read": 1.2e9, "size": 20.4e9})
        self.assertEqual(out, ["The GPU's clock is held at 942 MHz while this lane loads; the driver gives no reason.",
                               "The GPU driver logged 2 Xid errors since this start, the last: 79, GPU has fallen off the bus.",
                               "The GPU driver refused 1 allocation since this start (NV_ERR_NO_MEMORY in the kernel log).",
                               "python3 (pid 4242) holds 24.0 GB of GPU memory and is not this lane's.",
                               "nvidia-smi does not answer: Failed to initialize NVML: Driver/library version mismatch.",
                               "The disk gives it 3.2 MB/s: 1.2 GB read of a checkpoint of 20.4 GB."])

    def test_nothing_unlike_a_start_that_served_says_nothing(self):
        self.assertEqual(self.causes(), [])
        self.assertEqual(self.causes(driver=None, kernel=None, last=self.LAST), [])
        self.assertEqual(self.causes(driver="580.178.04", last=self.LAST), [])
        self.assertEqual(len(lc.boot_todo(held=None, driver="595.99.02", kernel=None, last=None)), 1)

    def test_durations_in_words(self):
        self.assertEqual([lc.dur_words(s) for s in (41, 89.6, 453, 3600, 4000)], ["41 s", "1 min 30 s", "7 min 33 s", "1 h 00", "1 h 06"])


if __name__ == "__main__":
    unittest.main()
