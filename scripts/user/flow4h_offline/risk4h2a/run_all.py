"""Portable single-process 4H-0 + 4H-2A synthetic_offline verification."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as old
from risk4h2a import test_geometry, test_joint, test_marking
from risk4h2a.fixtures import collect
from flow4h.risk_marking.events import encode


def check(label, *modules):
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in modules)
    print(label, flush=True)
    result = unittest.TextTestRunner(resultclass=old.Totals, verbosity=1).run(suite)
    if not result.wasSuccessful() or result.skipped or not result.passed:
        raise SystemExit(1)
    return sorted(result.passed)


def inherited():
    tests = check("4H-0", old.test_flow, old.test_history)
    data, traces = old.traces()
    directory = old.ROOT / "agent/results/cobra_flex/20261221_B9DpPhG_4H0"
    summary = json.loads((directory / "summary.json").read_bytes())
    if tests != summary["tests"] or encode(traces) != encode(summary["traces"]):
        raise AssertionError("inherited test inventory or trace digest changed")
    for name, stream in data.items():
        if stream != (directory / name).read_bytes():
            raise AssertionError("inherited trace mismatch: " + name)
    return tests, traces


def examples():
    cases = {}
    for case in ("normal", "short", "pending", "expiry", "cancel", "close", "missing_ack"):
        j, trace = collect("short" if case == "pending" else case, confirm=case != "pending")
        if trace.errors:
            raise AssertionError(trace.errors[0])
        data = j.view()
        a = data["attempts"][0]
        s = a["sections"][0]
        cases[case] = dict(ticks=len(trace.rows), approaches=data["approaches"],
                           updates=data["updates"], marks=data["marked"], segments=data["segments"],
                           event_ids=[e["id"] for e in s["events"]], passage=s["passage"],
                           evidence=s["evidence"], candidates=len(s["candidates"]), entry=s["entry"],
                           phase_end=a["ended"], physical=a["physical"],
                           disposition=a["disposition"], handoff_s=a["handoff_s"],
                           episodes=data["episodes"], ack_id=a["ack_id"], back_task=a["back_task"],
                           rejected=Counter(r["reason"] for r in data["rejected"]),
                           reverse_ticks=list(old.replay.reverses(trace.rows)), m3=trace.m3,
                           archive_sha256=sha256(j.dumps().encode()).hexdigest())
    return cases


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export", type=Path, help="new temporary export directory only")
    args = cli.parse_args()
    tests, original = inherited()
    marking = check("4H-2A", test_geometry, test_marking)
    joint = check("4H-0 + 4H-2A", test_joint)
    groups = {"4H-0": tests, "4H-2A": marking, "joint": joint}
    totals = {k: len(v) for k, v in groups.items()}
    cases = examples()
    doc = dict(mode="synthetic_offline", passed=totals, failed=0, skipped=0,
               tests=groups, baseline=original, cases=cases)
    summary = (json.dumps(doc, ensure_ascii=False, allow_nan=False, sort_keys=True,
                          indent=2) + "\n").encode()
    j, _ = collect("short")
    if args.export:
        args.export.mkdir()
        with (args.export / "summary.json").open("xb") as output:
            output.write(summary)
        with (args.export / "short.json").open("xb") as output:
            output.write(j.dumps().encode())
    print(encode(dict(passed=totals, failed=0, skipped=0, mode=doc["mode"],
                      summary_sha256=sha256(summary).hexdigest(),
                      short_sha256=cases["short"]["archive_sha256"])))


if __name__ == "__main__":
    main()
