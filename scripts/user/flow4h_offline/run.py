"""Single process, synthetic_offline. No repository imports or writes by default."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CF = ROOT / "source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path[:0] = [str(HERE), str(CF)]

import oracle
import replay
import test_flow
import test_history


class Totals(unittest.TextTestResult):
    def __init__(self, *args):
        super().__init__(*args)
        self.passed = []

    def addSuccess(self, test):
        self.passed.append(test.id())
        super().addSuccess(test)


def encode(value):
    return json.dumps(value, default=asdict, sort_keys=True, allow_nan=False,
                      ensure_ascii=False, separators=(",", ":")) + "\n"


def traces():
    data = {}
    cases = {}
    for case in replay.CASES:
        _, rows = replay.play(case)
        expected = oracle.REVERSES[case]
        actual = replay.reverses(rows)
        if actual != expected:
            raise AssertionError((case, expected, actual))
        name = case + ".jsonl"
        data[name] = "".join(map(encode, rows)).encode()
        cases[case] = dict(ticks=len(rows), event_ticks=[r["tick"] for r in rows if r["event"]],
                           anchor=rows[-1]["anchor"], handoff=rows[-1]["handoff"],
                           reverse=actual, first_diff=rows[-1]["first_diff"],
                           first_wire_diff=rows[-1]["first_wire_diff"], ended=rows[-1]["ended"],
                           sha256=hashlib.sha256(data[name]).hexdigest())
    return data, cases


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export", type=Path, help="write records to a new directory only")
    args = cli.parse_args()
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
                               for m in (test_flow, test_history))
    result = unittest.TextTestRunner(resultclass=Totals, verbosity=1).run(suite)
    if not result.wasSuccessful() or result.skipped:
        return 1
    groups = Counter(i.split(".")[1][0] for i in result.passed)
    if set(groups) != set("ABCDEFGHIJ"):
        raise AssertionError("incomplete regression matrix")
    data, cases = traces()
    summary = dict(mode="synthetic_offline", passed=len(result.passed), failed=0, untested=0,
                   groups=groups, tests=sorted(result.passed), traces=cases)
    data["summary.json"] = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode()
    print(encode({k: v for k, v in summary.items() if k != "tests"}), end="")
    if args.export:
        args.export.mkdir()
        for name, content in data.items():
            with (args.export / name).open("xb") as stream:
                stream.write(content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
