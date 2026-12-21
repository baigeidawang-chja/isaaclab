"""Single-process, read-only by default, three-stage synthetic_offline replay."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from risk4h2a import run_all as previous
from explore4h3a import results, test_approach, test_matrix, test_memory, test_paths

BASE = previous.old.ROOT / "agent/results/cobra_flex"
STORED = BASE / "20261221_123635_4H3A"
INPUTS = {"interfaces.csv": "8b11633c2f0c47ccd79d15a5ad702087d6fd9af01ee0b6fa7bee4ec68feef1b2",
          "protocol.json": "1de3f5fc3b811a5b707354d482ef0b50de06f13a2f15cad663aae07029017d20"}


def inherited():
    saved = sys.argv
    capture = io.StringIO()
    try:
        sys.argv = [previous.__file__]
        with redirect_stdout(capture):
            previous.main()
    finally:
        sys.argv = saved
        print(capture.getvalue(), end="", flush=True)
    record = json.loads(capture.getvalue().splitlines()[-1])
    for name in ("summary", "short"):
        content = (BASE / "20261221_120332_4H2A" / (name + ".json")).read_bytes()
        if sha256(content).hexdigest() != record[name + "_sha256"]:
            raise AssertionError("4H-2A replay changed: " + name)
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export", type=Path, help="optional fresh temporary directory for new outputs")
    args = cli.parse_args()
    data = {key: (STORED / key).read_bytes() for key in INPUTS}
    if {k: sha256(v).hexdigest() for k, v in data.items()} != INPUTS:
        raise AssertionError("pre-registered inputs changed")
    baseline = inherited()
    passed = dict(baseline["passed"])
    passed["joint_0_2A"] = passed.pop("joint")
    tests = {"4H-3A": previous.check("4H-3A", test_paths, test_memory),
             "joint_0_2A_3A": previous.check("4H-0 + 4H-2A + 4H-3A", test_approach, test_matrix)}
    passed.update({name: len(ids) for name, ids in tests.items()})
    comparison, candidates, traces = results.compare()
    rows = comparison["paired"] + comparison["variants"]
    summary = dict(mode="synthetic_offline", passed=passed, failed=0, skipped=0,
                   tests=tests, inherited=baseline, inputs=INPUTS, forks=comparison["forks"],
                   candidate_rows=len(candidates["rows"]), paired=len(comparison["paired"]),
                   variants=len(comparison["variants"]), over_budget=sum(r["over_budget"] for r in rows),
                   unauthorized=sum(r["unauthorized"] for r in rows), physical="NOT_EVALUATED")
    for name, item in (("summary", summary), ("paired", comparison),
                       ("candidates", candidates), ("traces", traces)):
        data[name+".json"] = results.encode(item)
    if args.export:
        args.export.mkdir()
        for name, raw in data.items():
            with (args.export / name).open("xb") as stream:
                stream.write(raw)
    else:
        for name, raw in data.items():
            if raw != (STORED / name).read_bytes():
                raise AssertionError("replay mismatch: " + name)
    hashes = {name: sha256(raw).hexdigest() for name, raw in data.items()}
    print(json.dumps(dict(mode=summary["mode"], passed=passed, failed=0, skipped=0,
                          unauthorized=summary["unauthorized"], over_budget=summary["over_budget"],
                          artifacts=hashes), sort_keys=True))


if __name__ == "__main__":
    main()
