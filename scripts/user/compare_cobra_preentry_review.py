"""Compare immutable3A r2 with reviewed analysis and preserve the test receipt."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before",type=Path,required=True);p.add_argument("--after",type=Path,required=True)
    p.add_argument("--raw-root",type=Path,required=True)
    a=p.parse_args();results={}
    for path in a.before.glob("*.csv"):
        other=a.after/path.name
        if not other.exists():
            results[path.name]={"missing_after":True};continue
        x,y=pd.read_csv(path),pd.read_csv(other)
        common=x.columns.intersection(y.columns)
        results[path.name]={"before_rows":len(x),"after_rows":len(y),
            "changed_common_columns":[c for c in common if not x[c].equals(y[c])],
            "new_columns":list(y.columns.difference(x.columns)),
            "before_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "after_sha256":hashlib.sha256(other.read_bytes()).hexdigest()}
    command=[sys.executable,"-m","unittest","discover","-s","scripts/user","-p","test_cobra_*.py","-v"]
    with (a.after/"review_tests.log").open("x") as stream:
        code=subprocess.run(command,env=dict(os.environ,COBRA_PREENTRY_DATA_ROOT=str(a.raw_root)),
                            stdout=stream,stderr=subprocess.STDOUT).returncode
    (a.after/"review_comparison.json").write_text(json.dumps(dict(tables=results,test_exit_code=code,test_argv=command,
        guard_changes="Observation/IMU gap75ms;wheel gap115ms;invalidity resets window but not timestamp high-water marks;separate late-send category",
        signal_thresholds_changed=False,physics_rerun=False),indent=2))
    print(json.dumps(results,indent=2))
    if code:raise SystemExit(code)


if __name__=="__main__":main()
