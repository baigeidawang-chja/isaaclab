"""Read-only, per-slot terminal receipts for a supervisor interruption. No tail reconstruction."""
import hashlib
import numpy as np

from run_cobra_4hfast_r1 import ROOT, REG, read, sha, store
from analyze_cobra_4hfast_r1 import data, load_slot
from shadow_cobra_4hfast_r1 import branch_rows


def inspect(tag):
    folder=ROOT/tag
    cfg=read(folder/"launch.json")
    end=read(folder/"exit.json")
    assert cfg["registration"] == sha(REG) and cfg["models"] == read(REG)["models"]
    assert not end["ok"] and end["code"] == -15 and "SystemExit" in end["error"]
    for filename,h in end["hashes"].items():
        if filename not in ("kit.log","console.log"):
            assert sha(folder/filename)==h
            continue
        # Kit appends shutdown lines after the wrapper receives SIGTERM.
        digest=hashlib.sha256()
        lines=[]
        with (folder/filename).open("rb") as stream:
            for line in stream:
                lines.append(line)
                digest.update(line)
                if digest.hexdigest()==h:
                    break
        assert digest.hexdigest()==h
        if filename=="console.log":
            console=b"".join(lines).decode()
    runtime=read(folder/"runtime.json")
    assert runtime["full_config_equal"] and runtime["source_USD_equal"] and not runtime["iq_valid"]
    markers={}
    for line in console.splitlines():
        if line.startswith("end "):
            _,name,k,reason=line.split()[:4]
            assert name not in markers
            markers[name]=(int(k),reason)
    results={}
    for i,c in enumerate(cfg["cases"]):
        name=c["name"]
        if name not in markers:
            continue
        o,d=load_slot(folder,i)
        assert len(o)*100==len(d["raw"]) and len(o)<=20*c["timeout"]
        assert o[-1]["done"] and not any(q["done"] for q in o[:-1])
        assert markers[name]==(len(o)-1,o[-1]["done"])
        results[name]=(c,o,d)
    assert set(markers)==set(results)
    return results


def development():
    cars=dict(branch_rows("retreat"))
    if read(ROOT/"pair"/"exit.json")["ok"]:
        cars.update(branch_rows("pair"))
        return cars
    interrupted=inspect("pair")
    assert set(interrupted)=={"S3_R1","S3_B1","S3_limited","S4_limited"}
    cars.update(interrupted)
    retry=dict(branch_rows("pairB1"))
    assert set(retry)=={"S4_B1"}
    old=read(ROOT/"pair"/"launch.json")
    assert retry["S4_B1"][0]==old["cases"][3]
    prev,arr=load_slot(ROOT/"pair",3)
    _,o,d=retry["S4_B1"]
    checks={k:bool(np.array_equal(v,d[k][:len(v)])) for k,v in arr.items()}
    print("Incomplete S4 B1 vs new initial run:",len(prev),checks)
    cars.update(retry)
    return cars


if __name__=="__main__":
    for name,(case,o,d) in inspect("pair").items():
        print(name,len(o),len(d["raw"]),o[-1]["done"])
