"""Read-only verification after closure. No Isaac startup, training or new data."""
from cobra_r6_config import *
bind()
from audit_cobra_r6 import check
from metrics_cobra_r6 import paired,rank
from run_cobra_r6 import hashes
from collections import Counter


def main():
    mount()
    receipt=read(PACK/"receipt.json")
    state=read(STATE)
    assert state["closed"] and state["active"] is None and not LEASE.exists()
    assert read(ROOT/"closure.json")==receipt["closure"]
    assert digest(ROOT/"manifest.json")==receipt["closure"]["manifest"]
    assert digest(REG)==state["seal"]==digest(PACK/"preregistration.json")
    assert read(ROOT/"candidates.json")["code"]==hashes()
    assert digest(ROOT/BASELINE)==SHA and digest(ROOT/FIFTH)==SHA5
    assert digest(ROOT/"fitB/trained.pt")==read(ROOT/"fitB/done.json")["sha"]
    for f,v in read(ROOT/"manifest.json").items():
        assert digest(ROOT/f)==v["sha"],f
    exclusion=set(GROUPS["V"]+GROUPS["H"])
    assert all(int(r["um"]) not in exclusion for r in csvrows(PACK/"sources.csv"))
    specs=[read(ROOT/n/"launch.json")["cfg"] for n in state["results"]]
    assert not any(s["kind"] in ("held","reload") for s in specs)
    assert all(x["ok"] for x in state["results"].values())
    assert sum(s["kind"]=="fit" for s in specs)==2 and sum(s["kind"]=="ppo" for s in specs)==1
    count=sum(bool(c.get("actions")) for s in specs for c in s.get("cases",[]))
    assert count==len(csvrows(PACK/"branches.csv"))==149
    assert sum(s["script"]=="sim_cobra_r6" for s in specs)==19
    rows=[]
    for n in ("VY","V0"):
        stats,surfaces=check(n)
        assert surfaces["verified"]==28 and all(r["recomputed"] and not r["packet_errors"] for r in stats)
        v=read(ROOT/n/"vehicles.json")
        assert [key(r) for r in v]==list(map(key,panels()["V"]))
        rows.append(v)
    winner=read(PACK/"winner.json")
    assert not winner["qualified"] and winner["model"] is None
    assert rank(rows[1],rows[0])+[0]==winner["scores"]["fitB/trained.pt"]
    for clock in ("nominal","joint"):
        values=paired(*rows,clock)
        reported={r["metric"]:r for r in csvrows(PACK/"paired_changes.csv")
                  if r["phase_set"]=="V6" and r["clock"]==clock}
        assert values.keys()==reported.keys()
        for f,v in values.items():
            for k,x in v.items():
                assert reported[f][k]==str(x),(clock,f,k)
        print(clock,{k:(v["base"],v["trial"]) for k,v in values.items()
                     if k in ("safe","S06_active","restart","B06","joint","shared_hold","stop")})
    print("verified 56 selection cases; no selected model; H6 unopened")


if __name__=="__main__":
    main()
