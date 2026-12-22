"""Find the first mirror discrepancy, not a preselected timestamp or a route hint."""
import numpy as np
from run_cobra_4hfast_r1 import ROOT, REG, PACK, read, store
from analyze_cobra_4hfast import load_slot,index
from export_cobra_4hfast import write_table


def mismatch(a,b):
    n=min(len(a),len(b))
    return index((a[:n]!=b[:n]).reshape(n,-1).any(1))


def compare(tag):
    rows=[]
    summary={}
    cases=read(ROOT/tag/"launch.json")["cases"]
    surfaces=read(REG)["surfaces"]
    for method in ("B1","R1","noSide"):
        traces={}
        for s in ("S5","S6"):
            i=next(i for i,c in enumerate(cases) if c["name"]==s+"_"+method)
            o,d=load_slot(ROOT/tag,i)
            traces[s]=d
        a,b=traces.values()
        audit={key:mismatch(a[key],b[key]) for key in a}
        summary[method]=dict(first_zero_based_index=audit,compared_packets=min(len(a["wire"]),len(b["wire"])))
        i=audit["raw"]
        if i is None:
            continue
        summary[method]["first_physical_s"]=(i+1)*.0005
        for s,d in traces.items():
            tiles=surfaces[s]
            for h in range(max(0,i-200),min(len(d["raw"]),i+201)):
                for j,w in enumerate(("FL","FR","RL","RR")):
                    loads=d["tiles"][h,j]
                    visible=[k for k,f in enumerate(loads[:len(tiles)]) if f>.01]
                    rows.append(dict(method=method,scene=s,end_s=(h+1)*.0005,step=h+1,wheel=w,
                        center_s=d["raw"][h,3+j],center_y=d["extra"][h,1+j],
                        visible=";".join(tiles[k][0] for k in visible),
                        material=";".join(tiles[k][-1] for k in visible),
                        signal_N=";".join(str(loads[k]) for k in visible),
                        omega=d["raw"][h,11+j],yaw=d["extra"][h,0]))
    store(PACK/"mirror.json",summary)
    write_table(PACK/"mirror.csv",rows)
    print(summary)


if __name__=="__main__":
    compare("six")
