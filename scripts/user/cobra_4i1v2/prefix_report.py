"""Post-seal diagnostics only. Count shared histories and localize risk re-entry."""
import hashlib
from audit import diff
from measure import *


def compare(records):
    keys=("obs","rx","wire","raw")
    def pair(q,w):
        left,lu=records[q]
        right,ru=records[w]
        return {k:diff(lu[k],ru[k]) for k in keys}
    rows=[]
    for u in sorted(records):
        for v in sorted(records):
            if u>=v or u[0]!=v[0]:
                continue
            if (u[1]!=v[1])==(u[2]!=v[2]):
                continue
            d=pair(u,v)
            rows.append(dict(point=u[0],a="_".join(u[1:]),b="_".join(v[1:]),
                             first_rx_k=d["rx"],first_obs_k=d["obs"],first_packet_k=d["wire"],
                             first_raw_s=None if d["raw"] is None else (d["raw"]+1)*DT))
    return rows


def details(folders):
    out=[]
    traces={}
    exits=[]
    for path in folders:
        cfg=read(path/"launch.json")
        assert cfg["stage"]=="test"
        for i,(c,q) in enumerate(zip(cfg["cases"],read(path/"analysis.json"),strict=True)):
            if c["method"]!="C" or c["scene"] not in ("S2","S4"):
                continue
            o,d=load_slot(path,i)
            key=c["name"].split("_")[1],c["scene"],c["clock"]
            traces[key]=o,d
            stats=q["summary"]
            stop=stats["first_stop"]
            p=np.array([r["prob"][2] if "d" in r else -1 for r in o])
            k=int(p.argmax())
            ack=q["stops"][0] if stop else None
            limit=stop if stop else c["switch"]
            hist=hashlib.sha256(d["obs"][:limit].tobytes()).hexdigest()
            out.append(dict(point=key[0],scene=key[1],clock=key[2],task=stats["task"],k_peak=k,
                            probability=p.max(),peak_pre_step=p[:c["switch"]].max(),peak_pre_step_k=int(p[:c["switch"]].argmax()),
                            protect_argmax_realized_prefix=any(np.argmax(r["prob"])==2 for r in o if "d" in r),
                            n_until_request_or_step=limit,observation_digest=hist,
                            zero_k=stop,delta_k=None if stop is None else stop-1-c["switch"],
                            proposal_p=None if stop is None else p[stop-1],
                            confirmed=None if not stop else ack["first"]["confirmed"],
                            max_mm=None if not stop else ack["first"]["max_translation_mm"],
                            m3_mm=ack and ack["m3_mm"],M3_clear=ack and ack["m3_clear"],
                            supplement_mm=ack and ack["supplement_mm"],
                            exit_s=ack and ack["exit_s"],reentry_s=ack and ack["reentry_s"],
                            final_margin_mm=ack and ack["clearance_mm"]))
            if ack and ack["reentry_s"] is not None:
                j=round(ack["reentry_s"]/DT)-1
                region=[i for i,r in enumerate(surface(key[1])) if r[-1]=="O070"]
                for h in range(j-2,min(len(d["raw"]),j+4)):
                    loads=d["tiles"][h,:2,:][:,region].sum(1)
                    s=1000*(ack["entry"]-d["raw"][h,3:5].astype(float))
                    exits.append(dict(point=key[0],scene=key[1],clock=key[2],time=(h+1)*DT,
                                      FL_mm=s[0],FR_mm=s[1],FL_N=loads[0],FR_N=loads[1]))
    return out,compare(traces),exits


if __name__=="__main__":
    rows,comparisons,windows=details(ROOT/a for a in sys.argv[1:])
    for name,data in zip(("requests","identifiability","reentry"),(rows,comparisons,windows)):
        if data:
            write_table(PACK/(name+".csv"),data)
    print(len(rows),"cases,",len({q["observation_digest"] for q in rows}),"prefixes through decision or switch")
