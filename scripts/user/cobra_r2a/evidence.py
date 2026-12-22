"""Offline handoff/prefix and support diagnostics. No authority to run a simulator."""
from campaign import ROOT, DATA, REF, PACK, read, batches
from measure import DT, load_slot, np, verified, write_table, pose, parking


def first_difference(a,b,interval):
    n=min(len(a),len(b))
    hit=np.flatnonzero(np.any(a[:n]!=b[:n],axis=1))
    return None if not len(hit) else float(hit[0]+int(interval==DT))*interval


def compare(tag,i,prior,j,historical=False):
    base=DATA/'cobra_flex_4hfast_r1'/REF['id'] if historical else ROOT
    r,d=load_slot(ROOT/tag,i)
    p,f=load_slot(base/prior,j)
    result=dict(tag=tag,slot=i,baseline=prior,other_slot=j,historical=historical,
                common_k=min(len(r),len(p)),end_k=len(r),baseline_end_k=len(p))
    for key,cols in (("body",slice(0,3)),("omega",slice(11,15)),("applied",slice(35,39))):
        result[key+"_first_s"]=first_difference(d["raw"][:,cols],f["raw"][:,cols],DT)
    for key in ("wire","rx"):
        result[key+"_first_s"]=first_difference(d[key],f[key],.05)
    return result


def compare_all():
    for tag,i,p,j in (("longitudinal",4,"pairB1",0),("longitudinal",5,"retreat",1),
                      ("s5base",2,"retreat",3)):
        yield compare(tag,i,p,j,True)
    tasks=sorted((f for f in batches() if read(f/"launch.json")["stage"]=="task" and
                  read(f/"launch.json")["cases"][0]["scene"]=="S5" and read(f/"exit.json")["ok"]),
                 key=lambda f:read(f/"launch.json")["start"])
    for before,after in zip(tasks,tasks[1:]):
        for i in range(3):
            yield compare(after.name,i,before.name,i)
    for folder in batches():
        if not read(folder/"exit.json")["ok"]:
            continue
        a=read(folder/"launch.json")
        if a["stage"] in ("task","formal"):
            for base in range(0,len(a["cases"]),3):
                yield compare(folder.name,base+2,folder.name,base+1)
                if a["stage"]=="formal":
                    j=8 if a["cases"][base]["scene"]=="S5" else 11
                    for i,jj in enumerate((j,j+2,j+1)):
                        yield compare(folder.name,base+i,"six",jj,True)
                    if base:
                        yield compare(folder.name,base+2,folder.name,2)
                elif a["cases"][base]["scene"]=="S6":
                    yield compare(folder.name,base+2,read(ROOT/"S5_pass.json")["tag"],2)


def authority(tag,i,o,d):
    grants={}
    cur=0
    for k,row in enumerate(o):
        u=d["wire"][k]
        if row["phase"]=="brake":
            assert not u.any()
        if u.any() and row["phase"]!="forward":
            g=grants[row["task"]]
            assert g["role"]==row["phase"] and g["first"]<=k<=g["end"]
            assert cur==row["task"]
            if row["issued"]!=k-1:
                # R1 emits the current navigation packet on the endpoint,
                # without a new lateral component or learned proposal.
                assert k==len(o)-1 and row["done"]=="end_of_route" and row["phase"]=="final"
                assert row["issued"]==-1 and row["src"]=="B1" and not row["active"]
                assert np.ptp(u)==0 and u[0]>0
                g["B1_terminal_tick"]=k
            assert g["direction"]=="signed" or (np.all(u>=0) if g["direction"]=="positive" else np.all(u<=0))
            if g["first_nonzero"] is None:
                g["first_nonzero"]=k
            g["last_nonzero"]=k
            g["count"]+=1
        for evt in row["events"]:
            if evt["event"]=="grant":
                g=evt["grant"].copy()
                assert g["parent"]==cur and g["vehicle"]==str(i) and g["first"]==k+1
                if cur:
                    grants[cur]["child_issue"]=k
                cur=g["task"]
                assert cur not in grants
                g.update(tag=tag,slot=i,first_nonzero=None,last_nonzero=None,count=0,child_issue=None,
                         B1_terminal_tick=None)
                grants[cur]=g
            if evt["event"]=="notice_ack":
                assert evt["effect"]==k+1 and not d["wire"][k+1].any()
                assert o[k+1]["src"]=="Y_STOP_ACK"
    for g in grants.values():
        if g["role"]=="stage" and g["last_nonzero"] is not None:
            end=g["child_issue"]+1 if g["child_issue"] is not None else len(o)
            g["stage_park"]=parking(d,g["last_nonzero"]+1,end)
    return list(grants.values())


def audit():
    grants=[]
    support=[]
    for f in batches():
        if not read(f/"exit.json")["ok"]:
            continue
        stage=read(f/"launch.json")["stage"]
        for i,c,o,d in verified(f.name):
            if stage in ("task","regression","formal"):
                grants.extend(authority(f.name,i,o,d))
            x=d["raw"]
            mask=(x[:,19:23]<=.01).all(axis=1)
            start,end=np.where(np.diff(np.r_[0,mask,0]))[0].reshape(-1,2).T
            for a,b in zip(start,end):
                if b-a<20:
                    continue
                pos=pose(x[a:a+1])
                support.append(dict(batch=f.name,slot=i,name=c["name"],phase=o[a//100]["phase"],
                    first_s=(a+1)*DT,last_s=b*DT,gap_ms=(b-a)*.5,s=pos[0][0],y=pos[1][0],
                    front_left_s=x[a,3],front_right_s=x[a,4],rear_left_s=x[a,5],rear_right_s=x[a,6]))
    for name,rows in (("tickets",grants),("severe_intervals",support),("prefix",list(compare_all()))):
        write_table(PACK/(name+".csv"),[{k:v if v is not None else "NA" for k,v in r.items()} for r in rows])


if __name__=="__main__":
    audit()
