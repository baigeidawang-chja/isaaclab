"""Read-only wheel allocation/propulsion decomposition, including cancelled maneuvers."""
from measure import *


def arcs(tags,out):
    records=[]
    summary=[]
    for tag in tags:
        root=ROOT/tag
        cfg=read(root/"launch.json")
        for i,c in enumerate(cfg["cases"]):
            if not (c["side"] or c["method"] in ("left","right")):
                continue
            o,d=load_slot(root,i)
            for phase,a,b in blocks(o):
                if phase not in ("change","return","center"):
                    continue
                cut=next((j for j in range(a,b) if o[j].get("arc_guard",0)>40),None)
                j=b if cut is None else cut+1
                rows=o[a:j]
                raw=d["raw"][100*a:100*j].reshape(-1,100,43)
                p=np.asarray([r["p"] for r in rows])
                ang=np.array([r["ref_psi"] for r in rows])
                ds=raw[:,-1,:3].astype(float)@AXIS-p[:,0]
                dy=raw[:,-1,1]-p[:,1]
                u=(ds*np.cos(ang)+dy*np.sin(ang))/.05
                wire=d["wire"][a:j]
                v=np.array([r["ref"] for r in rows])
                err=abs(u-v)>np.maximum(.03,.25*v)
                outside=err|(abs(p[:,1]-[r["ref_y"] for r in rows])>.05)|(abs(p[:,2]-ang)>np.deg2rad(5))
                head=dict(tag=tag,slot=i,model=c.get("checkpoint"),phase=phase,case=c["name"],task=rows[0]["task"])
                signal=[]
                for n,r in enumerate(rows):
                    x=raw[n]
                    one=dict(**head,k=r["k"],t_s=.05*r["k"],ref_m_s=v[n],common_proposed_m_s=r["nav"],
                         yaw_command=r["yaw"],common_add_m_s=r.get("reserve",0.),
                         wire_rad_s=wire[n].mean(),right_minus_left_rad_s=pairs(wire[n:n+1])[0],
                         tangent_m_s=u[n],uphill_m_s=ds[n]/.05,heading_error_deg=np.rad2deg(p[n,2]-ang[n]),
                         y_error_m=p[n,1]-r["ref_y"],union_bad=outside[n],speed_bad=err[n],
                         arc_guard=r.get("arc_guard"),s_m=p[n,0],y_m=p[n,1])
                    for z,w in enumerate(("FL","FR","RL","RR")):
                        one[w+"_cmd_rad_s"]=wire[n,z]
                        one[w+"_speed_rad_s"]=x[:,11+z].mean()
                        one[w+"_tau_Nm"]=x[:,31+z].mean()
                        one[w+"_limited"]=(abs(x[:,27+z]-x[:,31+z])>1e-6).mean()
                        one[w+"_load"]=(x[:,19+z]>.01).mean()
                    signal.append(one)
                records+=signal
                runs=hold_runs(outside)
                lo,hi,_=max(runs,key=lambda t:t[1]-t[0],default=(0,len(rows),None))
                if cut is not None:
                    lo,hi=max(0,len(rows)-41),len(rows)
                summary.append(dict(**head,cut_tick=cut,ticks=j-a,longest_union_s=longest(outside)*.05,
                      max_guard=max(r.get("arc_guard",0) for r in rows),
                      window_from=a+lo,window_to=a+hi-1,speed_bad=err[lo:hi].sum(),
                      v_low=u[lo:hi].min(),v_mean=u[lo:hi].mean(),
                      heading_max_deg=np.rad2deg(abs(p[lo:hi,2]-ang[lo:hi]).max()),
                      **{k:np.mean([v[k] for v in signal[lo:hi]]) for k in signal[0] if k.startswith(
                          ("FL","FR","RL","RR","common","wire","right_minus_left"))}))
    out.mkdir(exist_ok=False)
    write_table(out/"arcs.csv",summary)
    write_table(out/"trace.csv",records)
    for q in summary[:10]:
        print(q["tag"],q["case"],q["phase"],q["max_guard"],q["speed_bad"],round(q["v_mean"],4))


if __name__=="__main__":
    arcs(sys.argv[2:],PACK/sys.argv[1])
