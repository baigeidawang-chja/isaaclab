"""Independent endpoint/patch geometry analysis. Never used as actor input."""
import numpy as np
import pandas as pd
from run_cobra_settled import read
from analyze_cobra_risk import DT, TANGENT
from diagnose_cobra_coherent import W, contact

NORMAL=np.array([-.08,0.,1.])/np.hypot(1.,.08)


def support_radius(q,r,h):
    # Finite cylinder of full axial height h. Quaternion is wxyz; local axle +Y.
    q=np.asarray(q,dtype=float)
    q/=np.linalg.norm(q,axis=1,keepdims=True)
    w,x,y,z=q.T
    axis=np.column_stack((2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)))
    c=np.clip(np.abs(axis@NORMAL),0,1)
    return r*np.sqrt(1-c*c)+h*c/2


def inspect(folder,traces,tables):
    detail=read(folder/"detail.json")
    raw=np.load(folder/"detail.npz")
    steps=raw["step"]
    axes=np.array(detail["centers"])
    geometry=[]
    for tile in detail["ground"]:
        ext,world=np.array(tile["extent"]),np.array(tile["world"])
        corners=np.array([[x,y,z,1] for x in ext[:,0] for y in ext[:,1] for z in ext[:,2]])
        pts=(corners@world)[:,:3]
        n=pts@NORMAL
        s=pts@TANGENT
        geometry.append(dict(name=tile["name"],s_start=s.min(),s_end=s.max(),height=n.max(),
                             base=n.min(),top_spread=np.ptp(np.sort(n)[-4:])))
    tables["planes"]=geometry
    indices={field:raw[field] for field in raw.files if field not in ("body","step")}
    body=raw["body"]
    available=detail["valid"]
    capacity=detail["capacity"]
    points=[]
    frames=[]
    if available:
        used=indices["count"].sum((1,2))
    for t in traces:
        contact(t,tables["contacts"],tables["gaps"])
        centers={"D":[59922],"O080":[40952,55595],"O070":[17901]}[t.key.split("-")[0]]
        center=np.asarray(centers)[np.argmin(abs(steps[:,None]-centers),axis=1)]
        take=np.flatnonzero((abs(steps-center)<=1000)&(steps<=len(t.x)))
        for j,wheel in enumerate(W):
            view=detail["ids"][4*t.i+j]
            shape=detail["shapes"][4*t.i+j]
            assert shape["axis"]=="Y" and shape["type"]=="Cylinder"
            np.testing.assert_allclose(shape["local"],np.eye(4),atol=1e-8)
            b=body[:,t.i,j].astype(float)
            s=b[:,:3]@TANGENT
            height=b[:,:3]@NORMAL
            support=support_radius(b[:,3:7].copy(),shape["radius"],shape["height"])
            vn=b[:,7:10]@NORMAL
            np.testing.assert_allclose(s[take],t.x[steps[take]-1,3+j],rtol=0,atol=1e-6)
            for h in take:
                step=steps[h]
                tile=0 if s[h]<.30 else 1 if s[h]<2.30 else 2
                geom=geometry[t.i*3+tile]
                gap=height[h]-support[h]-geom["height"]
                nz=float(t.x[step-1,19+j])
                fz=t.z[step-1,j]
                row=dict(id=t.key,slot=t.i,wheel=wheel,step=step,t=step*DT,
                    relative_ms=(step-center[h])*.5,anchor=center[h],s=s[h],center_height=height[h],
                    floor=geom["height"],nearest_seam_mm=min(abs(s[h]-.30),abs(s[h]-2.30))*1000,
                    gap_mm=gap*1000,v_normal=vn[h],normal_projected_radius=support[h],
                    net_world_z_N=nz,valid=nz>.01,approach_z_N=fz[0],patch_z_N=fz[1],exit_z_N=fz[2],
                    capacity=capacity,contact_offset=shape["physxCollision:contactOffset"],
                    category="unresolved")
                if h<available:
                    count=0
                    impulse=world_z=0.
                    separation=[]
                    for g in range(3):
                        num=int(indices["count"][h,view,g])
                        if not num:
                            continue
                        start=int(indices["start"][h,view,g])
                        assert 0<=start<=start+num<=capacity
                        count+=num
                        for l in range(start,start+num):
                            force=float(indices["force"][h,l,0])
                            n=indices["normal"][h,l]
                            p=indices["xyz"][h,l]
                            sep=float(indices["distance"][h,l,0])
                            impulse+=force*DT
                            world_z+=force*n[2]
                            separation.append(sep)
                            points.append(dict(id=t.key,step=step,t=step*DT,wheel=wheel,index=l,
                                target=geometry[t.i*3+g]["name"],x=p[0],y=p[1],z=p[2],nx=n[0],ny=n[1],nz=n[2],
                                separation_m=sep,normal_force_N=force,impulse_Ns=force*DT))
                    residual=abs(nz-world_z)
                    row.update(total_used=int(used[h]),capacity_reached=used[h]>=capacity,
                        solver_points=count,normal_impulse_Ns=impulse,point_z_N=world_z,
                        min_separation_mm=1000*min(separation) if count else None,residual_z_N=residual)
                    if used[h]>=capacity or residual>1.e-4:
                        row["category"]="record_check"
                    elif nz>.01:
                        row["category"]="supported"
                    elif count:
                        row["category"]="points_low"
                    elif gap>0:
                        row["category"]="geometry_gap_no_point"
                frames.append(row)
    data=pd.DataFrame(frames)
    tables["contexts"]=frames
    tables["focus"]=data[abs(data.relative_ms)<=50]
    tables["zero"]=data[~data.valid]
    tables["points"]=points
    tables["cause"]=data.groupby(["id","wheel","category"],as_index=False).agg(
        samples=("step","size"),start=("t","min"),end=("t","max"),gap_min=("gap_mm","min"),
        gap_max=("gap_mm","max"),min_z=("net_world_z_N","min"),max_z=("net_world_z_N","max"))
    return dict(steps=len(steps),contacts=available,peak_used=int(used.max()) if available else None,
        capacity=capacity,error=detail["backend_error"],losses=int((~data.valid).sum()),
        point_count=len(points),point_max_error=float(data.residual_z_N.max()) if available else None)
