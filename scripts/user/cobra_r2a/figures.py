"""Figures and continuous XY replay, from recorded states only."""
from campaign import *
from measure import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL=["#0b6286","#b04330","#19725b","#674598"]
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,
                     "grid.alpha":.22,"font.family":"DejaVu Sans"})


def save(fig,folder,name):
    fig.savefig(folder/(name+".png"),dpi=165,bbox_inches="tight")
    fig.savefig(folder/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)


def bench(tags,folder):
    fig,axs=plt.subplots(7,len(tags),figsize=(14,13),sharex=True,layout="constrained",squeeze=False)
    for j,tag in enumerate(tags):
        for i,c,o,d in verified(tag):
            x=d["raw"]
            # Arithmetic means only for display, each 50 ms; raw gate remains 0.5 ms.
            delta=pairs(d["wire"])
            _,lat,h=pose(x)
            def sample(a):
                return a.reshape(-1,100).mean(axis=1)
            series=[delta,sample(pairs(x[:,11:15])),sample(pairs(x[:,27:31])),sample(pairs(x[:,35:39])),
                    sample(d["extra"][:,0]),np.rad2deg(h[99::100]),lat[99::100]]
            labels=["T11 R-L (rad/s)","Actual R-L (rad/s)","Request R-L (Nm)",
                    "Submitted R-L (Nm)","Yaw rate (rad/s)","Heading (deg)","Cross-track (m)"]
            for m,(values,label) in enumerate(zip(series,labels)):
                ax=axs[m,j]
                ax.plot((np.arange(len(o))+1)*.05,values,lw=1.2,color=COL[i],
                        label=f"{c['v']:.2f} / {c['w']:+.2f}")
                if not j:
                    ax.set_ylabel(label)
        for ax in axs[:,j]:
            for a,b in ((4,15),(16,27)):
                ax.axvspan(a,b,color="#354968",alpha=.055)
            ax.set_xlim(0,35)
        axs[-1,j].set_xlabel("Mission time (s)")
        axs[0,j].set_title(tag.upper()+"   |   4 independent slots")
    fig.suptitle("Loaded reversal on 8% dry grade   |   right minus left means   |   50 ms display    |    "+ID)
    axs[0,-1].legend(loc="upper left",bbox_to_anchor=(1.,1.),title="m/s / rad/s")
    save(fig,folder,"loaded")


def lane(tag,folder):
    fig,axes=plt.subplots(4,1,figsize=(12,9),layout="constrained")
    for i,c,o,d in verified(tag):
        x=d["raw"]
        s,y,h=pose(x)
        t=(np.arange(len(x))+1)*DT
        for j,(a,b) in enumerate([(s,y),(t,np.rad2deg(h)),(t,x[:,7:10]@AXIS),(t,x[:,1])]):
            axes[j].plot(a[::20],b[::20],lw=1.2,label=c["name"],color=COL[i%4])
        for e in inspect_path(o,d):
            axes[0].scatter(e["s"],e["y"],s=13,color=COL[i%4])
    for level in [-.32,0.,.32]:
        axes[0].axhspan(level-.05,level+.05,color="grey",alpha=.13)
    for v in [2.85,5.60]:
        axes[0].axvline(v,color="k",lw=.9,ls=":")
    for j,y in enumerate(["Lateral (m)","Heading (deg)","Progress (m/s)","Lateral (m)"]):
        axes[j].set(xlabel="Along ramp (m)" if not j else "Time (s)",ylabel=y)
    axes[0].legend(loc="upper left",bbox_to_anchor=(1,1))
    fig.suptitle(ID+"   |   "+tag+"   |   bilateral commissioning, 8% dry   |   dots: phase boundaries")
    save(fig,folder,tag+"_lanes")


def replay(tag,i,folder):
    """Trajectory reconstruction; one recorded episode, every control tick."""
    from PIL import Image, ImageDraw, ImageFont
    o,d=load_slot(ROOT/tag,i)
    c=read(ROOT/tag/"launch.json")["cases"][i]
    x=d["raw"]
    s,y,h=pose(x)
    step=np.arange(99,len(x),100)
    raw_path=list(zip(s[step],y[step]))
    xmin,xmax=min(-.3,s.min()-.23),max(1.,s.max()+.23)
    half=max(.57,max(abs(y))+.25)
    scale=min(1170/(xmax-xmin),445/(2*half))
    def uv(a,b):
        return int(640+(a-.5*(xmin+xmax))*scale),int(305-b*scale)
    def line(p,q,color="#bccfd9",width=1):
        draw.line([uv(*p),uv(*q)],fill=color,width=width)
    font=ImageFont.truetype("DejaVuSans.ttf",20)
    big=ImageFont.truetype("DejaVuSans.ttf",24)
    bg=Image.new("RGB",(1280,720),"#f7f9fa")
    draw=ImageDraw.Draw(bg)
    draw.text((30,20),ID+"   /   "+tag+"  "+c["name"]+"   /   trajectory replay 2x",font=big,fill="#17212c")
    for a in np.arange(np.ceil(xmin*2),xmax*2)/2:
        line((a,-half),(a,half))
        draw.text(uv(a,-half),f"{a:g}",anchor="mt",font=font,fill="#354557")
    for b in [-.32,0.,.32]:
        line((xmin,b),(xmax,b),"#69909f" if not b else "#b6cac1",2)
    if c["scene"] in ("S5","S6"):
        from cobra_flex.flow4h_r1.plan import surface
        for name,a,b,left,right,material in surface(c["scene"]):
            if material=="O070":
                draw.rectangle([uv(a,min(half,right)),uv(b,max(-half,left))],fill="#f3ddcf")
    draw.text((30,573),"Along grade (m)   |   tracks: 0 / +/- 0.32 m   |   orange: offline only   |   red: recorded risk",font=font,fill="#354557")
    proc=subprocess.Popen(["/usr/bin/ffmpeg","-v","error","-nostdin","-f","rawvideo","-pix_fmt","rgb24",
        "-s","1280x720","-r","40","-i","-","-an","-c:v","libx264","-preset","fast","-threads","2",
        "-crf","19","-pix_fmt","yuv420p","-movflags","+faststart","-n",str(folder/(tag+"_replay.mp4"))],
        stdin=subprocess.PIPE,env={k:v for k,v in os.environ.items() if k!="LD_LIBRARY_PATH"})
    trail=[]
    for k,row in enumerate(o):
        f=bg.copy()
        draw=ImageDraw.Draw(f)
        j=step[k]
        a,b=raw_path[k]
        if row.get("mark"):
            trail.extend(row["mark"]["front"])
        for z in trail:
            draw.circle(uv(*z),3,fill="#b5362a")
        if k:
            draw.line([uv(*z) for z in raw_path[:k+1]],fill="#215574",width=3)
        cs,sn=np.cos(h[j]),np.sin(h[j])
        draw.polygon([uv(a+cs*dx-sn*dy,b+sn*dx+cs*dy) for dx,dy in
                      [(.13,.1),(.13,-.1),(-.13,-.1),(-.13,.1)]],fill="#406f78")
        line((a,b),(a+.14*cs,b+.14*sn),"white",4)
        for w in range(4):
            draw.circle(uv(x[j,3+w],d["extra"][j,1+w]),5,fill="#15243a" if x[j,19+w]>.01 else "#fbba4c")
        draw.text((30,610),f't={(k+1)*.05:.2f}s   {row["phase"]}   s={a:.3f} m    y={b:.3f} m    heading={np.rad2deg(h[j]):.2f} deg',font=big,fill="#142939")
        draw.text((30,654),"Sent FL FR RL RR (rad/s)  "+"  ".join(f"{v:+.2f}" for v in d["wire"][k])+
                  f'    |   yaw {d["extra"][j,0]:+.3f} rad/s    '+row["done"],font=font,fill="#142939")
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("video encoding failed")


def mission(tag,folder):
    from cobra_flex.flow4h_r1.plan import surface
    launch=read(ROOT/tag/"launch.json")
    cases=launch["cases"]
    fig,axes=plt.subplots(len(cases),2,figsize=(14,len(cases)*2.7),
                          layout="constrained",width_ratios=[1.65,1])
    output=[]
    for i,c,o,d in verified(tag):
        x=d["raw"]
        aux=d["extra"]
        s,y,h=pose(x)
        t=(np.arange(len(o))+1)*.05
        ax,detail=axes[i]
        for tile,lo,hi,left,right,mat in surface(c["scene"]):
            if mat=="O070":
                ax.fill_between([lo,hi],left,right,color="#f2ccaa",lw=0,alpha=.7)
        for j,label in enumerate(["FL","FR","RL","RR"]):
            ax.plot(x[::20,3+j],aux[::20,1+j],lw=.85,color=COL[j],label=label)
        ax.plot(s[::20],y[::20],color="#20262a",lw=.8,ls=":",label="body")
        ax.axvline(c["goal"],color="#405761",ls="--",lw=.85)
        ax.set_ylim(-max(.58,abs(y).max()+.14),max(.58,abs(y).max()+.14))
        ax.set_title(c["name"]+"   /   "+o[-1]["done"]+"   /   ground: offline only",fontsize=10)
        ax.set(xlabel="Along grade (m)",ylabel="Cross-track (m)")
        if i==0:
            ax.legend(ncol=5,fontsize=7,loc="upper left")
        marks=[v["mark"] for v in o if v.get("mark")]
        if marks:
            for q in marks:
                a,b=np.array(q["front"]).T
                detail.scatter(a,b,s=19 if q["evidence"]=="STOP" else 11,
                               c="#b52c22" if q["evidence"]=="STOP" else "#d1790d")
                if q["estimate"] is not None:
                    detail.scatter([q["estimate"]]*2,b,marker="|",c="#205586")
            detail.set(title="Recorded risk only: red = STOP, blue = estimate",
                       xlabel="Along grade (m)",ylabel="Front footprints (m)")
        else:
            detail.set(title="No online marks",xlabel="Time (s)",ylabel="Along grade (m)")
            detail.plot(t,s[99::100],color=COL[0])
        for k,v in enumerate(o):
            j=k*100+99
            p=dict(name=c["name"],k=k,time_s=t[k],phase=v["phase"],s=s[j],y=y[j],psi_rad=h[j])
            for w,key in enumerate(["FL","FR","RL","RR"]):
                p.update({key+"_s":x[j,3+w],key+"_y":aux[j,1+w],key+"_sent":d["wire"][k,w]})
            output.append(p)
    fig.suptitle(f"{ID}   /   {tag}   /   V2, 8% grade   /   isolated simulation")
    save(fig,folder,tag+"_tracks")
    write_table(folder/(tag+"_50ms.csv"),output)


def timeline(tag,i,folder):
    """One vehicle, uncut. Compare full control intervals, not isolated poses."""
    o,d=load_slot(ROOT/tag,i)
    case=read(ROOT/tag/"launch.json")["cases"][i]
    x=d["raw"]
    s,y,h=pose(x[99::100])
    t=np.arange(len(o))*.05
    v=(s-np.array([r["p"][0] for r in o]))/.05
    f,axes=plt.subplots(6,1,figsize=(14,10),sharex=True,layout="constrained")
    for j,(phase,a,b) in enumerate(blocks(o)):
        for ax in axes:
            if j%2==0:
                ax.axvspan(.05*a,.05*b,color=COL[0],alpha=.06)
            ax.axvline(.05*a,color="#6a7480",lw=.5)
        axes[0].text(.025*(a+b),1.04,phase,transform=axes[0].get_xaxis_transform(),
                     ha="left",rotation=55,fontsize=8)
    panels=[
        ("Along grade (m)",[(s,"body")]),
        ("Lateral (m)",[(y,"body"),([r["ref_y"] for r in o],"local ref")]),
        ("Heading (deg)",[(np.rad2deg(h),"body"),(np.rad2deg([r["ref_psi"] for r in o]),"local ref")]),
        ("Progress (m/s)",[(v,"along grade"),([r["original"] for r in o],"original"),([r["ref"] for r in o],"local ref")]),
        ("R-L (rad/s)",[(pairs(d["wire"]),"T11"),(pairs(x[:,11:15]).reshape(-1,100).mean(1),"actual mean")]),
        ("Torque R-L (Nm)",[(pairs(x[:,35:39]).reshape(-1,100).mean(1),"submitted mean")])]
    for j,(label,curves) in enumerate(panels):
        ax=axes[j]
        for z,(values,name) in enumerate(curves):
            ax.step(t,values,where="post",color=COL[z],label=name,lw=1 if z==0 else .85,
                    ls=["-","--",":"][z])
        ax.set(xlim=(0,len(o)*.05),ylabel=label)
        ax.legend(loc="upper left",bbox_to_anchor=(1.,1.))
    for e in read(ROOT/tag/"analysis.json")[i]["events"]:
        if e["event"]=="notice_ack":
            axes[0].scatter(.05*e["effect"],o[e["effect"]]["p"][0],c=COL[1],s=26)
    axes[0].axhline(case["goal"],c="gray",ls=":",lw=.9)
    axes[-1].set_xlabel("Interval start (s)   |   50 ms intervals, positions at end   |   red dots: STOP sent")
    f.suptitle(f"{ID}   /   {tag}   /   {case['name']}   /   {case['offset']*1000:+.2f} mm   /   V2, 8%")
    save(f,folder,tag+"_"+case["scene"]+"_timeline")


def wrong_side(tag,i,folder):
    o,d=load_slot(ROOT/tag,i)
    from evidence import side_stop
    proof=list(side_stop(tag,i,o,d))
    if not proof:
        return
    x=d["raw"]
    s,_,h=pose(x)
    t0=proof[0]["send_s"]
    k0=round(t0/DT)-1
    subset=slice(k0-3000,None)
    time=(1+np.arange(len(x))[subset])*DT-t0
    dx=1000*(s[subset]-s[k0])
    dw=1000*(x[subset,5]-x[k0,5])
    layout=read(ROOT/tag/"filters.json")["layouts"][i]
    risk=[j for j,r in enumerate(layout) if r[-1]=="O070"]
    entry=min(layout[j][1] for j in risk)
    f,ax=plt.subplots(4,1,figsize=(11,8),sharex=True,layout="constrained")
    ax[0].plot(time,np.rad2deg(h[subset]),color=COL[0],label="signed heading")
    ax[0].axhspan(-5,5,alpha=.12,color=COL[2])
    ax[1].plot(time,dx,color=COL[0],label="body")
    ax[1].plot(time,dw-dx,color=COL[2],label="RL relative to body")
    ax[1].plot(time,dw,color=COL[1],label="RL total")
    for j,name in enumerate(["RL","RR"]):
        ax[2].plot(time,1000*(entry-x[subset,5+j]),color=COL[1-j],label=name)
        force=d["tiles"][subset,2+j,:][:,risk].sum(axis=1)
        ax[3].plot(time,force,color=COL[1-j],label=name,lw=.7)
    ax[2].axhline(0,c="black",ls=":",lw=1)
    stop=read(ROOT/tag/"analysis.json")[i]["stops"][1]["first"]["confirmed"]
    for b,label in zip(ax,["Heading (deg)","Travel (mm)","Entry margin (mm)","Risk tile Z (N)"]):
        b.axvline(0,c="black",lw=.85)
        if stop is not None:
            b.axvline(stop-t0,c="black",lw=.85,ls="--")
        b.legend(loc="upper left",bbox_to_anchor=(1,1))
        b.set(xlim=(time[0],time[-1]),ylabel=label)
    ax[-1].set_xlabel(f"Time since second zero packet at {t0:.2f} s (s)   |   dashed: first body confirmation if reached")
    f.suptitle(f"{ID}   /   {tag} S6    |   Left-side trial, raw 0.5 ms endpoints")
    save(f,folder,tag+"_second_stop")


def shift_comparison(folder):
    """Match by the first tick of the change ticket, not by world position."""
    fig,axes=plt.subplots(4,1,figsize=(11,8),sharex=True,layout="constrained")
    rows=[]
    for j,tag in enumerate(("demo","s5trim_full")):
        o,d=load_slot(ROOT/tag,2)
        start=next(k for r,k,_ in blocks(o) if r=="change")
        if j==0:
            last=next(k for k,row in enumerate(o) if any(e["event"]=="safety_cancel" for e in row["events"]))
            n=last-start
            count=o[last]["arc_guard"]
        r=o[start:start+n+1]
        p=np.array([v["p"] for v in r])
        psi=np.array([v["ref_psi"] for v in r[:-1]])
        v=np.diff(p,axis=0)/.05
        projected=v[:,0]*np.cos(psi)+v[:,1]*np.sin(psi)
        x=d["raw"][start*100:(start+n)*100].reshape(n,100,43)
        sat=(abs(x[:,:,28]-x[:,:,32])>1e-6).mean(1)
        load=(x[:,:,19]>.01).mean(1)
        t=(np.arange(n)+1)*.05
        counter=[v["arc_guard"] for v in r[1:]]
        for k in range(n):
            rows.append(dict(tag=tag,decision_k=start+k+1,elapsed_s=t[k],
                in_trigger_window=k>=n-count,along=v[k,0],projected=projected[k],FR_clipped=sat[k],
                FL_supported=load[k],off_counter=counter[k]))
        for i,z in enumerate((projected,sat,load,counter)):
            axes[i].plot(t,z,color=COL[1-j],lw=1.3,label=tag)
    for a,name in zip(axes,("Path speed (m/s)","FR clipped fraction","FL load fraction","Guard (ticks)")):
        a.set(xlim=(0,t[-1]+.05),ylabel=name)
        a.axvspan((n-count)*.05,n*.05,color="#bb6338",alpha=.11)
        a.legend(loc="upper left",bbox_to_anchor=(1,1))
    axes[0].axhline(.07,color="black",ls=":")
    axes[3].axhline(40,color="black",ls=":")
    axes[-1].set_xlabel("Time since change authority became effective (s); shaded = final 41 intervals")
    fig.suptitle(ID+"   /   S5   /   0 mm development vs +11.30 mm demonstration   /   50 ms bins")
    save(fig,folder,"shift_diagnosis")
    write_table(folder/"shift_diagnosis.csv",rows)
