"""Regenerate the four R1 evidence panels from logged endpoints; never from a synthetic route."""
import csv
import os
import subprocess

import numpy as np
from run_cobra_4hfast_r1 import ROOT, PACK, ID, disk, read, store, checked
from analyze_cobra_4hfast import AXIS, TICK, load_slot, read_radius
from review_cobra_4hfast_r1 import assess
from export_cobra_4hfast import write_table
from plot_cobra_4hfast import plt, Line2D, Rectangle, TEAL, RED, BLACK, OCHRE, BLUE, GRAY, VIOLET


def canvas(name, titles, labels, title, height=8):
    f, axes = plt.subplots(len(labels), len(titles), figsize=(13, height), squeeze=False, sharex="col")
    f.suptitle(title, fontsize=15, weight="bold", y=.98)
    for i, col in enumerate(axes.T):
        col[0].set_title(titles[i], fontsize=11)
        for j, ax in enumerate(col):
            if i == 0:
                ax.set_ylabel(labels[j])
            ax.grid(alpha=.2)
            ax.set_axisbelow(True)
        col[-1].set_xlabel("Simulation time (s)")
    f.subplots_adjust(top=.87, bottom=.11, left=.085, right=.98, hspace=.18, wspace=.21)
    return f, axes


def save(dest, f, title, note):
    f.text(.015, .013, ID+"   |   "+note, fontsize=9, color=GRAY)
    for ext in (".pdf",".png"):
        p=dest/(title+ext)
        if p.exists():
            raise FileExistsError(p)
        f.savefig(p,dpi=210)
    plt.close(f)


def turns(dest):
    f, axs = canvas("turn",["8% split D  /  arcs", "8% split D  /  counterrotation", "0% split D  /  arcs"],
                    ["R - L (rad/s)", "Limited (%)", "Yaw (deg/s)", "Heading (deg)", "Lateral (mm)"],
                    "01   |   A signed wheel command is not body rotation", 10)
    table=[]
    for i,(batch, slots) in enumerate([("pilot",(0,1)),("pilot",(2,3)),("flat",(0,1))]):
        path, manifest=checked(batch)
        for slot,color in zip(slots,(TEAL,OCHRE)):
            rows,d=load_slot(path,slot)
            x=d["raw"].reshape(len(rows),100,-1)
            diff=lambda z: z[...,1::2].mean(-1)-z[...,::2].mean(-1)
            delta=diff(x[:,:,11:15]).mean(1)
            wire=diff(d["wire"])
            command=np.array([0.]+[q["request_delta"] for q in rows[:-1]])
            sat=(abs(x[:,:,27:31]-x[:,:,31:35])>1e-6).mean((1,2))*100
            yaw=np.rad2deg(d["extra"][:,0].reshape(-1,100).mean(1))
            angle=np.rad2deg(x[:,-1,10]-x[79,-1,10])
            y=1e3*(x[:,-1,1]-x[79,-1,1])
            t=(np.arange(len(x))+1)*TICK
            for j,z in enumerate((delta,sat,yaw,angle,y)):
                ax=axs[j,i]
                ax.plot(t,z,c=color,lw=1.3)
                ax.axvspan(4,10,color="#d4e1e9",alpha=.20)
                ax.set_xlim(3,11)
            axs[0,i].step(t, wire,where="pre",color=color,ls="--",lw=1)
            for k in range(len(t)):
                table.append(dict(tag=batch,slot=slot,method=manifest["cases"][slot]["method"],t=t[k],
                    requested=command[k],sent=wire[k],actual=delta[k],sat_pct=sat[k],yaw_deg_s=yaw[k],
                    heading_delta_deg=angle[k],y_delta_mm=y[k]))
    f.legend(handles=[Line2D([],[],c=c,ls=s,label=l) for c,s,l in
        [(TEAL,"-","Left"),(OCHRE,"-","Right"),(GRAY,"--","Sent wheel difference"),(GRAY,"-","Measured")]],
        loc="upper center",ncol=4,bbox_to_anchor=(.5,.952),frameon=False)
    write_table(dest/"turn_curves.csv",table)
    save(dest,f,"01_turn","Mean in 50 ms bins; pose relative to 4 s. Grey: command interval. No qualified shift or return.")


def retreat_plot(dest, cars, batch):
    f, axs=canvas("stop", ["S4   /   longitudinal only","S5   /   permit requested"],
                  ["Rear margin (mm)","Front clearance (mm)","FL sent (rad/s)","Uphill (m/s)"],
                  "02   |   Autonomous brake, M3 and a separately authorized positioning task",9)
    for i,s in enumerate(("S4","S5")):
        c, rows, d = cars[s+"_R1"]
        x=d["raw"][99::100]
        t=np.arange(1,len(rows)+1)*TICK
        stop=assess(c, rows,d)["stops"][0]
        z=([(.3-u[5:7].max())*1000 for u in x],(.3-x[:,3:5].max(1))*1000,
           d["wire"][:,0],x[:,7:10]@AXIS)
        for j,values in enumerate(z):
            ax=axs[j,i]
            ax.plot(t,values,color=BLUE,lw=1.4)
            ax.axhline(0,lw=.8,c=BLACK)
            for a,b,color in (("first_reverse","m3_stop_s",OCHRE),("supplement_start","extra_zero",TEAL)):
                if stop[a] is not None:
                    ax.axvspan(stop[a],stop[b],color=color,alpha=.18)
            ax.axvline(stop["a"]*.05,ls=":",color=RED)
            ax.set_xlim(5,t[-1]+.15)
    f.legend(handles=[Rectangle((0,0),1,1,fc=col,alpha=.4,label=name) for col,name in
              ((OCHRE,"M3 negative packets"),(TEAL,"Position supplement"))]+[
              Line2D([],[],ls=":",color=RED,label="First STOP packet")],
              loc="upper center",ncol=3,bbox_to_anchor=(.5,.95),frameon=False)
    save(dest,f,"02_retreat",batch+" | +11.30 mm | 50 ms endpoints for display only. Positive clearance upstream; audit at 0.5 ms.")


def risks(dest):
    with (ROOT/"decision"/"development_curves.csv").open() as f:
        curves=list(csv.DictReader(f))
    f,axs=canvas("learn",["S3   /   B1","S4   /   B1","Independent test: trajectories"],
                 ["Onset score","Tracking violation score"],"03   |   Shadow decisions under uninterrupted forward demand",6)
    for col,s in enumerate(("S3_B1","S4_B1")):
        car=[r for r in curves if r["name"]==s]
        t=np.array([float(r["t"]) for r in car])
        for j,(key,label) in enumerate((("warning","label_progress"),("executable","label_tracking"))):
            ax=axs[j,col]
            for kind,color in zip(("MLP","GRU","GRU_no_ref"),(BLUE,TEAL,VIOLET)):
                y=np.array([float(r[kind+"_"+key]) for r in car])
                ax.plot(t,y if j==0 else 1-y, lw=1.4,color=color)
            ax.fill_between(t,0,1,where=[r[label]=="1" for r in car],color=OCHRE,alpha=.13)
            if car[0]["y_request"]!="NA":
                ax.axvline(.05*int(car[0]["y_request"]),ls="--",color=RED)
            ax.set(xlim=(5,10.5),ylim=(-.04,1.04))
    test=read(ROOT/"fit"/"test.json")
    for j,head in enumerate(("onset","violation")):
        ax=axs[j,2]
        values=[q for q in test if q["head"]==head]
        groups=np.arange(3)
        for dx,field,c in ((-.17,"negative_FP",OCHRE),(.17,"missed",RED)):
            bars=ax.bar(groups+dx,[q[field] for q in values],.32,color=c)
            ax.bar_label(bars)
        ax.set_xticks(groups,["MLP","GRU","No ref"])
        ax.set_xlim(-.6,2.6)
        ax.set_ylim(0,27)
        ax.set_xlabel("False alerts / 24   |   misses / 6")
        ax.tick_params(labelbottom=True)
    f.legend(handles=[Line2D([],[],color=c,label=n,ls=l) for c,n,l in
             [(BLUE,"MLP","-"),(TEAL,"GRU","-"),(VIOLET,"GRU no ref","-"),(RED,"Paired Y STOP","--")]]+
             [Rectangle((0,0),1,1,color=OCHRE,alpha=.3,label="Valid positive label")],
             loc="upper center",ncol=5,bbox_to_anchor=(.5,.94),frameon=False)
    f.subplots_adjust(top=.81,bottom=.16,hspace=.32)
    save(dest,f,"03_prediction","0 mm B1 development trajectories; 3 test offsets x 5 surfaces x 2 speeds. Scores are not calibrated probabilities.")


def maps(dest,cars):
    f,axs=plt.subplots(2,2,figsize=(13,7.6))
    f.suptitle("04   |   Same corridor, mirrored surface. What was actually explored?",fontsize=15,weight="bold")
    for j,s in enumerate(("S5","S6")):
        c,rows,d=cars[s+"_R1"]
        left,right=axs[j]
        for ax in (left,right):
            ax.grid(alpha=.2)
            ax.axhline(0,c=BLACK,lw=.75)
            ax.set_xlabel("Along grade (m)")
            ax.set_ylabel("Lateral (m)")
        left.set_title(s+"   /   offline material + measured tracks")
        right.set_title(s+"   /   footprints known to the vehicle")
        left.add_patch(Rectangle((.30,-2. if s=="S5" else -.14),2.,2.14,color="#f8dfce"))
        for y in (-.32,.32):
            left.axhline(y,c=VIOLET,ls=":",lw=1.5)
        for m,col in (("B1",BLUE),("R1",TEAL)):
            _,_,v=cars[s+"_"+m]
            x=v["raw"]
            left.plot(x[:,:3]@AXIS,x[:,1],color=col,lw=2)
            if m=="R1":
                for i in range(4):
                    right.plot(x[:,3+i],v["extra"][:,1+i],c=GRAY,lw=1.4)
                    left.plot(x[:,3+i],v["extra"][:,1+i],c=GRAY,lw=1.,alpha=.85)
                right.plot(x[:,:3]@AXIS,x[:,1],color=col,lw=2)
        for r in rows:
            mark=r.get("mark")
            if not mark:
                continue
            for a,b in mark["front"]:
                right.plot(a,b,marker="o",color=RED,ms=4.)
                if mark["estimate"] is not None:
                    right.plot(mark["estimate"],b,marker="x",color=OCHRE,ms=6.)
        left.set(xlim=(-.15,5.9),ylim=(-.46,.46))
        left.axvline(5.60,c=BLACK,lw=.9)
        right.set(xlim=(-.16,.60),ylim=(-.16,.16))
        right.text(.03,.87,"Both candidates blocked   /   no side trial",transform=right.transAxes)
        left.text(.04,.06,"Dotted: untried candidate centerlines",transform=left.transAxes)
    f.subplots_adjust(top=.84,bottom=.11,wspace=.21,hspace=.40,left=.08,right=.98)
    f.legend(handles=[Line2D([],[],color=c,label=n,marker=m) for c,n,m in [
             (TEAL,"R1 COM",""),(BLUE,"B1 COM",""),(GRAY,"Wheels",""),(RED,"Visible front footprint","o"),
             (OCHRE,"Estimated entry","x")]],loc="upper center",ncol=5,bbox_to_anchor=(.5,.942),frameon=False)
    save(dest,f,"04_risk_map","+11.30 mm | Background left: offline O070 only. Right: observed footprints do not establish full width.")


def movie(tag,slot,dest):
    from PIL import Image, ImageDraw, ImageFont
    f,cfg=checked(tag)
    rows,d=load_slot(f,slot)
    a=assess(cfg["cases"][slot],rows,d)
    name=cfg["cases"][slot]["name"]
    assert name.startswith(("S4","S5")) and a["stops"]
    stop=a["stops"][0]
    x=d["raw"]
    p=x[99::100,:3].astype(float)@AXIS
    l=x[99::100,1]
    v=(p-np.array([row["p"][0] for row in rows]))/.05
    frames=len(rows)
    output=ROOT/f"{tag}_{name}.mp4"
    assert not output.exists()
    disk(80<<20)
    cmd=["/usr/bin/ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1280x720","-r","20",
          "-i","-","-vf","format=yuv420p","-c:v","libx264","-threads","2","-crf","17","-movflags","+faststart",str(output)]
    video=subprocess.Popen(cmd,stdin=subprocess.PIPE,env={k:v for k,v in os.environ.items() if k!="LD_LIBRARY_PATH"})
    latin="/usr/share/fonts/truetype/dejavu/DejaVuSans"
    fonts=[ImageFont.truetype(latin+s+".ttf",size) for s,size in [("",15),("",18),("-Bold",20),("-Bold",29)]]
    def at(s,y):
        return (round(270+s*900),round(302-y*900))
    def speed(i,z):
        return (round(60+(i+1)*1160/frames),round(612-z*380))
    base=Image.new("RGB",(1280,720),"#fafbfc")
    g=ImageDraw.Draw(base)
    def text(draw,px,py,z,font=1,col=BLACK):
        draw.text((px,py),str(z),font=fonts[font],fill=col)
    text(g,42,22,"Cobra Flex   /   "+name+"   /   "+("protection and retreat" if stop["first_reverse"] else "protection and hold loss"),3)
    text(g,44,69,"Isaac Sim telemetry replay     |     20 Hz post-step poses     |     1x     |     offline map, not a camera view",1,GRAY)
    g.rectangle((44,117,826,469),fill="#e9eef0")
    g.rectangle((540,117 if name.startswith("S4") else 176,826,469),fill="#f8dfce")
    g.line((540,117,540,469),fill=OCHRE,width=2)
    text(g,57,124,"8% uphill   /   dry",1)
    text(g,548,182,"O070   /   entry at 0.30 m",1,OCHRE)
    for j in range(-2,7):
        h=at(j/10,0)[0]
        g.line((h,449,h,461),fill=GRAY)
        text(g,h-15,468,f"{j/10:.1f}",0,GRAY)
    text(g,824,470,"m",0,GRAY)
    g.line((44,302,826,302),fill="#9ba9ba")
    text(g,55,500,"Signed speed (m/s)      Original",0,GRAY)
    text(g,314,500,"Sent FL x R",0,BLUE)
    text(g,473,500,"COM progress",0,TEAL)
    for value in [-.1,0.,.1,.2]:
        y=speed(0,value)[1]
        g.line((60,y,1220,y),fill="#d5dadc")
        text(g,7,y-10,f"{value:.1f}",0)
    text(g,56,675,ID+"   /   "+tag+"   /   Geometry is for offline assessment only. No hardware inference.",0,GRAY)
    for i in range(1,frames):
        for z,col in [(v,TEAL), (d["wire"][:,0]*read_radius,BLUE),([q["original"] for q in rows],GRAY)]:
            g.line([speed(i-1,z[i-1]),speed(i,z[i])],fill=col,width=3)
    trail=[]
    keys={0,frames-1,stop["a"],round((stop["first_reverse"] or 0)/TICK),round((stop["supplement_start"] or 0)/TICK)}
    try:
        for i,r in enumerate(rows):
            im=base.copy()
            g=ImageDraw.Draw(im)
            h=100*i+99
            trail.append(at(p[i],l[i]))
            if len(trail)>1:
                g.line(trail,fill=TEAL,width=3)
            psi=x[h,10]
            def corner(a,b):
                return at(p[i]+a*np.cos(psi)-b*np.sin(psi),l[i]+a*np.sin(psi)+b*np.cos(psi))
            g.polygon([corner(a,b) for a,b in ((-.104,-.057),(.104,-.057),(.104,.057),(-.104,.057))],fill="#284460")
            g.polygon([corner(.079,0),corner(.026,-.032),corner(.026,.032)],fill="white")
            for j in range(4):
                sx,y=at(x[h,3+j],d["extra"][h,1+j])
                g.rounded_rectangle((sx-33,y-9,sx+33,y+9),radius=5,fill=BLACK)
                g.line((sx,y-7,sx,y+7),fill="white",width=2)
            if i>=stop["a"]-1:
                m=rows[stop["a"]-1]["mark"]
                for s,y in m["front"]:
                    sx,sy=at(s,y)
                    g.ellipse((sx-5,sy-5,sx+5,sy+5),fill=RED)
                    if m["estimate"] is not None:
                        sx,sy=at(m["estimate"],y)
                        g.rectangle((sx-3,sy-6,sx+3,sy+6),fill=RED)
                text(g,60,410,"Red: STOP footprints / estimated entry",0,RED)
            text(g,856,116,f"{(i+1)*.05:05.2f} s    |    packet {i}",2)
            text(g,856,166,f'{r["phase"]}   /   {r["src"]}',2,TEAL)
            for n,(label,val) in enumerate([
                ("COM progress",f"{v[i]:+.3f} m/s"),("Sent FL",f"{d['wire'][i,0]:+.3f} rad/s"),
                ("Rear clearance",f"{1000*(.30-x[h,5:7].max()):+.2f} mm"),
                ("Front clearance",f"{1000*(.30-x[h,3:5].max()):+.2f} mm")]):
                text(g,855,218+n*40,label)
                text(g,1050,218+n*40,val,2)
            text(g,856,382,"C: "+("PASS" if a["summary"]["C"] else "FAIL   /   contact-limited"),0,RED)
            text(g,856,405,"Final: "+a["summary"]["done"] if i==frames-1 else "Past commands only at decision time",0,GRAY)
            cursor=speed(i,0)[0]
            g.rectangle((cursor+1,526,1221,657),fill="#fafbfc")
            g.line((cursor,525,cursor,660),fill=BLACK,width=2)
            video.stdin.write(im.tobytes())
            if i in keys:
                im.save(dest/f"{name}_frame_{i:04d}.png")
    finally:
        video.stdin.close()
        rc=video.wait()
    assert not rc
    store(dest/(name+"_movie.json"),dict(path=str(output),tag=tag,slot=slot,frames=frames,fps=20,command=cmd))



if __name__=="__main__":
    from shadow_cobra_4hfast_r1 import branch_rows
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--batch",default="six")
    p.add_argument("--dest",type=type(ROOT),default=PACK)
    p.add_argument("--panels",nargs="+",default=["turn","retreat","prediction","map","movie"])
    a=p.parse_args()
    a.dest.mkdir(exist_ok=True,parents=True)
    if "turn" in a.panels:
        turns(a.dest)
    if "prediction" in a.panels:
        risks(a.dest)
    if "map" in a.panels or "retreat" in a.panels:
        cars=dict(branch_rows(a.batch))
        if "retreat" in a.panels:
            retreat_plot(a.dest,cars,a.batch)
        if "map" in a.panels:
            maps(a.dest,cars)
    if "movie" in a.panels:
        cases=checked(a.batch)[1]["cases"]
        movie(a.batch,next(i for i,c in enumerate(cases) if c["name"]=="S5_R1"),a.dest)
