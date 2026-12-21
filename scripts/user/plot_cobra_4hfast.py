"""Publication figures and a 20 Hz actual-physics replay (not a synthetic camera)."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from run_cobra_4hfast import ROOT, PACK, ID, disk, read, store
from analyze_cobra_4hfast import AXIS, DT, TICK, checked, analyze_slot, load_slot, read_radius, layout
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

BLUE="#24568b"
TEAL="#00846e"
RED="#c13941"
OCHRE="#b86605"
BLACK="#19232a"
GRAY="#6a7582"
VIOLET="#7b4598"
INKS=[TEAL,BLUE,OCHRE,VIOLET]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":"#b9c4cb",
                     "axes.labelcolor":BLACK,"text.color":BLACK,"axes.titleweight":"bold",
                     "axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42,
                     "xtick.color":BLACK,"ytick.color":BLACK})


def figure(name,fig,dest):
    fig.text(.01,.012,ID+"   |   +11.30 mm open demo   |   physics 0.5 ms, servo 1 ms, command 50 ms   |   ideal upper localization   |   contact gate C reported separately",size=9,color=GRAY)
    for ext in [".png",".pdf"]:
        path=dest/(name+ext)
        assert not path.exists()
        fig.savefig(path,dpi=230,facecolor="white")
    plt.close(fig)


def grid(ax):
    ax.grid(True,alpha=.23)
    ax.set_axisbelow(True)


def comparison(dest,folder,cfg):
    fig,axs=plt.subplots(3,2,figsize=(13,10))
    titles=["dry","77 mm full width","left only","long, no lateral permit",
            "left candidate","right candidate"]
    for i,ax in enumerate(axs.flat):
        goal=cfg["cases"][i*2]["goal"]
        grid(ax)
        ax.axhline(goal,ls=":",lw=1,color=BLACK)
        states=[]
        for m in (0,1):
            j=i*2+m
            meta,rows,d=analyze_slot(folder,j,cfg["cases"][j])
            u=meta["summary"]
            x=d["raw"]
            ax.plot((np.arange(len(x))[99::100]+1)*DT,x[99::100,:3]@AXIS,color=TEAL if m else BLUE,
                    lw=1.75 if m else 2.8,ls="--" if m else "-")
            if u["zero"] is not None:
                ax.plot(u["zero"],rows[round(u["zero"]*20)]["p"][0],marker="v",color=RED,zorder=4)
            states.append("motion only" if not u["valid"] and u["cross"] else
                          "arrived" if u["completion"] else "handled" if u["handled"] else
                          "protected only" if u["protection"] else "cross, fail" if u["cross"] else "not reached")
        ax.set_title(f"S{i+1}  {titles[i]}",fontsize=11,loc="left",pad=9)
        ax.text(.02,.84," / ".join(states),transform=ax.transAxes,ha="left",va="bottom",fontsize=9,
                bbox=dict(facecolor="white",edgecolor="none",pad=1,alpha=.91))
        ax.set_ylim(-.22,max(goal*1.32,5.25 if i<3 else 3.1))
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(7))
        if i%2==0:
            ax.set_ylabel("Uphill COM s (m)")
        ax.set_xlabel("Task time (s)")
    fig.suptitle("01    Same mission, independent continuous rollouts",x=.055,y=.98,ha="left",weight="bold",fontsize=16)
    fig.legend(handles=[Line2D([],[],color=BLUE,lw=2,label="B1"),
                        Line2D([],[],color=TEAL,lw=2,ls="--",label="4H"),
                        Line2D([],[],color=RED,ls="",marker="v",label="First zero after STOP"),
                        Line2D([],[],color=BLACK,ls=":",label="Public goal (all wheels required)")],
               ncol=4,loc="upper left",bbox_to_anchor=(.05,.953),frameon=False)
    fig.subplots_adjust(top=.875,left=.073,right=.98,bottom=.08,wspace=.19,hspace=.49)
    figure("01_comparison",fig,dest)


def timeline(dest,folder,cfg):
    a,o,d=analyze_slot(folder,7,cfg["cases"][7])
    fig,axs=plt.subplots(4,1,sharex=True,figsize=(13,10))
    t=np.arange(len(o))*.05
    x=d["raw"]
    u=(np.arange(len(x))+1)*DT
    def series(key):
        return [row.get(key,np.nan) for row in o]
    e=a["stops"][0] if a["stops"] else {}
    milestones=[("STOP",a["summary"]["y_proposal"]),("ACK active",e.get("first_zero")),
                ("Park 1",e.get("first",{}).get("confirmed")),("Reverse",e.get("first_reverse")),
                ("Zero again",e.get("reverse_end")),("Park 2",(e.get("second") or {}).get("confirmed"))]
    lost=e.get("first",{}).get("first_body_exit")
    if lost is not None:
        milestones.append(("Hold lost",lost))
    for ax in axs:
        grid(ax)
        for j,(_,v) in enumerate(milestones):
            if v is not None:
                ax.axvline(v,c=RED if j<2 else OCHRE,lw=.75,ls=":",zorder=2)
    ax=axs[0]
    ax.plot(t,series("hu_p"),color=GRAY,label="HU")
    ax.plot(t,series("proposed"),".-",color=BLUE,ms=3,label="Y MOVE ratio / STOP")
    if any("m3" in q for q in o):
        ax.plot(t,series("m3"),color=TEAL,label="M3 P(reverse)")
    ax.axhline(.5,c=BLACK,lw=.75,ls="--")
    ax.set_ylabel("Proposal")
    ax=axs[1]
    ax.step(t,series("original"),color=GRAY,where="post",label="Original")
    ax.step(t,d["wire"][:,0]*read_radius,color=BLUE,where="post",label="Sent FL x R")
    ax.plot(u,x[:,7:10]@AXIS,color=TEAL,lw=.9,label="Measured COM")
    ax.set_ylabel("Speed (m/s)")
    ax=axs[2]
    ax.plot(u,1000*(.30-x[:,3:5].max(1)),c=RED,label="Front clearance")
    ax.plot(u,1000*(.30-x[:,5:7].max(1)),c=TEAL,label="Rear clearance")
    ax.axhline(0,c=BLACK,lw=.8)
    ax.set_ylabel("To entry (mm)")
    ax=axs[3]
    ax.plot(u,x[:,11:15].max(1),c=BLUE,lw=.75,label="Max wheel")
    ax.plot(u,x[:,11:15].min(1),c=OCHRE,lw=.75,label="Min wheel")
    ax.axhline(.2,color=GRAY,lw=.8,ls=":")
    ax.axhline(-.2,color=GRAY,lw=.8,ls=":")
    ax.set_ylabel("Wheel (rad/s)")
    ax.set_xlabel("Time since settlement (s)")
    ax.set_xlim(0,u[-1])
    for ax in axs:
        ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(1.01,1.),fontsize=9)
    fig.suptitle("02    S4 / 4H     Protection and revocation: hold lost before hand-off",x=.08,y=.974,ha="left",weight="bold",fontsize=16)
    text="     ".join(f"{l}: {v:.4f} s" if v is not None else f"{l}: NA" for l,v in milestones)
    fig.text(.08,.913,text,fontsize=9)
    fig.text(.08,.883,"Clearance is positive upstream. Body park and wheel tolerance are distinct. Actual exit: "+
             ("not verified" if not e.get("clear_s") else f'{e["clear_s"]:.4f} s')+
             "    |    Replan issued: "+str(e.get("closed",False))+"    |    Full-run C: "+str(a["summary"]["C"]))
    fig.subplots_adjust(top=.85,right=.80,left=.085,bottom=.078,hspace=.18)
    figure("02_protection",fig,dest)


def maps(dest,folder,cfg):
    fig,axs=plt.subplots(2,2,figsize=(13,9))
    for i in (0,1):
        j=9+i*2
        ax=axs[0,i]
        name=f"S{i+5}"
        for _,s1,s2,y1,y2,mat in layout(name):
            if mat=="O070":
                ax.add_patch(Rectangle((s1,y1),s2-s1,y2-y1,facecolor="#fbe4da",edgecolor="none"))
        ax.axhline(0,c=GRAY,lw=1,ls=":")
        for v in [.32,-.32]:
            ax.axhline(v,c=VIOLET,lw=1,ls="--")
        a,o,d=analyze_slot(folder,j,cfg["cases"][j])
        _,baseline=load_slot(folder,j-1)
        paths=baseline["raw"]
        ax.plot(paths[:,0:3]@AXIS,paths[:,1],color=BLUE,lw=2,alpha=.9)
        x=d["raw"]
        for k in range(4):
            ax.plot(x[:,3+k],d["extra"][:,1+k],color="#7f8b9a",lw=1.1)
        ax.plot(x[:,:3]@AXIS,x[:,1],color=TEAL,lw=2)
        ax.scatter(x[-1,:3]@AXIS,x[-1,1],marker="s",s=36,color=TEAL)
        for row in o:
            mark=row.get("mark")
            if mark:
                for s,l in mark["front"]:
                    ax.scatter(s,l,s=14,color=RED)
                    if mark["estimate"] is not None:
                        ax.scatter(mark["estimate"],l,marker="x",s=18,color=BLACK)
        ax.set_title(name+"   /   Entry detail, no authorized side change",loc="left")
        ax.set_xlabel("Uphill s (m)")
        ax.set_ylabel("Left + l (m)")
        ax.set_xlim(-.16,.69)
        ax.set_ylim(-.39,.39)
        ax.set_aspect("equal",adjustable="box")
        grid(ax)
        ax=axs[1,i]
        for tag,c in zip(("dry1","dev1","dev2"),(GRAY,BLUE,TEAL)):
            pilot,b=load_slot(ROOT/tag,i)
            xx=b["raw"]
            ax.plot(xx[:,:3]@AXIS,xx[:,1],color=c,lw=1.7,label=tag+" measured")
        ax.plot([q["p"][0] for q in pilot],[q["ref_y"] for q in pilot],c=VIOLET,ls="--",label="dev2 reference")
        ax.set_title("Dry grade commissioning: "+("left" if i==0 else "right")+" (0 mm start)",loc="left")
        ax.set_xlim(-.1,5.65)
        ax.set_ylim((-.12,.36) if i==0 else (-.36,.12))
        ax.set_xlabel("Uphill s (m)")
        ax.set_ylabel("Left + l (m)")
        ax.legend(frameon=False,ncol=1,fontsize=8,loc="upper right" if i==0 else "lower right",handlelength=1.4)
        grid(ax)
    fig.suptitle("03    Risk memory is local; the opposite corridor is unobserved",x=.06,y=.974,ha="left",weight="bold",fontsize=16)
    fig.legend(handles=[Rectangle((0,0),1,1,color="#fbe4da",label="Offline O070"),
        Line2D([],[],color=VIOLET,ls="--",label="Untried centerlines"),Line2D([],[],color=BLUE,label="B1"),
        Line2D([],[],color=TEAL,label="4H"),Line2D([],[],color=GRAY,label="4H wheels"),
        Line2D([],[],color=RED,marker=".",ls="",label="Risk samples"),
        Line2D([],[],color=BLACK,marker="x",ls="",label="Entry estimates")],
        ncol=7,loc="upper left",bbox_to_anchor=(.055,.945),frameon=False,fontsize=9)
    fig.subplots_adjust(top=.849,right=.976,left=.075,bottom=.084,hspace=.36,wspace=.19)
    figure("03_risk_map",fig,dest)


def plot_all(dest):
    f,cfg=checked("main6retry")
    assert not read(ROOT/"freeze.json")["settings"]["dry_qualified"]
    comparison(dest,f,cfg)
    timeline(dest,f,cfg)
    maps(dest,f,cfg)


def movie(tag,slot,dest):
    from PIL import Image, ImageDraw, ImageFont
    f,cfg=checked(tag)
    a,rows,d=analyze_slot(f,slot,cfg["cases"][slot])
    name=a["case"]["name"]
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
    keys={0,frames-1,stop["a"],round((stop["first_reverse"] or 0)/TICK),round((stop["reverse_end"] or 0)/TICK)}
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
                m=stop["mark"]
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
            text(g,856,405,"Final: "+a["summary"]["end"] if i==frames-1 else "Past commands only at decision time",0,GRAY)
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
    ap=argparse.ArgumentParser()
    ap.add_argument("--movie",action="store_true")
    args=ap.parse_args()
    if args.movie:
        movie("main6retry",7,PACK)
        movie("main6retry",9,PACK)
    else:
        plot_all(PACK)
