"""Score-only inspection on embargo-safe development histories, never on a validation point."""
from inspect_iv import *


def curves(tag,model):
    folder=ROOT/tag
    cfg=read(folder/"launch.json")
    assert cfg["stage"] in ("dev","train")
    net=make(model)[0].eval()
    for i,c in enumerate(cfg["cases"]):
        if c["group"] not in ("dev","public") or c["clock"]!="N":
            continue
        if c["method"] not in ("C","panel","argmax"):
            continue
        o,d=episode(folder,i)
        q=distribution(net,d["obs"])[0].softmax(1)[:,2].numpy()
        t=np.array(["d" in r and r["phase"]=="forward" for r in o])
        mask=np.flatnonzero(t)
        assert len(mask)
        q[~t]=0.
        yield c,q


def describe(tag,model):
    out=[]
    for c,q in curves(tag,model):
        high=int(np.argmax(q))
        out.append(dict(name=c["name"],scene=c["scene"],point=c["offset"],peak=q[high].item(),
             peak_k=high,first_5s=float(q[:100].max()),max7s=float(q[:141].max()),
             n=len(q)))
    for r in out:
        print(r["name"],r["peak_k"],round(r["peak"]*1000,5),round(r["max7s"]*1000,5))
    return out


if __name__=="__main__":
    torch.set_num_threads(1)
    tag,model=sys.argv[1:3]
    restrict(ROOT)
    rows=describe(tag,model)
    rows=[r for r in rows if r["scene"] in ("S1","S2","S3","SR")]
    print("previous dev history non-protection max",max(r["peak"] for r in rows))
