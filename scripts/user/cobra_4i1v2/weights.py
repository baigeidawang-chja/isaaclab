"""Private model registry and rejection of historical decision weights."""
from setup_iv import *
import torch
from cobra_flex.rl4i1v2.policy import Model, SCALE
from cobra_flex.rl4i1v2.temporal import Durations
from cobra_flex.rl4i1v2.branch import TrialHead, SustainedTrial


def restrict(folder):
    allowed_m3=next(Path(p) for p in read(REG)["assets"] if p.endswith("M3_42.pt"))
    log=folder/"access.jsonl"

    def audit(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)):
            return
        p=Path(os.fsdecode(args[0]))
        if p.suffix.lower() not in (".pt",".pth",".ckpt",".onnx",".safetensors"):
            return
        p=p.resolve()
        ok=p==allowed_m3 or p.parent==ROOT/"weights" or (p.suffix==".pth" and p.parent.name=="site-packages")
        with log.open("a") as f:
            print(json.dumps(dict(ok=ok,path=str(p),time=stamp())),file=f)
        if not ok:
            raise PermissionError(str(p))
    sys.addaudithook(audit)


def make(parent=None):
    torch.manual_seed(4401)
    model=Model()
    actor,critic=model.parameters_by_role()
    opt=torch.optim.Adam([dict(params=actor,lr=1e-4),dict(params=critic,lr=3e-4)],eps=1e-5)
    if parent:
        d=torch.load(ROOT/"weights"/(parent+".pt"),weights_only=True,map_location="cpu")
        assert torch.equal(d["state"]["scale"],torch.from_numpy(SCALE))
        model.load_state_dict(d["state"])
        opt.load_state_dict(d["opt"])
        if "temporal" in d:
            columns=d["temporal"]["mix.weight"].size(1)
            model.duration=Durations(columns>32,columns>104,columns>164)
            model.duration.load_state_dict(d["temporal"])
            model.duration_optim=d["temporal_opt"]
        if "trial" in d:
            model.trial=SustainedTrial() if d.get("sustained",False) else TrialHead()
            model.trial.load_state_dict(d["trial"])
            model.trial_optim=d["trial_opt"]
        torch.set_rng_state(d["rng"])
    return model,opt


def save(tag,model,opt,parent,stats):
    assert allowed() and not (ROOT/"freeze.json").exists() and tag.isidentifier()
    disk(6<<20)
    dest=ROOT/"weights"/(tag+".pt")
    assert not dest.exists()
    tmp=dest.with_suffix(".partial")
    with tmp.open("xb") as f:
        values=dict(state={n:p for n,p in model.state_dict().items() if not n.startswith(("duration.","trial."))},
                    opt=opt.state_dict(),rng=torch.get_rng_state())
        if hasattr(model,"duration"):
            values.update(temporal=model.duration.state_dict(),temporal_opt=model.duration_optim)
        if hasattr(model,"trial"):
            values.update(trial=model.trial.state_dict(),trial_opt=model.trial_optim,
                          sustained=isinstance(model.trial,SustainedTrial))
        torch.save(values,f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(dest)
    put(dest.with_suffix(".json"),dict(parent=parent,sha=sha(dest),time=stamp(),stats=stats,code=sources(),argv=sys.argv))
    print(tag,sha(dest))


if __name__=="__main__":
    status()
    restrict(ROOT)
    save("C0",*make(),None,dict(seed=4401))
