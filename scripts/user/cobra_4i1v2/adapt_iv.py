"""Zero-initialized trial policy extension. Does not learn or change the deterministic parent."""
from weights import *


if __name__=="__main__":
    status()
    restrict(ROOT)
    src,dst=sys.argv[1:3]
    net,opt=make(src)
    if sys.argv[3:]==["--sustained"]:
        assert isinstance(net.trial,TrialHead) and not isinstance(net.trial,SustainedTrial)
        module=SustainedTrial()
        module.load_state_dict(net.trial.state_dict())
        net.trial=module
        save(dst,net,opt,src,dict(initializer=True,trial_std=module.sigma,trial_ar=module.rho,
             note="Same C-branch weights. Change in AR memory can change deterministic drive. Control, not a PPO update."))
        raise SystemExit
    assert len(sys.argv)==3
    assert hasattr(net,"duration") and not hasattr(net,"trial")
    assert src!="C0" and read(ROOT/"weights"/(src+".json"))["stats"]["update_steps"]
    net.trial=TrialHead()
    net.trial_optim=torch.optim.Adam(net.trial.parameters(),lr=.007,eps=1.e-6).state_dict()
    save(dst,net,opt,src,dict(initializer=True,trial_std=net.trial.sigma,trial_ar=net.trial.rho,
                              note="Zero residual, deterministic function unchanged before first update"))
