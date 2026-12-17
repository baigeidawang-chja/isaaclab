"""Log likelihood of disjoint, physically observed paths. No policy inputs are made here."""
import torch
from torch.nn.functional import logsigmoid


def choose(rows):
    a,b,c=(rows[k] for k in "ABC")
    if not all(r["complete"] for r in (a,b,c)) or a["rescued"]:
        return "none",0.
    if c["rescued"]:
        gap=c["U"]-a["U"]
        return ("single",gap) if gap>0 else ("none",0.)
    return ("suffix",1.) if b["rescued"] else ("none",0.)


def send_terms(base, continuations, horizon, start=60):
    """base[0] = decision start. Each suffix starts at the actual first zero packet."""
    if not continuations or horizon<1:
        raise ValueError("No qualified demonstration")
    rows=[]
    for send,logits in continuations.items():
        j=send-start-1
        if not 0<=j<len(base) or len(logits)!=horizon-1:
            raise ValueError("Decision window mismatch")
        rows.append(torch.stack((logsigmoid(-base[:j]).sum(),logsigmoid(base[j]),logsigmoid(logits).sum())))
    terms=torch.stack(rows)
    total=torch.logsumexp(terms.sum(1),dim=0)
    if not torch.isfinite(total) or total>1.e-12:
        raise ArithmeticError("Invalid log mass of disjoint paths")
    return -total/horizon,terms


def weight_only(pairs):
    """The caller multiplies by 0.5 once, including for send 129."""
    if len(pairs)!=25 or pairs.duplicated(["send","offset"]).any():
        raise ValueError("Require the 25 historical pairs once")
    weights=torch.tensor([1/64 if r.send==6.45 and r.offset!=0 else 1/16
                          for r in pairs.itertuples()],dtype=torch.double)
    if weights.sum()!=1 or len(set(pairs.send))!=4:
        raise ValueError("Invalid group mass")
    for indices in pairs.groupby("send").indices.values():
        assert weights[indices].sum()==.25
    return weights
