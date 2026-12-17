"""4F-1R4 frozen protocol and diagnosis-only interventions."""
from .dense_brake import SPEC as PRIOR
from .first_brake import MEDIA, Route

OLD = "R3-Dense"
MAIN, CORR, WEIGHT, LONG = "R4-Seq", "R4-Corr", "R4-Weight", "R4-Long"
FITS = {MAIN:"seq", CORR:"corr", WEIGHT:"weight", LONG:"longfit"}
EVAL = {"main":MAIN, "correction":CORR, "ablation":WEIGHT, "longplay":LONG}
SWITCH = 146
SPEC = dict(start="2026-12-17T16:44:29+08:00", wall_s=14400, reserve_s=1800, lease=240,
    seed=42, primary=MAIN, baseline=OLD, models=FITS, physical=PRIOR["physics"],
    perception="Unchanged H on 40x23 received only, p>.5 only, moving k -> k+1; no latch except Z. B1. Full document frozen alongside.",
    input="Verify R3 hashes, A, R2, R1, B1, 115:144; same-action dedup. Exclude 115 continuation & long until final transfer. No blind data.",
    train="Fresh FirstR2 CPU double AdamW lr=wd=.001 full batch 200 last, per model. D/O080 mean positive-task no-request NLL each. Equal third O070 negative logsumexp of full successful paths /120; steps [60,s-1), s-1, [s,s+H-1). No contact-based relabeling.",
    fork="Frozen Dense until tick146 exclusive. Same physics through first 147 ticks. B continuous, C only decision146, D new net from146. Clip common windows at249/729. Preserve incomplete. A reused.",
    corr="Only after Seq verdict. Add .5*(U_C-U_A) BCE at146 for short C rescue with positive gap else .5*mean B request NLL [146,248) if B alone rescues. No correction otherwise.",
    weight="Dense only, 25 pairs, same J and auxiliary. Effective 1/32 except 12 noninitial send129 pairs 1/128. Exactly one.",
    long="Seq with O070 half short, half qualified observed 600 paths /600, excluding 115. Skip if empty.",
    windows=PRIOR["windows"], rule="Prefer original physical consequences; contact & strict pairing separate. No queue reset. Unavailable NA. No re-fit for performance. Retain failed attempts. Only engineering fixes allowed.",
    independence=PRIOR["independence"])


def routes(step, timely=True, train_corr=True):
    if step=="fork":
        return [Route("B", network=OLD), Route("C", network=OLD)]
    name=EVAL[step]
    rows=[]
    if name!=CORR or train_corr:
        rows=[Route(name,m,name) for m in MEDIA]
        if timely:
            rows.append(Route(name+"-Z",network=name,latch=True))
    if step=="correction":
        rows.append(Route("DSeq",network=MAIN))
        if train_corr:
            rows.append(Route("DCorr",network=CORR))
    return rows


def active_name(route, tick):
    if route.method in ("DSeq","DCorr") and tick<SWITCH:
        return OLD
    return route.network


def override(method, tick):
    return (method=="B" and tick>=SWITCH) or (method=="C" and tick==SWITCH)
