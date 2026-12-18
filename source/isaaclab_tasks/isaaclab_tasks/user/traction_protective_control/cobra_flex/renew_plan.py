"""4F-2A-R isolated simulation. No condition IDs, counts or clock enter recovery inference."""
from .retreat_plan import HASH, SOURCES, Job, timing, CHANGES

SPEC=dict(start="2026-12-17T21:21:19+08:00", contact_cutoff="2026-12-17T23:21:19+08:00",
          finish_work="2026-12-18T07:21:19+08:00", deadline="2026-12-18T09:21:19+08:00",
          wall_s=43200,reserve_s=7200,lease=240,sources=SOURCES,weights=HASH,seed=42,
          matrix=dict(contact=["N076","restartB_stop","N048","N096"], replay="instrument/prefix repair only once",
              old="55 verified, 51 actions; Z/Z2 paired", supplement="<=12 new P01 only; neighbors then 2/4 H interruptions",
              dev="P01 Z,Z2,T,L", repair="<=12 real matched suffixes iff motion failure with action evidence",
              dev2="only after tune",main="P01,P06,R2 each Z,Z2,T,L; then P01 T5,count5,L5 (5 H from N//2)",
              repeat="P01 L, P06 L once"),
          scoring="sealed instructions section 6 verbatim. S unchanged; M first 1001 motion+geometry+zero, <=13 +4000 and unbroken, no reentry, rear safety, 101 points contribution; C independent .01N/95%/2ms/both axles whole/post/terminal, unresolved gaps masked",
          ordering="section 7.2: safe M, C and terminal, strict support evidence, both adjacent +/-1 safe clear no reentry, overrun, absolute drift, confirmation, switches, N (Z epsilon), stable key tie. Continuous timer independent. P01 only",
          supervision="section 7.1-4: complete or evidenced fragments; one shared-prefix vote, actual packet j+1, no forced gaps/ambiguous labels or invisible deviations. Keep history. Trigger H/R start continue turn. Strict usable not prerequisite.",
          fit="GRU31x32 float64 streaming, 40+299. AdamW .003/.0001 clip1 500 unique final; once iff failed and superior measured: resume .001 200 75:25. Equal nonempty classes; half weighted mean half worst ceil5% unique",
          permit="single-use simulated reverse, handoff zero k737, 300 ticks incl last pending; compare to own Z. R2 P06 sealed before freeze; no legacy route resumption or real bus")


def count_proposal(sent, pending, authorized, cover, n):
    return sent + int(bool(pending and authorized and not cover)) < n


def jobs(s,run):
    if s=="contact":
        return [Job(**j) for j in run["history"]["contact"]]
    if s in ("supplement","repair"):
        rows=run["inventory" if s=="supplement" else "decision"]["batch"]
        assert 0<len(rows)<=12 and all(j["entry"]=="P01" for j in rows)
        return [Job(**j) for j in rows]
    if s in ("dev","dev2"):
        assert run["reload" if s=="dev" else "reload2"]["ok"]
        return [Job(r,n=run["labels"]["nstar"] if r=="T" else 0) for r in ("Z","Z2","T","L")]
    assert run["freeze"]["locked"]
    n=run["freeze"]["nstar"]
    if s=="main":
        return [Job(r,e,n if r=="T" else 0) for e in ("P01","P06","R2") for r in ("Z","Z2","T","L")]
    if s=="interrupt":
        return [Job(r,n=n,override=True) for r in ("T5","count5","L5")]
    assert s=="repeat"
    return [Job("L",e) for e in ("P01","P06") if e in run["results"]["verified"]]
