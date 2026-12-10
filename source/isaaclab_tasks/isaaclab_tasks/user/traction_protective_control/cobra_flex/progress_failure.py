"""Offline interval-progress predicate, independent of wheels, IMU and terrain."""

import numpy as np


def evaluate(start, end, expected, actual, eligible, cfg):
    start, end, expected, actual = [np.asarray(x, dtype=float) for x in (start,end,expected,actual)]
    eligible = np.asarray(eligible,dtype=bool)
    if not (len(start)==len(end)==len(expected)==len(actual)==len(eligible)):
        raise ValueError("Mismatched interval arrays")
    if not all(np.isfinite(x).all() for x in (start,end,expected,actual)):
        raise ValueError("Nonfinite progress")
    if not np.allclose(end-start,.05,rtol=0,atol=1e-10) or not np.allclose(start[1:],end[:-1],rtol=0,atol=1e-10):
        raise ValueError("Progress requires contiguous complete50ms intervals")
    if np.any(eligible & (expected<=0)):
        raise ValueError("Eligible intervals must request positive progress")
    bad = eligible & (actual < cfg["ratio"]*expected)
    deficit = np.maximum(expected-actual,0.)
    changes = np.diff(np.r_[False,bad,False].astype(int))
    events=[]
    for first,last in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
        confirmed = last-first >= cfg["consecutive_intervals"]
        recovery = last<len(bad) and eligible[last] and not bad[last]
        events.append({"first_interval":int(first),"last_interval":int(last-1),
                       "onset_s":float(start[first]),"first_observed_s":float(end[first]),
                       "confirmation_s":float(end[first+cfg["consecutive_intervals"]-1]) if confirmed else None,
                       "bad_intervals":int(last-first),"duration_s":float(end[last-1]-start[first]),
                       "recovery_start_s":float(start[last]) if recovery else None,
                       "recovery_observed_s":float(end[last]) if recovery else None,
                       "end_reason":"recovered" if recovery else "horizon" if last==len(bad) else "excluded_interval",
                       "shortfall_m":float(deficit[first:last].sum()),
                       "shortfall_at_confirmation_m":float(deficit[first:first+cfg["consecutive_intervals"]].sum()) if confirmed else None})
    return bad,deficit,events
