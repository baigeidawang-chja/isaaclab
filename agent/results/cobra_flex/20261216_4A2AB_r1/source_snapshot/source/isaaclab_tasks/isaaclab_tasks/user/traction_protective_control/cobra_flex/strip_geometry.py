"""Offline wheel-center regions, never controller inputs or contact-point truth."""
import numpy as np
from traction_margin import overlap, masked_spans


def regions(positions, entry, exit):
    p = np.asarray(positions, float)
    if p.ndim != 2 or p.shape[1] != 4 or not np.isfinite(p).all() or exit <= entry:
        raise ValueError('Expected finite Nx4 wheel centers and ordered boundaries')
    return np.where(p < entry, 0, np.where(p < exit, 1, 2))


def coverage(pre, post, positions, entry, exit, end):
    """Post-step region assigned to (pre,post], matching historical duration convention."""
    state = regions(positions, entry, exit)
    weight = overlap(pre, post, 0, end)
    codes = state @ np.array([27, 9, 3, 1])
    rows = []
    for code in np.unique(codes[weight > 1e-10]):
        mask = codes == code
        pattern = state[np.flatnonzero(mask)[0]]
        spans = masked_spans(mask, pre, post, 0, end)
        rows.append(dict(code=int(code), regions=pattern.tolist(), low_wheels=int((pattern == 1).sum()),
                         total_s=float(weight[mask].sum()), longest_s=max((b-a for a,b in spans),default=0.),
                         intervals=spans))
    total = sum(r['total_s'] for r in rows)
    if not np.isclose(total,end,atol=1e-8,rtol=0):
        raise ValueError('Geometry duration coverage incomplete')
    return dict(states=rows,covered_s=total,end_s=end,complete=True,
                convention='post-step region over (pre,post]; boundary resolution is physics dt; wheel centers only')


def window_membership(pre, post, positions, entry, exit, lo, hi):
    state = regions(positions,entry,exit)
    mask = (state == 1).all(axis=1)
    weight = overlap(pre,post,lo,hi)
    spans = masked_spans(mask,pre,post,lo,hi)
    total = float(weight[mask].sum())
    return dict(start_s=lo,end_s=hi,all_inside_total_s=total,
                all_inside_longest_s=max((b-a for a,b in spans),default=0.),
                entire_window_inside=bool(np.isclose(total,hi-lo,atol=1e-8,rtol=0)),
                not_all_inside_fraction=float(1-total/(hi-lo)) if hi>lo else None)


def event_applicability(events, pre, post, positions, entry, exit, both_rear):
    result=[]
    for e in events:
        if e['confirmation_s'] is None: continue
        z=window_membership(pre,post,positions,entry,exit,e['onset_s'],e['confirmation_s'])
        z.update(onset_s=e['onset_s'],first_observed_s=e['first_observed_s'],confirmation_s=e['confirmation_s'],
                 both_rear_first_s=both_rear,
                 begins_after_both_rear=bool(both_rear is not None and e['onset_s']>=both_rear))
        z['strict_event_geometry']=z['entire_window_inside'] and z['begins_after_both_rear']
        result.append(z)
    return result


def applicability(confirmed, dry_pass, forward_pass):
    if not dry_pass: return 'U', 'matching_dry_not_qualified'
    if confirmed:
        return ('P','first_confirmation_geometry_and_task') if confirmed[0]['strict_event_geometry'] else ('U','first_confirmation_geometry_failed')
    return ('N','forward_pass_no_confirmed_deficit') if forward_pass else ('U','uncompleted_without_confirmed_deficit')
