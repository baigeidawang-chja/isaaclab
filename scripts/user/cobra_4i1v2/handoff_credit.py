"""Bounded on-policy training costs. These never replace the physical scoring."""
import numpy as np


def trial_cost(report,n):
    """Charge failure to complete the *new* task, not failing to stop on a scene ID."""
    s=report["summary"]
    result=np.zeros(n)
    if s["invalid"] or not s["attempts"] or s["task"] or s["done"]=="cut":
        return result
    # The old -8 residual left a spurious preference for stalling until
    # expiry over an unsuccessful second intervention (-20).
    legs=[p for p in report["parts"] if p["phase"]=="trial"]
    if not legs:
        return result
    last=legs[-1]
    if not last["tracking"] and (last["low_time_s"]>=1 or last["any_longest_s"]>2):
        if s["handled"] and s["corridor"] and not s["done"].startswith("enqueue"):
            result[-1]-=12.
    for h in report["stops"][1:]:
        k=h["a"]
        if h["entry"] is None or h["rear_mm"] is None:
            # No registered contact: no inference that an intervention was necessary.
            continue
        phase=next((p for p in report["parts"] if p["phase"]=="brake" and abs(p["start"]-.05*k)<.001),None)
        if phase is None:
            continue
        # Measured displacement, load and rotation, not a stop-request reward.
        # Large early angle growth can invalidate handover even with positive margin.
        yaw=min(5.,max(0.,phase["peak_deg"]-5.)*.35)
        loss=5. if h["rear_load"] or h["rear_mm"]<=0 else 0.
        result[k]-=yaw+loss
    return result


def groups(rows):
    """Exogenous grouping strictly within the current, freshly sampled training batch."""
    return [(c["scene"],c["clock"],c["offset"]) for c in rows]
