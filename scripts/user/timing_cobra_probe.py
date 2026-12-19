"""Independent timestamp/quantization and first-availability checks."""
import numpy as np
import pandas as pd
from run_cobra_probe_study import path,read
from evidence_cobra_probe import routes,log


ORDER=["front_left","front_right","rear_right","rear_left"]


def receive_audit(stage):
    folder=path(stage)
    times=read(folder/"timings.json")
    packets=pd.read_csv(folder/"polls.csv",float_precision="round_trip")
    details=[]
    for slot,r in enumerate(routes(stage)):
        t=times[slot]
        assert t["wire_order"]==ORDER
        assert (t["slot_s"],t["max_valid_age_s"])==(.02275,.2)
        assert np.isclose(t["receive_latency_s"],.02275+r.delay,rtol=0,atol=1e-12)
        assert np.isclose(t["phase_offset_s"],r.phase*.02275,rtol=0,atol=1e-12)
        packet=packets.loc[packets.slot==slot]
        seq=np.arange(len(packet))
        poll=(1+seq+r.phase)*.02275
        receipt=poll+.02275+r.delay
        sample=np.floor(poll*2000+1e-8)/2000
        first_possible=np.ceil(receipt*20-1e-9).astype(int)
        np.testing.assert_array_equal(packet.sequence,seq)
        np.testing.assert_array_equal(packet.wheel,np.array(ORDER)[seq%4])
        np.testing.assert_array_equal(packet.wire_field,np.array(["M1","M2","M3","M4"])[seq%4])
        np.testing.assert_array_equal(packet.decision_tick,first_possible)
        for observed,expected in [(packet.scheduled_poll_s,poll),(packet.receive_time_s,receipt),
                                  (packet.sample_time_s,sample)]:
            np.testing.assert_allclose(observed,expected,rtol=0,atol=1e-10)
        assert not packet.iq_valid.any()
        d=log(stage,r.key)
        fresh=valid=0
        for b,w in enumerate(ORDER):
            hits=np.arange(b,len(seq),4)
            index=np.searchsorted(receipt[hits],d.t.values+1e-10,side="right")-1
            ok=index>=0
            safe=hits[index.clip(min=0)]
            age=d.t.values-sample[safe]
            use=ok&(age<=.2+1e-12)
            # For a timestamp exactly 200 ms old, reproduce the stored
            # floating-point subtraction instead of rounding it toward valid.
            use[abs(age-.2)<1e-10]=d.loc[abs(age-.2)<1e-10,w+"_age_s"].values<=.2
            update=use&(index!=np.r_[-1,index[:-1]])
            np.testing.assert_array_equal(d[w+"_feedback_valid"],use)
            np.testing.assert_array_equal(d[w+"_fresh"],update)
            assert (d.loc[ok,w+"_receive_time_s"]<=d.t[ok]+1.e-10).all()
            np.testing.assert_allclose(d.loc[ok,w+"_sample_time_s"],sample[safe[ok]],atol=1e-10,rtol=0)
            np.testing.assert_allclose(d.loc[ok,w+"_age_s"],age[ok],atol=1.e-10,rtol=0)
            np.testing.assert_allclose(d.loc[ok,w+"_encoder_rad_s"],
                                      packet.encoder_speed_rad_s.values[safe[ok]],atol=1e-10,rtol=0)
            fresh+=int(update.sum())
            valid+=int(use.sum())
        details.append(dict(stage=stage,id=r.key,slot=slot,phase=r.phase,delay=r.delay,
            first_poll=poll[0],first_sample=sample[0],first_arrival=receipt[0],first_decision=first_possible[0],
            polls=len(seq),fresh=fresh,valid=valid,held=valid-fresh,late=int((first_possible>=len(d)).sum())))
    return details
