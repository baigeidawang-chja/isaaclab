"""Read-only extended attitude/settling records and actual candidate capacity."""
import json
import numpy as np
from .differential_recording import DifferentialRecorder
from .recording import CsvStream
from .differential_sensitivity import euler


class SensitivityRecorder(DifferentialRecorder):
    def __init__(self,*args):
        super().__init__(*args)
        self.settle_truth=CsvStream(self.output/'settling_truth.csv')
        self.settle_details=CsvStream(self.output/'settling_contact_details.csv')

    def after_write(self):
        super().after_write()
        servo=self.robot.actuators['wheels']
        if hasattr(servo,'actual_upper'):
            for w in self.joints:
                ai=servo.joint_names.index(self.joint_names[w])
                self.pre[w].update(dynamic_upper_nm=float(servo.actual_upper[0,ai]),
                                   dynamic_lower_nm=float(servo.actual_lower[0,ai]))

    def truth_extra(self):
        result=super().truth_extra();d=self.robot.data
        q=d.root_quat_w[0].cpu().numpy();r,p,y=euler(q[None])
        result.update(roll_rad=float(r[0]),pitch_rad=float(p[0]))
        for frame,vec in [('body',d.root_ang_vel_b),('world',d.root_ang_vel_w)]:
            result.update({f'{frame}_omega_{a}_rad_s':float(v) for a,v in zip('xyz',vec[0].cpu().tolist())})
        return result

    def after_physics(self,k,step,sub,index,dt,settling=False):
        super().after_physics(k,step,sub,index,dt,settling)
        if not settling:return
        self.settle_truth.append(dict(post_time_s=(k+1)*dt,**self.truth_extra()))
        if (k+1)%round(.01/dt):return
        for w,view in self.detail_views.items():
            f,p,n,sep,count,start=[x.cpu().numpy().copy() for x in view.get_contact_data(dt)]
            for i in range(int(start[0,0]),int(start[0,0]+count[0,0])):
                self.settle_details.append(dict(time_s=(k+1)*dt,wheel=w,force_n=float(f[i,0]),
                    **{f'{a}_m':float(v) for a,v in zip('xyz',p[i])}))

    def flush(self):
        super().flush();self.settle_truth.flush();self.settle_details.flush()

    def close(self):
        super().close();self.settle_truth.close();self.settle_details.close()
        path=self.output/'contact_capability.json';data=json.loads(path.read_text())
        data['aggregate_period_s']=self.p['simulation']['physics_dt_s']
        path.write_text(json.dumps(data,indent=2))
