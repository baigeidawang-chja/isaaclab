"""Read-only4A diagnostics. Detailed contact buffers are copied before reuse."""
import json
import numpy as np
from .ground_stop import GroundRecorder
from .recording import CsvStream
from .protocol import WHEELS
from .dry_turning import settings


def rotate(q, v):
    return v+2*np.cross(q[1:],np.cross(q[1:],v)+q[0]*v)


class TurningRecorder(GroundRecorder):
    def __init__(self, *args):
        super().__init__(*args)
        self.turn_cfg=settings()
        self.mapping=CsvStream(self.output/'command_mapping.csv')
        self.detail=CsvStream(self.output/'contact_details.csv')
        self.contact_summary=CsvStream(self.output/'contact_detail_audit.csv')
        self.execution=(self.output/'execution_state.jsonl').open('x')
        self.reference_yaw=0.
        self.caps={}
        self.contact_errors=[]
        self.detail_views={}
        try:
            self.detail_views={w:self.sim.physics_sim_view.create_rigid_contact_view(
                self.body_paths[w], ['/World/ground/GroundPlane/CollisionPlane'],
                max_contact_data_count=self.turn_cfg['detail_contact_capacity_per_wheel']) for w in WHEELS}
        except Exception as e:
            self.contact_errors.append(repr(e))
        self._heading=0.;self._previous_heading=None

    def before_write(self):
        super().before_write()
        servo=self.robot.actuators['wheels'];p=servo.cfg.parameters
        update=servo.review_count%servo.review_stride==0
        for w in WHEELS:
            ai=servo.joint_names.index(self.joint_names[w]);speed=self.pre[w]['pre_speed_rad_s']
            if update:
                self.caps[w]=(p['torque_limit_nm']*np.clip(1-speed/p['no_load_speed_rad_s'],0,1),
                             -p['torque_limit_nm']*np.clip(1+speed/p['no_load_speed_rad_s'],0,1))
            self.pre[w].update(servo_updated=int(update),pi_integral_pre_nm=float(servo.integral[0,ai]),
                torque_state_pre_nm=float(servo.torque_state[0,ai]),
                dynamic_upper_nm=float(self.caps[w][0]),dynamic_lower_nm=float(self.caps[w][1]))

    def physics_extra(self,w,row):
        result=super().physics_extra(w,row)
        d=self.robot.data;bid=self.bodies[w];servo=self.robot.actuators['wheels']
        ai=servo.joint_names.index(self.joint_names[w])
        velocity=d.body_link_lin_vel_w[0,bid].cpu().numpy()
        q=d.body_quat_w[0,bid].cpu().numpy()
        axle=rotate(q,np.array([0.,1.,0.]));rolling=np.cross(axle,[0.,0.,1.]);rolling/=np.linalg.norm(rolling)
        lateral=np.cross([0.,0.,1.],rolling)
        result.update(pi_integral_post_nm=float(servo.integral[0,ai]),
            torque_state_post_nm=float(servo.torque_state[0,ai]),
            wheel_vx_w_m_s=float(velocity[0]),wheel_vy_w_m_s=float(velocity[1]),wheel_vz_w_m_s=float(velocity[2]),
            rolling_x=float(rolling[0]),rolling_y=float(rolling[1]),rolling_z=float(rolling[2]),
            wheel_rolling_speed_m_s=float(velocity@rolling),wheel_lateral_speed_m_s=float(velocity@lateral),
            longitudinal_mismatch_m_s=float(row['post_speed_rad_s']*self.p['geometry']['wheel_radius_m']-velocity@rolling))
        return result

    def truth_extra(self):
        d=self.robot.data;heading=float(d.heading_w[0])
        if self._previous_heading is None:self._heading=heading
        else:self._heading+=np.arctan2(np.sin(heading-self._previous_heading),np.cos(heading-self._previous_heading))
        self._previous_heading=heading
        return dict(reference_yaw_rate_rad_s=self.reference_yaw,heading_unwrapped_rad=float(self._heading),
            world_vz_m_s=float(d.root_lin_vel_w[0,2]),
            **{f'root_q{k}':float(v) for k,v in zip('wxyz',d.root_quat_w[0].cpu().tolist())})

    def after_physics(self,k,step,sub,index,dt,settling=False):
        super().after_physics(k,step,sub,index,dt,settling)
        if settling or (k+1)%round(self.turn_cfg['detail_contact_period_s']/dt):return
        for w,view in list(self.detail_views.items()):
            try:
                # The two APIs share count/start buffers: copy ALL outputs before the next getter.
                force,point,normal,separation,counts,starts=[x.cpu().numpy().copy() for x in view.get_contact_data(dt)]
                n=int(counts[0,0]);start=int(starts[0,0]);capacity=len(force)
                if start<0 or n<0 or start+n>capacity:raise ValueError('Contact buffer index overflow')
                summed=np.zeros(3)
                for i in range(start,start+n):
                    scalar=float(force[i,0]);summed+=scalar*normal[i]
                    self.detail.append(dict(time_s=(k+1)*dt,wheel=w,kind='normal_contact',local_index=i-start,
                        force_n=scalar,fx_n=scalar*float(normal[i,0]),fy_n=scalar*float(normal[i,1]),fz_n=scalar*float(normal[i,2]),
                        x_m=float(point[i,0]),y_m=float(point[i,1]),z_m=float(point[i,2]),separation_m=float(separation[i,0])))
                matrix=view.get_contact_force_matrix(dt).cpu().numpy().copy()[0,0]
                raw=np.array([self.last[w][f'contact_f{c}_n'] for c in 'xyz'])
                ff,fp,fc,fs=[x.cpu().numpy().copy() for x in view.get_friction_data(dt)]
                nf,st=int(fc[0,0]),int(fs[0,0])
                if st<0 or nf<0 or st+nf>len(ff):raise ValueError('Friction buffer index overflow')
                for i in range(st,st+nf):
                    self.detail.append(dict(time_s=(k+1)*dt,wheel=w,kind='friction_anchor',local_index=i-st,
                        force_n=float(np.linalg.norm(ff[i])),fx_n=float(ff[i,0]),fy_n=float(ff[i,1]),fz_n=float(ff[i,2]),
                        x_m=float(fp[i,0]),y_m=float(fp[i,1]),z_m=float(fp[i,2]),separation_m=''))
                self.contact_summary.append(dict(time_s=(k+1)*dt,wheel=w,normal_count=n,friction_anchor_count=nf,
                    capacity=capacity,capacity_reached=int(start+n>=capacity or st+nf>=len(ff)),
                    normal_matrix_error_n=float(np.linalg.norm(summed-matrix)),
                    normal_unfiltered_error_n=float(np.linalg.norm(summed-raw)),
                    friction_sum_x_n=float(ff[st:st+nf,0].sum()),friction_sum_y_n=float(ff[st:st+nf,1].sum()),
                    dt_s=dt,sensor_count=view.sensor_count,filter_count=view.filter_count))
            except Exception as e:
                self.contact_errors.append(dict(wheel=w,time_s=(k+1)*dt,error=repr(e)))
                del self.detail_views[w]

    def snapshot(self,t,ramp):
        servo=self.robot.actuators['wheels']
        self.execution.write(json.dumps(dict(time_s=t,root=self.robot.data.root_state_w[0].cpu().tolist(),
            joints=self.robot.data.joint_vel[0].cpu().tolist(),integral=servo.integral[0].cpu().tolist(),
            torque=servo.torque_state[0].cpu().tolist(),ramp=ramp.tolist()))+'\n')

    def flush(self):
        super().flush()
        for stream in (self.mapping,self.detail,self.contact_summary):stream.flush()
        self.execution.flush()

    def close(self):
        super().close()
        for stream in (self.mapping,self.detail,self.contact_summary):stream.close()
        self.execution.close()
        (self.output/'contact_capability.json').write_text(json.dumps(dict(errors=self.contact_errors,
            detail_sample_period_s=self.turn_cfg['detail_contact_period_s'],aggregate_period_s=.0005,
            source='PhysX tensor API get_contact_data/get_friction_data(dt); last completed step, N, world coordinates',
            limits='No persistent contact ID, no material-specific tire patch truth. Friction anchors are solver outputs. Detailed10ms samples cannot resolve sub-ms spikes.'),indent=2))
