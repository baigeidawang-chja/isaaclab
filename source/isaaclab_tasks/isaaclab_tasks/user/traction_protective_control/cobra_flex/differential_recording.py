"""Additional read-only PI and whole-articulation diagnostics for4A-1."""
import numpy as np
from .turning_recording import TurningRecorder, rotate
from .recording import CsvStream


class DifferentialRecorder(TurningRecorder):
    def __init__(self,*args):
        super().__init__(*args)
        self.airborne=self.robot.is_fixed_base
        self.pi_held={}
        self.theoretical=np.zeros(4)
        view=self.robot.root_physx_view
        self.masses=view.get_masses()[0].cpu().numpy().copy()
        self.inertias=view.get_inertias()[0].cpu().numpy().copy().reshape(-1,3,3)
        self.bodies_log=CsvStream(self.output/'body_states.csv')

    def before_write(self):
        super().before_write()
        servo=self.robot.actuators['wheels'];p=servo.cfg.parameters
        for i,w in enumerate(self.joints):
            row=self.pre[w]
            if row['servo_updated']:
                err=row['target_speed_rad_s']-row['pre_speed_rad_s']
                self.pi_held[w]=dict(servo_error_rad_s=err,pi_p_nm=p['kp_nm_per_rad_s']*err)
            row.update(self.pi_held[w],theoretical_target_rad_s=float(self.theoretical[i]))

    def physics_extra(self,w,row):
        result=super().physics_extra(w,row)
        p=self.robot.actuators['wheels'].cfg.parameters
        dt=self.robot.actuators['wheels'].cfg.physics_dt_s
        updated=row['servo_updated']
        result.update(pi_error_increment_nm=dt*p['ki_nm_per_rad']*row['servo_error_rad_s'] if updated else 0.,
            pi_aw_increment_nm=dt*(row['limited_torque_nm']-row['requested_torque_nm'])/p['antiwindup_time_s'] if updated else 0.,
            instantaneous_error_rad_s=row['target_speed_rad_s']-row['pre_speed_rad_s'])
        return result

    def truth_extra(self):
        result=super().truth_extra()
        d=self.robot.data
        positions=d.body_com_pos_w[0].cpu().numpy()
        velocities=d.body_com_lin_vel_w[0].cpu().numpy()
        angular=d.body_com_ang_vel_w[0].cpu().numpy()
        quats=d.body_com_quat_w[0].cpu().numpy()
        center=np.average(positions,axis=0,weights=self.masses)
        v=np.average(velocities,axis=0,weights=self.masses)
        momentum=np.zeros(3)
        for i in range(len(self.masses)):
            R=np.column_stack([rotate(quats[i],e) for e in np.eye(3)])
            momentum+=R@self.inertias[i]@R.T@angular[i]+np.cross(positions[i]-center,self.masses[i]*(velocities[i]-v))
        result.update({f'system_com_{k}_m':float(x) for k,x in zip('xyz',center)})
        result.update({f'system_v{k}_m_s':float(x) for k,x in zip('xyz',v)})
        result.update({f'system_H{k}_kg_m2_s':float(x) for k,x in zip('xyz',momentum)})
        self._body_cache=(positions,velocities,angular,quats)
        return result

    def after_physics(self,k,step,sub,index,dt,settling=False):
        super().after_physics(k,step,sub,index,dt,settling)
        if settling or (k+1)%round(.01/dt):return
        positions,velocities,angular,quats=self._body_cache
        for i,name in enumerate(self.robot.body_names):
            self.bodies_log.append(dict(time_s=(k+1)*dt,body=name,mass_kg=float(self.masses[i]),
                **{f'com_{a}_m':float(v) for a,v in zip('xyz',positions[i])},
                **{f'v{a}_m_s':float(v) for a,v in zip('xyz',velocities[i])},
                **{f'omega_{a}_rad_s':float(v) for a,v in zip('xyz',angular[i])},
                **{f'q{a}':float(v) for a,v in zip('wxyz',quats[i])}))

    def flush(self):
        super().flush();self.bodies_log.flush()

    def close(self):
        super().close();self.bodies_log.close()
