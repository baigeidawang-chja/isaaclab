"""Real-data4A PNG/PDF figures. Raw samples for wheel/contact extrema; no smoothing."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from analyze_cobra_dry_turning import read,task,WHEELS

COLORS=['#1870ad','#d16a19','#19806f','#aa3b75']


def phases(ax,case):
    p=task.schedule(case)['phases']
    for label,i in enumerate((3,4,5,7,8),1):
        ax.axvline(p[i]['start_s'],color='0.45',lw=.6,ls=':')
        ax.text(p[i]['start_s'],.02,str(label),transform=ax.get_xaxis_transform(),fontsize=6,color='.3')
    ax.set_xlabel('Task time [s]');ax.grid(alpha=.2)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--only',help='Regenerate one figure by filename stem, without physics')
    a=p.parse_args();root=a.root
    out=root/'figures';out.mkdir(exist_ok=True)
    metrics=pd.read_csv(root/'metrics.csv').set_index('case')
    cases=task.settings()['order'];series={k:pd.read_csv(root/'analysis'/k/'plot_series.csv') for k in cases}
    def save(fig,name,title):
        if a.only and name!=a.only:
            plt.close(fig)
            return
        fig.suptitle(title+'\n4A-v1 | physics0.5ms / servo1ms / control50ms | one run/case, repeat technical',fontsize=11)
        fig.text(.5,.005,'Time markers: 1 turn-in / 2 steady turn / 3 turn-out / 4 deceleration / 5 final hold. Raw physics extrema are not smoothed.',ha='center',fontsize=7)
        fig.tight_layout(rect=(0,.02,1,.94));fig.savefig(out/(name+'.png'),dpi=200);fig.savefig(out/(name+'.pdf'));plt.close(fig)
    def raw(case):
        df=pd.read_csv(root/case/'physics_steps.csv')
        return {w:df[df.wheel==w] for w in WHEELS}
    def grid_series(name,actual,ref,unit,title):
        fig,axes=plt.subplots(3,3,figsize=(13,9))
        for ax,k in zip(axes.flat,cases[:9]):
            x=series[k];ax.plot(x.post_time_s,x[ref],color='black',ls='--',label='reference')
            ax.plot(x.post_time_s,x[actual],color=COLORS[0],lw=1,label='actual')
            if name in ('04_speed','05_yaw'):
                ax.plot(x.post_time_s,x[ref]-x[actual],color=COLORS[2],ls=':',lw=.8,label='ref - actual')
            ax.set_title(k);ax.set_ylabel(unit);phases(ax,k)
        axes[0,0].legend(fontsize=8);save(fig,name,title)
    fig,ax=plt.subplots(figsize=(9,6))
    t,v,w,path=task.reference_table('D30-L');ax.plot(path[:,0],path[:,1],lw=2,label='Integrated smoothed50ms route')
    ax.scatter([0,path[-1,0]],[0,path[-1,1]],c=['#19806f','#aa3b75'],s=60)
    ax.add_patch(Rectangle((1.8,.7),.4,.5,fc='.9',ec='.5',ls='--'))
    ax.text(2.,.95,'Illustrative\nequipment\n(no collision)',ha='center',fontsize=9)
    ax.text(.15,.08,'2m approach includes acceleration',fontsize=9);ax.text(2.8,.5,'1m exit includes deceleration',rotation=90,fontsize=9)
    ax.annotate('Nominal steady radius0.50m',xy=(2.35,.2),xytext=(.6,1.3),arrowprops=dict(arrowstyle='->'))
    ax.set(xlabel='World X [m]',ylabel='World Y [m]',aspect='equal');ax.legend(loc='upper left')
    save(fig,'01_scene','Equivalent pump-room patrol, seamless flat plane; no actual obstacles')
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    for ax,speed in zip(axes,('15','30','40')):
        for side,col in zip(('S','L','R'),COLORS):
            k=f'D{speed}-{side}';x=series[k]
            ax.plot(x.reference_x_m,x.reference_y_m,ls='--',color=col,alpha=.6)
            ax.plot(x.relative_x_m,x.relative_y_m,color=col,label=k)
        ax.set_title(f'{int(speed)/100:.2f}m/s');ax.set(xlabel='Relative COM X [m]',ylabel='Relative COM Y [m]',aspect='equal');ax.legend()
    save(fig,'02_trajectories','Dashed: planned; solid: measured COM. Equal XY scales')
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for column,speed in enumerate(('15','30','40')):
        ax=axes[0,column]
        for side,sign in [('L',1),('R',-1)]:
            x=series[f'D{speed}-{side}'];ax.plot(x.relative_x_m,sign*x.relative_y_m,label=side if side=='L' else 'R mirrored')
        x=series[f'D{speed}-L'];ax.plot(x.reference_x_m,x.reference_y_m,'k--',label='mirrored reference')
        ax.set(xlabel='Relative X [m]',ylabel='Mirrored Y [m]',aspect='equal',title=f'D{speed}');ax.legend()
        ax=axes[1,column];left=series[f'D{speed}-L'];right=series[f'D{speed}-R']
        ax.plot(left.post_time_s,1000*(left.relative_y_m+right.relative_y_m),color=COLORS[2])
        ax.set_ylabel('L_y + R_y [mm]');phases(ax,f'D{speed}-L')
    save(fig,'03_mirror','Left/right reflection, not time-warped')
    grid_series('04_speed','body_vx_m_s','reference_speed_m_s','Body longitudinal speed [m/s]','Longitudinal response, all nine base cases')
    grid_series('05_yaw','body_yaw_rate_rad_s','reference_yaw_rate_rad_s','Yaw rate [rad/s]','Yaw response, no feedback correction')
    grid_series('06_heading','heading_unwrapped_rad','reference_heading_rad','Heading [rad]','Integrated heading, planned final turn +/-90deg')
    wheels=raw('D30-L');full=pd.read_csv(root/'D30-L'/'physics_truth.csv')
    for name,mode,title in [('07_wheels','wheel','D30-L four raw wheel speeds and ramped commands'),
                            ('08_torque','torque','D30-L actual submitted torque and held dynamic caps'),
                            ('09_contact','contact','D30-L raw aggregate normal contact, 0.5ms samples'),
                            ('10_mismatch','slip','D30-L wheel-center rolling mismatch and lateral motion, NOT contact-patch slip')]:
        fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True)
        for ax,wheel,col in zip(axes,WHEELS,COLORS):
            x=wheels[wheel];t=x.post_time_s
            if mode=='wheel':
                ax.plot(t,x.post_speed_rad_s,lw=.6,color=col,label='raw encoder truth')
                ax.plot(t,x.target_speed_rad_s,'k--',lw=.7,label='ramp target');ax.set_ylabel('rad/s')
            elif mode=='torque':
                ax.plot(t,x.submitted_torque_nm,color=col,lw=.5,label='submitted')
                ax.plot(t,x.dynamic_upper_nm,'k--',lw=.6,label='dynamic cap');ax.plot(t,x.dynamic_lower_nm,'k--',lw=.6)
                ax.set_ylabel('Torque [N m]')
            elif mode=='contact':
                ax.plot(t,x.contact_force_norm_n,color=col,lw=.4,label='normal resultant')
                ax.axhline(.01,color='black',ls='--',lw=.7,label='0.01N gate');ax.set_ylabel('Force [N]')
            else:
                ax.plot(t,x.longitudinal_mismatch_m_s,color=col,lw=.5,label='R*omega - center rolling speed')
                ax.plot(t,x.wheel_lateral_speed_m_s,color='black',lw=.5,label='center lateral speed');ax.set_ylabel('Speed [m/s]')
            ax.set_title(wheel,fontsize=9);phases(ax,'D30-L')
        axes[0].legend(loc='upper right',fontsize=8,ncol=2);save(fig,name,title)
    fig,axes=plt.subplots(4,1,figsize=(12,11))
    for ax,speed in zip(axes[:3],('15','30','40')):
        for side in ('S','L','R'):
            k=f'D{speed}-{side}';x=series[k];ax.plot(x.post_time_s,x.cross_track_m,label=k)
        ax.set_ylabel('Geometric cross-track [m]');phases(ax,f'D{speed}-S');ax.legend(ncol=3,fontsize=8)
    m=metrics.iloc[:9];axes[3].bar(m.index,m.exit_heading_error_deg,color=COLORS[0]);axes[3].set_ylabel('Exit heading error [deg]')
    save(fig,'11_task_error','Geometric nearest-path error is distinct from same-time position error')
    fig,axes=plt.subplots(1,2,figsize=(12,5));turn=metrics.loc[[k for k in cases[:9] if not k.endswith('S')]]
    for ax,cols,ylabel in [(axes[0],['vx_over_yaw_radius_m','circle_radius_m'],'Radius [m]'),
                           (axes[1],['apparent_track_m','apparent_front_track_m','apparent_rear_track_m'],'Apparent track [m]')]:
        positions=np.arange(len(turn))
        for col in cols:ax.plot(positions,turn[col],marker='o',label=col.replace('_m',''))
        for i,(k,r) in enumerate(turn.iterrows()):
            if not r.stable_turn:ax.text(i,.507 if ax==axes[0] else .16,'NA',ha='center')
        ax.axhline(.5 if ax==axes[0] else .159,color='black',ls='--',label='nominal mapping')
        if ax==axes[1]:ax.axhline(.153,color='.5',ls=':',label='physical track')
        ax.set_xticks(positions,turn.index,rotation=25);ax.set_xlim(-.5,len(turn)-.5)
        ax.set_ylabel(ylabel);ax.legend(fontsize=7)
    save(fig,'12_kinematics','Only entire preregistered steady windows passing stability gate; otherwise NA')
    deploy=pd.read_csv(root/'D30-L'/'deployment_observations.csv')
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True)
    axes[0].plot(full.post_time_s,full.body_yaw_rate_rad_s,lw=.7,label='truth yaw')
    axes[0].plot(deploy.observation_time_s,deploy.imu_yaw_rate_rad_s,'.',ms=2,label='received IMU');axes[0].set_ylabel('Yaw [rad/s]')
    axes[1].plot(wheels['front_left'].post_time_s,wheels['front_left'].post_speed_rad_s,lw=.6,label='FL physical truth')
    axes[1].step(deploy.observation_time_s,deploy.front_left_encoder_rad_s,where='post',lw=.7,label='FL received held')
    fresh=deploy.front_left_fresh==1;axes[1].scatter(deploy.observation_time_s[fresh],deploy.front_left_encoder_rad_s[fresh],s=7,label='fresh')
    axes[1].set_ylabel('Wheel [rad/s]')
    for wheel in WHEELS:axes[2].plot(deploy.observation_time_s,deploy[f'{wheel}_age_s'],lw=.7,label=wheel)
    axes[2].set_ylabel('Feedback age [s]')
    for ax in axes:phases(ax,'D30-L');ax.legend(fontsize=8,ncol=2)
    save(fig,'13_deployment','Causal driver observations; wheel update91ms, assumed timing; real Iq unavailable')
    fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True)
    for k in ('D30-L','D30-L-repeat'):
        x=series[k]
        for ax,col in zip(axes,('body_vx_m_s','body_yaw_rate_rad_s','relative_y_m')):ax.plot(x.post_time_s,x[col],label=k,lw=1)
    for ax,label in zip(axes,('Speed [m/s]','Yaw [rad/s]','World Y [m]')):ax.set_ylabel(label);phases(ax,'D30-L');ax.legend()
    save(fig,'14_repeat','Two technical runs, not independent random experiments')
    # One complete diagnostic sheet per run, with raw wheel extrema retained.
    for k in cases:
        x=series[k];w=raw(k);fig,axes=plt.subplots(3,2,figsize=(13,10))
        axes[0,0].plot(x.post_time_s,x.reference_speed_m_s,'k--',label='ref');axes[0,0].plot(x.post_time_s,x.body_vx_m_s,label='actual');axes[0,0].set_ylabel('Speed [m/s]')
        axes[0,1].plot(x.post_time_s,x.reference_yaw_rate_rad_s,'k--');axes[0,1].plot(x.post_time_s,x.body_yaw_rate_rad_s);axes[0,1].set_ylabel('Yaw [rad/s]')
        for wheel,col in zip(WHEELS,COLORS):
            z=w[wheel]
            for ax,key,unit in [(axes[1,0],'post_speed_rad_s','Wheel [rad/s]'),(axes[1,1],'submitted_torque_nm','Torque [N m]'),
                                 (axes[2,0],'contact_force_norm_n','Normal [N]'),(axes[2,1],'longitudinal_mismatch_m_s','Mismatch [m/s]')]:
                ax.plot(z.post_time_s,z[key],lw=.4,color=col,label=wheel);ax.set_ylabel(unit)
        for ax in axes.flat:phases(ax,k)
        axes[1,0].legend(fontsize=7,ncol=2);save(fig,'appendix_'+k,k+' full raw diagnostics; no smoothing')
    # Highest zero-force interval per wheel is shown at raw resolution, not50ms decimation.
    fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True)
    zero=wheels['front_left'].contact_force_norm_n.to_numpy()<=.01
    from analyze_cobra_dry_turning import spans
    starts,ends,duration=spans(zero,.0005)
    center=float(wheels['front_left'].post_time_s.iloc[starts[np.argmax(duration)]]) if len(starts) else task.schedule('D30-L')['phases'][4]['start_s']
    for wheel,col in zip(WHEELS,COLORS):
        x=wheels[wheel];mask=abs(x.post_time_s-center)<=.05
        for ax,key in zip(axes,('contact_force_norm_n','post_speed_rad_s','submitted_torque_nm')):ax.plot(x.post_time_s[mask],x[key][mask],'.-',ms=2,lw=.7,label=wheel,color=col)
    for ax,label in zip(axes,('Normal [N]','Wheel [rad/s]','Torque [N m]')):ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=4)
    axes[-1].set_xlabel('Task time [s]');save(fig,'15_contact_zoom','D30-L longest FL zero-force window, unsmoothed physics samples')

if __name__=='__main__':main()
