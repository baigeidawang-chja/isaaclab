"""Seventeen4A1 scientific figures, raw/explicitly decimated measured signals."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Arc
from run_cobra_differential_diagnosis import task,save,digest

plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.22,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight'})
W=['front_left','front_right','rear_left','rear_right'];short=['FL','FR','RL','RR']
colors=['#1874a1','#d15131','#1c8b65','#a2478b']


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    output=root/'figures';output.mkdir(exist_ok=True)
    cases=[c for c in task.settings()['order'] if (root/'analysis'/c/'summary.json').exists()]
    data={c:pd.read_csv(root/'analysis'/c/'timeseries_10ms.csv') for c in cases}
    moment={c:pd.read_csv(root/'analysis'/c/'contact_moments_10ms.csv').groupby('time_s').sum(numeric_only=True).reset_index()
            for c in cases if (root/'analysis'/c/'contact_moments_10ms.csv').exists()}
    summary=pd.read_csv(root/'summary.csv');phase=pd.read_csv(root/'phase_metrics.csv');response=pd.read_csv(root/'response_events.csv')
    caps=pd.read_csv(root/'cap_time_estimates.csv')
    s=task.schedule('G-L03');ph={x['name']:x for x in s['phases']}
    start,end=ph['steady_turn']['start_s'],ph['steady_turn']['end_s'];saved=[]
    def axes(n,title,cols=1,raw=False):
        fig,ax=plt.subplots(n,cols,figsize=(12,3.1*n),squeeze=False,layout='constrained')
        sampling='Raw0.5ms samples' if raw else 'Time-series:10ms subsamples, no smoothing; metrics:raw0.5ms'
        fig.suptitle(title+'\n4A-1 | physics0.5ms / servo1ms / control50ms | each case n=1\n'+sampling,fontsize=11)
        return fig,ax.ravel()
    def clock(ax):
        ax.axvspan(start,end,color='#b7bec6',alpha=.12)
        for t in (ph['turn_in']['start_s'],start,end,ph['turn_out']['end_s'],ph['deceleration']['start_s'],ph['final_hold']['start_s']):
            ax.axvline(t,color='.6',lw=.6,ls=':')
        ax.set_xlabel('Formal physical time (s)')
    def events(ax,case):
        notes=[]
        for kind,color in [('differential','#1c8b65'),('yaw','#a2478b')]:
            rows=response[(response.case==case)&(response.kind==kind)&(response.fraction==.1)]
            value=rows.first_s.iloc[0] if len(rows) else np.nan
            notes.append(kind+' t10: '+('NA' if pd.isna(value) else f'{value:.3f}s'))
            if pd.notna(value):ax.axvline(value,color=color,ls='-.',lw=.8,label=kind+' t10 (150ms dwell)')
        values=caps.loc[caps.case==case,'actual_first_limit_s'].dropna()
        if len(values):
            value=values.min()+ph['turn_in']['start_s']
            ax.axvline(value,color='#aa7421',ls='--',lw=.8,label='first torque limit')
            notes.append(f'first limit: {value:.3f}s')
        else:notes.append('first limit: NA')
        ax.set_title(case+' | '+', '.join(notes),loc='left',fontsize=8)
    def finish(fig,name,items):
        for ax in fig.axes:
            handles,labels=ax.get_legend_handles_labels()
            if handles:ax.legend(loc='best',fontsize=8,ncol=2,framealpha=.8)
        fig.savefig(output/(name+'.png'),dpi=300);fig.savefig(output/(name+'.pdf'));plt.close(fig)
        source='Raw0.5ms physics samples' if name.startswith('18_') else 'Measured10ms diagnostic series unless labeled schematic or window statistics; acceptance uses raw0.5ms'
        saved.append(dict(name=name,cases=items,png_sha256=digest(output/(name+'.png')),source=source))
    fig,ax=plt.subplots(figsize=(11,7),layout='constrained');ax.set_aspect('equal');ax.grid(False)
    ax.add_patch(Rectangle((-.055,-.10),.11,.20,fc='#e9edf0',ec='.4'))
    # Screen right is body -y when body +x points upward.
    for x,y,label in [(-.0765,.077,'FL'),(.0765,.077,'FR'),(-.0765,-.077,'RL'),(.0765,-.077,'RR')]:
        ax.add_patch(Rectangle((x-.01,y-.025),.02,.05,fc='#455563'));ax.text(x+(.017 if x>0 else -.017),y+.012,label,ha='left' if x>0 else 'right')
        fx=.035 if x>0 else -.035;fy=.035 if y>0 else -.035
        ax.annotate('',(x,y+fx),(x,y),arrowprops=dict(arrowstyle='->',color='#cf432d',lw=2))
        ax.annotate('',(x+fy,y),(x,y),arrowprops=dict(arrowstyle='->',color='#1677a4',lw=2))
    ax.plot(0,0,'ko');ax.text(.003,.004,'system COM')
    ax.annotate('',(0,.17),(0,.12),arrowprops=dict(arrowstyle='->'))
    ax.text(.012,.14,'body +x / forward',va='center')
    ax.text(.13,0,'body +y = left\nred: longitudinal drive\nblue: lateral resistance\n\nMdrive = -sum(y Fx)\nMresist = sum(x Fy)\n\nShared friction circle:\nFx^2 + Fy^2 <= (mu N)^2',va='center')
    ax.set_xlim(-.18,.4);ax.set_ylim(-.17,.2);ax.set_xticks([]);ax.set_yticks([])
    ax.set_title('01 | Schematic force directions for positive yaw; not measured forces\nRigid five-body model; L=0.154m, physical B=0.153m, mapping B=0.159m')
    finish(fig,'01_force_schematic',[])
    fig,aa=axes(2,'02 | Identical targets: airborne versus grounded')
    for ax,code in zip(aa,('L03','L12')):
        for group,ls in [('A','--'),('G','-')]:
            c=group+'-'+code
            if c not in data:continue
            x=data[c]
            for w,label,color in zip(W,short,colors):ax.plot(x.post_time_s,x[w+'_post_speed_rad_s'],ls,color=color,lw=.8,label=c+' '+label)
        ax.set_ylabel('Wheel speed (rad/s)');clock(ax)
    finish(fig,'02_air_ground_wheels',list(data))
    fig,aa=axes(4,'03 | Left/right mean wheel response at fixed0.15m/s')
    for ax,code in zip(aa,('03','06','09','12')):
        c='G-L'+code
        if c not in data:continue
        x=data[c]
        for side,ww,color in [('left',[W[0],W[2]],'#1874a1'),('right',[W[1],W[3]],'#d15131')]:
            ax.plot(x.post_time_s,x[[w+'_post_speed_rad_s' for w in ww]].mean(axis=1),color=color,label=c+' '+side)
            ax.plot(x.post_time_s,x[[w+'_message_target_rad_s' for w in ww]].mean(axis=1),'--',color=color,label=side+' target')
        ax.set_ylabel('Mean wheel (rad/s)');clock(ax)
    finish(fig,'03_side_wheels',[c for c in data if c.startswith('G-L')])
    for num,name,column,ylabel in [('04','differential','actual_diff_rad_s','Right-left (rad/s)'),('05','ratio','diff_ratio','Signed actual / target'),('06','yaw','body_yaw_rate_rad_s','Yaw rate (rad/s)')]:
        fig,aa=axes(2,num+' | Command and response; signed, no absolute-value masking',cols=2)
        for row,side in enumerate(('L','R')):
            ax=aa[2*row];zoom=aa[2*row+1]
            for code,color in zip(('03','06','09','12'),colors):
                c='G-'+side+code
                if c not in data:continue
                x=data[c];ax.plot(x.post_time_s,x[column],color=color,lw=.9,label=c)
                keep=(x.post_time_s>=start)&(x.post_time_s<=end) if name=='ratio' else np.ones(len(x),bool)
                zoom.plot(x.post_time_s[keep],x[column][keep],color=color,lw=.8,label=c)
                if name!='ratio':ax.plot(x.post_time_s,x['target_diff_rad_s' if name=='differential' else 'reference_yaw_rate_rad_s'],'--',color=color,alpha=.5,lw=.7)
            ax.set_ylabel(ylabel);clock(ax)
            if name=='ratio':ax.set_title('Zero target: NA; perfect tracking = 1',loc='left',fontsize=8)
            zoom.set_ylabel(ylabel);zoom.set_title('Registered platform only (independent scale)' if name=='ratio' else 'Actual response only (independent vertical scale)',fontsize=9);clock(zoom)
            if name=='ratio':zoom.set_xlim(start,end)
        finish(fig,num+'_'+name,[c for c in data if c.startswith('G-')])
    fig,aa=axes(3,'07 | Ground trajectories and small residual motion; no90degree target',cols=2)
    for j,side in enumerate(('L','R')):
        ax=aa[j]
        for code,color in zip(('03','06','09','12'),colors):
            c='G-'+side+code
            if c not in data:continue
            x=data[c];ax.plot(x.system_com_x_m,x.system_com_y_m,color=color,label=c)
            aa[2+j].plot(x.post_time_s,1000*(x.system_com_y_m-x.system_com_y_m.iloc[0]),color=color,label=c)
            aa[4+j].plot(x.post_time_s,np.rad2deg(x.heading_unwrapped_rad-x.heading_unwrapped_rad.iloc[0]),color=color,label=c)
        ax.set_xlabel('System COM world x (m)');ax.set_ylabel('System COM world y (m)');ax.set_aspect('equal',adjustable='datalim')
        aa[2+j].set_ylabel('Lateral displacement (mm)');clock(aa[2+j])
        aa[4+j].set_ylabel('Unwrapped heading change (deg)');clock(aa[4+j])
    finish(fig,'07_xy',[c for c in data if c.startswith('G-')])
    fig,aa=axes(2,'08 | PI half(right-left): P, I, cumulative anti-windup')
    for ax,c in zip(aa,('G-L03','G-L12')):
        if c not in data:continue
        x=data[c]
        for col in ('P_half_nm','I_half_nm','aw_cumulative_half_nm'):ax.plot(x.post_time_s,x[col],label=c+' '+col)
        if 'unconstrained_angle_integral_half_nm' in x:
            ax.plot(x.post_time_s,x.unconstrained_angle_integral_half_nm,'k:',lw=.8,label='angle integral: no AW / no actual diff')
        ax.set_ylabel('Torque (N m)');clock(ax);events(ax,c)
    finish(fig,'08_pi',['G-L03','G-L12'])
    fig,aa=axes(2,'09 | Side torque and speed-dependent bounds')
    for ax,c in zip(aa,('G-L03','G-L12')):
        if c not in data:continue
        x=data[c]
        for side,ww,color in [('left',[W[0],W[2]],'#1874a1'),('right',[W[1],W[3]],'#d15131')]:
            ax.plot(x.post_time_s,x[[w+'_submitted_torque_nm' for w in ww]].mean(axis=1),color=color,label=c+' '+side)
            for cap in ('dynamic_upper_nm','dynamic_lower_nm'):ax.plot(x.post_time_s,x[[w+'_'+cap for w in ww]].mean(axis=1),':',color=color,lw=.7)
        ax.plot(x.post_time_s,x.torque_half_nm,'k--',label='half difference');ax.set_ylabel('Torque (N m)');clock(ax);events(ax,c)
    finish(fig,'09_torque',['G-L03','G-L12'])
    fig,aa=axes(2,'10 | Contact moments about whole-system COM')
    for ax,c in zip(aa,('G-L03','G-L12')):
        if c not in moment:continue
        x=moment[c]
        ax.plot(x.time_s,x.drive_nm,label=c+' longitudinal',lw=.8);ax.plot(x.time_s,x.resist_nm,label='lateral',lw=.8)
        f=root/'analysis'/c/'force_estimates_10ms.csv'
        if f.exists():
            z=pd.read_csv(f);ax.plot(z.time_s,z.motor_estimate_yaw_nm,'k:',lw=.6,label='motor-inertia estimate')
        ax.set_ylabel('Yaw moment (N m)');clock(ax);events(ax,c)
    finish(fig,'10_contact_moments',['G-L03','G-L12'])
    fig,aa=axes(3,'11 | Net moment, angular momentum and yaw: sampling limits retained')
    for c in ('G-L03','G-L12'):
        if c not in moment:continue
        x=moment[c];z=data[c];h=pd.read_csv(root/'analysis'/c/'angular_momentum_windows.csv')
        aa[0].plot(x.time_s,x.drive_nm+x.resist_nm,label=c,lw=.7)
        aa[1].plot(h.end_s,h.residual_nm,label=c,lw=.8)
        aa[2].plot(z.post_time_s,z.body_yaw_rate_rad_s,label=c,lw=.8)
    for ax,label in zip(aa,('Net body-z moment (N m)','100ms closure residual (N m)','Actual yaw (rad/s)')):ax.set_ylabel(label);clock(ax)
    finish(fig,'11_momentum',['G-L03','G-L12'])
    fig,aa=axes(3,'12 | Normal loads and solver contact-point offsets')
    for ax,c in zip(aa[:2],('G-L03','G-L12')):
        if c not in data:continue
        x=data[c]
        for w,label,color in zip(W,short,colors):ax.plot(x.post_time_s,x[w+'_contact_fz_n'],label=c+' '+label,color=color,lw=.5)
        ax.set_ylabel('Normal force (N)');clock(ax)
    f=root/'contact_point_metrics.csv'
    if f.exists():
        x=pd.read_csv(f);x=x[(x.phase=='stationary')&(x.case=='G-L03')]
        aa[2].bar(x.wheel,1000*x.weighted_offset_y_m,color=colors);aa[2].axhline(10,color='.4',ls=':');aa[2].axhline(-10,color='.4',ls=':')
    aa[2].set_ylabel('Weighted lateral offset (mm)');aa[2].set_xlabel('Relative to each wheel center; nominal edges +/-10mm')
    finish(fig,'12_normal_points',['G-L03','G-L12'])
    fig,aa=axes(2,'13 | G-L12: wheel-ground longitudinal mismatch and lateral wheel-center motion')
    for ax,column in zip(aa,('longitudinal_mismatch_m_s','wheel_lateral_speed_m_s')):
        if 'G-L12' not in data:continue
        x=data['G-L12']
        for w,label,color in zip(W,short,colors):ax.plot(x.post_time_s,x[w+'_'+column],label=label,color=color,lw=.7)
        ax.set_ylabel('Longitudinal mismatch (m/s)' if column=='longitudinal_mismatch_m_s' else 'Wheel-center lateral speed (m/s)');clock(ax)
    finish(fig,'13_mismatch',['G-L12'])
    fig,aa=axes(2,'14 | Causal platform prefixes, not independent trials')
    for code,color in zip(('03','06','09','12'),colors):
        c='G-L'+code;x=phase[(phase.case==c)&phase.phase.str.startswith('prefix_')].copy()
        if not len(x):continue
        x['duration']=x.end_s-x.start_s;x=x.sort_values('duration')
        aa[0].plot(x.duration,x.signed_diff_ratio,'o-',color=color,label=c)
        aa[1].plot(x.duration,x.mean_yaw_rad_s,'o-',color=color,label=c)
    aa[0].set_ylabel('Prefix mean differential ratio');aa[1].set_ylabel('Prefix mean yaw (rad/s)')
    for ax in aa:ax.set_xlabel('Elapsed constant-demand time (s)')
    finish(fig,'14_prefixes',[c for c in data if c.startswith('G-L')])
    fig,aa=axes(3,'15 | Withdrawal: no PI reset; residual motion and torque')
    for c in ('G-L03','G-L12'):
        if c not in data:continue
        x=data[c];mask=x.post_time_s>=end-.5;t=x.post_time_s[mask]-ph['turn_out']['end_s']
        aa[0].plot(t,x.I_half_nm[mask],label=c);aa[1].plot(t,x.torque_half_nm[mask],label=c)
        aa[2].plot(t,x.body_yaw_rate_rad_s[mask],label=c)
    for ax,label in zip(aa,('Integral half difference (N m)','Submitted half difference (N m)','Actual yaw (rad/s)')):
        ax.set_ylabel(label);ax.set_xlabel('Time from end of yaw ramp-out (s)');ax.axvline(0,color='.4',ls=':')
    finish(fig,'15_withdrawal',['G-L03','G-L12'])
    fig,aa=axes(3,'16 | Last2s response and sustained response events; NA is not zero')
    g=summary[~summary.airborne];ticks=np.arange(len(g))
    for ax,col,label in zip(aa[:2],('last2_diff_ratio','last2_yaw_rad_s'),('Signed differential ratio','Actual yaw (rad/s)')):
        ax.bar(ticks,g[col],color='#1874a1');ax.set_xticks(ticks,g.case,rotation=35);ax.set_ylabel(label)
        for j,v in enumerate(g[col]):
            if pd.isna(v):ax.text(j,0,'NA',ha='center',va='bottom')
    ev=response[(response.kind=='yaw')&(response.fraction==.1)&response.case.str.startswith('G-')]
    for i,row in enumerate(ev.itertuples()):
        if pd.isna(row.latency_s):aa[2].text(i,.3,'NA',ha='center')
        else:aa[2].plot(i,row.latency_s,'o',color='#d15131')
    aa[2].set_xticks(np.arange(len(ev)),ev.case,rotation=35);aa[2].set_ylabel('Yaw t10 with150ms dwell (s)')
    finish(fig,'16_summary',g.case.tolist())
    fig,aa=axes(3,'17 | Historical4A versus4A1 shared command prefix')
    history=pd.read_csv(root/'history_audit'/'historical_timeseries_10ms.csv')
    prefixes=pd.read_csv(root/'prefix_audit.csv') if (root/'prefix_audit.csv').exists() else pd.DataFrame()
    for new,old,color in [('G-L03','D15-L','#1874a1'),('G-R03','D15-R','#d15131')]:
        if new not in data:continue
        x=data[new];h=history[history.case==old]
        for ax,nc,oc in zip(aa,('actual_diff_rad_s','I_half_nm','torque_half_nm'),('actual_diff','integral_half_nm','submitted_half_nm')):
            ax.plot(x.post_time_s,x[nc],color=color,label=new,lw=.9);ax.plot(h.time_s,h[oc],'--',color=color,label=old,lw=.8)
            ax.set_xlim(16,24);ax.set_xlabel('Formal physical time (s)')
            if len(prefixes) and (prefixes.case==new).any():
                common=prefixes.loc[prefixes.case==new,'common_command_end_s'].iloc[0]
                ax.axvline(common,color=color,ls=':',lw=.7,label='end of common command prefix')
    for ax,l in zip(aa,('Actual differential (rad/s)','Integral half difference (N m)','Torque half difference (N m)')):ax.set_ylabel(l)
    finish(fig,'17_historical_prefix',['D15-L','D15-R','G-L03','G-R03'])
    failed=summary[(~summary.airborne)&(summary.stop_hold_after_confirmation==False)]
    selected=['G-L03'] if 'G-L03' in failed.case.tolist() else []
    selected+=failed[~failed.case.isin(selected)].sort_values('stop_hold_exceedance_s',ascending=False).case.tolist()[:1]
    if selected:
        fig,aa=axes(3,'18 | Supplement: first post-confirmation hold exit, zero-speed commands',cols=len(selected),raw=True)
        for col,c in enumerate(selected):
            tr=pd.read_csv(root/c/'physics_truth.csv');wh=pd.read_csv(root/c/'physics_steps.csv')
            times=tr.post_time_s.to_numpy();sp=np.column_stack([wh.loc[wh.wheel==w,'post_speed_rad_s'].to_numpy() for w in W])
            confirm=summary.loc[summary.case==c,'stop_confirm_s'].iloc[0]
            bad=(np.hypot(tr.body_vx_m_s,tr.body_vy_m_s)>.01)|(abs(tr.body_yaw_rate_rad_s)>.05)|(abs(sp).max(axis=1)>.2)
            event=float(times[(times>=confirm)&bad][0]);mask=(times>=event-.25)&(times<=event+.25);relative=times[mask]-event
            for i,(w,label,color) in enumerate(zip(W,short,colors)):
                aa[col].plot(relative,sp[mask,i],label=label,color=color,lw=.7)
            aa[col].set_title(f'{c}, first exit at {event:.4f}s',fontsize=9);aa[col].set_ylabel('Raw wheel speed (rad/s)')
            aa[col].axhline(.2,color='.4',ls='--',lw=.7);aa[col].axhline(-.2,color='.4',ls='--',lw=.7)
            aa[len(selected)+col].plot(relative,np.hypot(tr.body_vx_m_s[mask],tr.body_vy_m_s[mask]),label=c,lw=.7)
            aa[len(selected)+col].axhline(.01,color='.4',ls='--',lw=.7);aa[len(selected)+col].set_ylabel('Planar body speed (m/s)')
            aa[2*len(selected)+col].plot(relative,tr.body_yaw_rate_rad_s[mask],label=c,lw=.7)
            aa[2*len(selected)+col].axhline(.05,color='.4',ls='--',lw=.7);aa[2*len(selected)+col].axhline(-.05,color='.4',ls='--',lw=.7)
            aa[2*len(selected)+col].set_ylabel('Body yaw rate (rad/s)')
            exported=tr.loc[mask,['post_time_s','body_vx_m_s','body_vy_m_s','body_yaw_rate_rad_s']].copy()
            for i,w in enumerate(W):exported[w+'_raw_wheel_rad_s']=sp[mask,i]
            exported.to_csv(root/(c+'_hold_exit_window.csv'),index=False)
        for ax in aa:ax.axvline(0,color='.5',ls=':');ax.set_xlabel('Time from first hold exit (s)')
        finish(fig,'18_raw_hold_exits',selected)
    save(output/'manifest.json',saved);print('FIGURES',len(saved),flush=True)

if __name__=='__main__':main()
