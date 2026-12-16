"""Twenty review figures; native acceptance stays separate from plot decimation."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_cobra_torque_capacity import HISTORY,save,task,digest
from protocol import WHEELS

CASES=['E02','E03','E04','E05']
COLORS=dict(zip(CASES,['#426b9b','#c86f2b','#238b75','#a44c7c']))
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':7,
                     'axes.grid':True,'grid.alpha':.22,'pdf.fonttype':42})


def main(root):
    folder=root/'figures';folder.mkdir(exist_ok=True);manifest=[]
    table=pd.read_csv(root/'review_core_table.csv').set_index('case')
    series={c:pd.read_csv(root/'analysis'/c/'timeseries_10ms.csv') for c in CASES}
    moment={c:pd.read_csv(root/'analysis'/c/'contact_moments_10ms.csv').groupby('time_s').sum(numeric_only=True).reset_index() for c in CASES}
    schedules=task.schedule('E03');ph={p['name']:p for p in schedules['phases']};on=ph['turn_in']['start_s'];off=ph['turn_out']['end_s']
    recovery=pd.read_csv(root/'recovery_events.csv');response=pd.read_csv(root/'turning_response.csv')
    def finish(fig,name,title,note='45.35s; one run/cap; E04/E05 identical traces; 0.5ms physics/1ms servo; plotted10ms unless native'):
        fig.suptitle(title,fontsize=12);fig.supxlabel(note,fontsize=8)
        fig.tight_layout(rect=[0,.025,1,.95]);fig.savefig(folder/(name+'.png'),dpi=300);fig.savefig(folder/(name+'.pdf'))
        manifest.append(dict(name=name,png_sha256=digest(folder/(name+'.png')),pdf_sha256=digest(folder/(name+'.pdf'))));plt.close(fig)
    def panels():return plt.subplots(2,2,figsize=(12,7),sharex=True)
    def decorate(ax,c,unit,xlabel='Formal time (s)'):
        ax.set_title(f'{c}: T0={table.loc[c,"cap_nm"]:.3f} N m');ax.set_ylabel(unit);ax.set_xlabel(xlabel)
    fig,ax=plt.subplots(figsize=(11,4));ax.axis('off')
    values=[[c,f'{table.loc[c,"cap_nm"]:.3f}', 'historical, read-only' if c=='E02' else 'one new start',
             '.15 m/s / +1.2 rad/s','0.5 / 1 / 50 ms','same USD / dry .8,.6'] for c in CASES]
    tt=ax.table(cellText=values,colLabels=['Case','T0 (N m)','Evidence','Reference','Physics/servo/control','Frozen scene'],loc='center',cellLoc='center')
    tt.auto_set_font_size(False);tt.set_fontsize(9);tt.scale(1,2)
    finish(fig,'01_matrix','Absolute capacity: exactly three new physical runs','All other actuator, geometry, contact, initialization and clock parameters fixed')
    fig,axes=plt.subplots(1,2,figsize=(12,5));w=np.linspace(-22,22,1000)
    for c in CASES:
        cap=table.loc[c,'cap_nm'];u,l=task.previous.bounds(w,cap)
        axes[0].plot(w,u,color=COLORS[c],label=c);axes[0].plot(w,l,color=COLORS[c])
    axes[0].set(xlabel='Wheel angular speed (rad/s)',ylabel='Dynamic torque bounds (N m)');axes[0].legend()
    theory=pd.read_csv(root/'quasistatic_theory.csv');axes[1].plot(theory.mu,theory.balance_nm,'ko-',label='Symmetric friction-circle capacity')
    for c in CASES:axes[1].axhline(table.loc[c,'cap_nm'],color=COLORS[c],label=c)
    axes[1].set(xlabel='Assumed friction coefficient',ylabel='Per-wheel capacity (N m)');axes[1].legend()
    finish(fig,'02_capacity_theory','Four-quadrant envelope and ideal balance','R=.03725m, L=.154m, physical B=.153m; not a measured breakaway threshold')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,c in zip(axes,['G-L03','G-L12']):
        x=pd.read_csv(root/(c+'_pi_buildup.csv'));mask=(x.time_s>=on)&(x.time_s<=off)
        for col,label in [('request_half_nm','P+I request'),('p_half_nm','P'),('i_half_nm','I')]:ax.plot(x.time_s[mask]-on,x.loc[mask,col],label=label)
        for cap in (.08,.1,.125,.15):
            ax.axhline(cap,lw=.7,ls=':',color='gray');ax.text(.98,cap,f'{cap:g}',fontsize=7,
                transform=ax.get_yaxis_transform(),ha='right',va='bottom')
        ax.set(title=c,xlabel='Time from turn-in (s)',ylabel='Differential half-torque (N m)');ax.legend(loc='upper left')
    finish(fig,'03_pi_buildup','PI request buildup with actual packet quantization and ramp','Counterfactual equal side speed; no saturation/AW; zero differential initial integral; NOT motor output')
    fig,ax=plt.subplots(figsize=(10,5));b=pd.read_csv(root/'pi_buildup_analysis.csv');ax.bar(b.case,b.peak_request_half_nm,color=['#426b9b','#c86f2b','#238b75','#238b75','#238b75'])
    for cap in (.08,.1,.125,.15):ax.axhline(cap,lw=.8,ls=':',label=f'Capacity {cap:g} N m')
    for i,v in enumerate(b.peak_request_half_nm):ax.text(i,v+.007,f'{v:.4f}',ha='center')
    ax.set(ylabel='Maximum unsaturated differential request (N m)');ax.legend(loc='upper right')
    finish(fig,'04_normal90_vs_long','Normal90-degree clocks cannot be inferred from long high-yaw plateaus','Actual .1rpm quantization,50ms averaged reference and1ms ramp; targets never replaced by an ideal step')
    fig,axes=panels()
    for ax,c in zip(axes.flat,CASES):
        x=series[c];t=x.post_time_s
        for wi,wheel in enumerate(WHEELS):ax.plot(t,x[wheel+'_post_speed_rad_s'],lw=.65,label=wheel.replace('front_','F').replace('rear_','R'))
        for wheel in WHEELS[:2]:ax.plot(t,x[wheel+'_message_target_rad_s'],'k--',lw=.8)
        decorate(ax,c,'Wheel speed (rad/s)');ax.legend(ncol=2)
    finish(fig,'05_wheel_speeds','Wheel commands and actual wheel speeds')
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for c in CASES:
        x=series[c];axes[0].plot(x.post_time_s,x.actual_diff_rad_s,color=COLORS[c],label=c)
        m=(x.post_time_s>ph['steady_turn']['start_s'])&(x.post_time_s<=ph['steady_turn']['end_s'])
        axes[1].plot(x.post_time_s[m],x.diff_ratio[m]*100,color=COLORS[c],label=c)
    axes[0].plot(x.post_time_s,x.target_diff_rad_s,'k--',label='Packet target');axes[0].set_ylabel('Right-left speed (rad/s)');axes[0].legend(ncol=5)
    axes[1].set(xlabel='Formal time (s)',ylabel='Steady-platform signed differential ratio (%)')
    finish(fig,'06_differential','Differential response; no absolute-value reinterpretation')
    fig,axes=panels()
    for ax,c in zip(axes.flat,CASES):
        x=series[c];ax.plot(x.post_time_s,x.body_yaw_rate_rad_s,color=COLORS[c],label='Actual yaw')
        ax.plot(x.post_time_s,x.reference_yaw_rate_rad_s,'k--',label='Reference')
        hits=response[(response.case==c)&(response.kind=='yaw')]
        for r in hits.to_dict('records'):
            if pd.notna(r['confirm_s']):ax.axvline(r['confirm_s'],ls=':',lw=.8,label=f"{r['fraction']*100:g}% confirm")
        decorate(ax,c,'Yaw rate (rad/s)');ax.legend()
    finish(fig,'07_yaw_response','Yaw response;10/50/90% requires150ms consecutive native samples')
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for c in CASES:
        x=series[c];axes[0].plot(x.post_time_s,x.body_vx_m_s,color=COLORS[c],label=c);axes[1].plot(x.post_time_s,x.body_vy_m_s,color=COLORS[c])
    axes[0].plot(x.post_time_s,x.reference_speed_m_s,'k--',label='Reference');axes[0].legend(ncol=5)
    axes[0].set_ylabel('Body longitudinal speed (m/s)');axes[1].set(xlabel='Formal time (s)',ylabel='Body lateral speed (m/s)')
    finish(fig,'08_body_speeds','Longitudinal recovery and lateral motion')
    fig,axes=panels();_,v,y,path=task.previous.historical.reference_table('G-L12')
    for ax,c in zip(axes.flat,CASES):
        x=series[c];ax.plot(x.system_com_x_m-x.system_com_x_m.iloc[0],x.system_com_y_m-x.system_com_y_m.iloc[0],color=COLORS[c],label='Actual system COM')
        ax.plot(path[:,0],path[:,1],'k--',label='Clock reference');ax.set_aspect('equal',adjustable='box')
        decorate(ax,c,'Initial-frame Y (m)','Initial-frame X (m)');ax.set(xlim=(-.3,5.5),ylim=(-.4,1.9));ax.legend(loc='upper left')
    finish(fig,'09_xy_trajectory','Actual and reference trajectories, equal XY scales','No trajectory correction or yaw feedback; ideal clock reference is not actual travel')
    fig,axes=panels()
    for ax,c in zip(axes.flat,CASES):
        x=series[c];t=x.post_time_s
        for col,label in [('requested_half_nm','Request half'),('torque_half_nm','Submitted half'),('I_half_nm','Integral half'),('P_half_nm','P half'),('aw_cumulative_half_nm','AW accumulated half')]:ax.plot(t,x[col],label=label,lw=.9)
        run=(HISTORY if c=='E02' else root)/c
        raw=pd.read_csv(run/'physics_steps.csv',usecols=['post_time_s','wheel','limited_torque_nm'])
        raw=raw[np.isclose(raw.post_time_s/.01,np.rint(raw.post_time_s/.01),atol=1e-9)]
        limited=raw.pivot(index='post_time_s',columns='wheel',values='limited_torque_nm')[list(WHEELS)].to_numpy()
        ax.plot(t,task.previous.historical.half_difference(limited),ls='--',lw=.7,label='Limited half')
        ax.axhline(table.loc[c,'cap_nm'],color='k',ls=':',label='Capacity');decorate(ax,c,'Half(right-left) torque (N m)');ax.legend(ncol=2)
    finish(fig,'10_pi_aw_torque','PI, anti-windup and submitted torque; native recurrence audited separately')
    fig,axes=panels()
    for ax,c in zip(axes.flat,CASES):
        x=moment[c];ax.plot(x.time_s,x.drive_nm,label='Longitudinal drive');ax.plot(x.time_s,x.resist_nm,label='Lateral resistance');ax.plot(x.time_s,x.drive_nm+x.resist_nm,label='Sum',lw=.7)
        decorate(ax,c,'System-COM yaw moment (N m)');ax.legend()
    finish(fig,'11_contact_moments','Contact yaw moments about total five-body system COM','10ms instantaneous contact details; not full-rate impulse closure; motor internal reactions not added')
    fig,axes=panels()
    for ax,c in zip(axes.flat,CASES):
        x=series[c];t=x.post_time_s
        for w in WHEELS:ax.plot(t,x[w+'_longitudinal_mismatch_m_s'],lw=.6,label=w.replace('front_','F').replace('rear_','R'))
        lateral=np.sqrt(np.mean(np.column_stack([x[w+'_wheel_lateral_speed_m_s'] for w in WHEELS])**2,axis=1))
        ax.plot(t,lateral,'k',lw=.7,label='Lateral RMS');decorate(ax,c,'Wheel-ground speed difference (m/s)');ax.legend(ncol=2)
    finish(fig,'12_wheel_ground','Signed longitudinal mismatch and lateral scrub')
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    contacts=pd.read_csv(root/'contact_statistics.csv');z=contacts[contacts.phase=='whole']
    for i,w in enumerate(WHEELS):
        for j,c in enumerate(CASES):
            row=z[(z.case==c)&(z.wheel==w)].iloc[0]
            color=['#426b9b','#c86f2b','#238b75','#a44c7c'][i]
            axes[0,0].bar(j+(i-1.5)*.18,row.valid_fraction*100,width=.18,color=color,label=w if j==0 else None)
            axes[0,1].bar(j+(i-1.5)*.18,row.longest_low_s*1000,width=.18,color=color)
    axes[0,0].axhline(95,color='k',ls='--');axes[0,0].set_ylabel('Full-run valid N fraction (%)');axes[0,0].legend(ncol=2)
    axes[0,1].axhline(2,color='k',ls='--');axes[0,1].set_ylabel('Longest low-N gap (ms)')
    for ax in axes[0]:ax.set_xticks(range(4),CASES)
    for c in CASES:
        run=(HISTORY if c=='E02' else root)/c
        z=pd.read_csv(run/'physics_steps.csv',usecols=['post_time_s','wheel','contact_fz_n']);z=z[z.wheel=='front_left'].reset_index(drop=True)
        edges=np.diff(np.r_[False,z.contact_fz_n.to_numpy()<=.01,False].astype(int))
        starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
        worst=np.argmax(ends-starts);center=z.post_time_s.iloc[starts[worst]]
        z=z[abs(z.post_time_s-center)<=.025]
        axes[1,0].plot(z.post_time_s-center,z.contact_fz_n,color=COLORS[c],label=c,lw=.8)
        x=series[c];axes[1,1].plot(x.post_time_s,x.front_left_contact_fz_n,color=COLORS[c],lw=.5,label=c)
    axes[1,0].axhline(.01,color='k',ls=':')
    axes[1,0].set(xlabel='Time from first sample of longest FL gap (s), native',ylabel='FL vertical load (N)');axes[1,0].legend(ncol=2)
    axes[1,1].set(xlabel='Formal time (s),10ms overview',ylabel='FL vertical load (N)')
    finish(fig,'13_contact_quality','Whole-run contact gate retains stationary failures')
    fig,axes=panels()
    for ax,c in zip(axes.flat,CASES):
        hits=response[(response.case==c)&(response.kind=='differential')&(response.fraction==.1)]
        if hits.first_s.isna().all():
            ax.axis('off');ax.text(.5,.5,c+': NA, no sustained10% differential onset',ha='center',transform=ax.transAxes);continue
        event=hits.first_s.iloc[0];file=root/'analysis'/c/'differential_0.1_native_truth.csv';z=pd.read_csv(file)
        ax.plot(z.post_time_s-event,z.body_yaw_rate_rad_s,color=COLORS[c],label='Yaw(rad/s)')
        rr=pd.read_csv(root/'analysis'/c/'differential_0.1_native_wheels.csv');rr=rr[rr.wheel=='front_right']
        ax.plot(rr.post_time_s-event,rr.submitted_torque_nm,label='FR torque(N m)');ax.axvline(0,color='k',ls=':')
        ax.set(title=f'{c}: differential10% onset {event:.4f}s',xlabel='Time relative to onset (s)',ylabel='Yaw / torque (labelled units)');ax.legend()
    finish(fig,'14_onset_native','Native-resolution initial motion evidence; absent events stay NA','0.5ms raw samples around first sustained10% DIFFERENTIAL onset, not yaw10%; yaw response is independently audited')
    fig,axes=panels()
    for ax,c in zip(axes.flat,CASES):
        x=series[c];m=(x.post_time_s>off-.5)&(x.post_time_s<ph['deceleration']['start_s']);t=x.post_time_s[m]-off
        ax.plot(t,x.body_vx_m_s[m]-.15,label='vx error(m/s)');ax.plot(t,x.body_yaw_rate_rad_s[m],label='yaw(rad/s)');ax.plot(t,x.actual_diff_rad_s[m],label='diff(rad/s)')
        r=recovery[(recovery.case==c)&(recovery.kind=='joint')].iloc[0]
        if pd.notna(r.confirm_s):ax.axvline(r.confirm_s-off,color='k',ls=':',label='First joint confirmation')
        ax.set(title=c,xlabel='Time from turn-out end (s)',ylabel='Signed response (labelled units)');ax.legend()
    finish(fig,'15_recovery','Withdrawal: first confirmation does not mean permanent recovery')
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for c in CASES:
        x=series[c];m=x.post_time_s>=off
        axes[0].plot(x.post_time_s[m]-off,x.I_half_nm[m],color=COLORS[c],label=c)
        axes[1].plot(x.post_time_s[m]-off,x.torque_half_nm[m],color=COLORS[c])
    axes[0].legend(ncol=4);axes[0].set_ylabel('Integral half-difference (N m)');axes[1].set(xlabel='Time since turn-out end (s)',ylabel='Submitted half-difference (N m)')
    finish(fig,'16_residual','Internal differential memory after withdrawal')
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for c in CASES:
        z=pd.read_csv(root/'numerics'/c/'worst_hold_raw.csv');peak=z.groupby('post_time_s').post_speed_rad_s.apply(lambda x:abs(x).max())
        center=peak.idxmax();axes[0,0].plot(peak.index-center,peak,color=COLORS[c],label=c,lw=.8)
        x=series[c];m=x.post_time_s>ph['final_hold']['start_s'];xx=x[m];heading=xx.heading_unwrapped_rad.iloc[0]
        disp=(xx.system_com_x_m-xx.system_com_x_m.iloc[0])*np.cos(heading)+(xx.system_com_y_m-xx.system_com_y_m.iloc[0])*np.sin(heading)
        axes[0,1].plot(xx.post_time_s-ph['final_hold']['start_s'],disp*1000,color=COLORS[c],label=c)
        axes[1,0].plot(xx.post_time_s-ph['final_hold']['start_s'],np.hypot(xx.body_vx_m_s,xx.body_vy_m_s),color=COLORS[c])
        r=table.loc[c];axes[1,1].bar(c,r.final_hold_max_recoil_m*1000,color=COLORS[c])
    axes[0,0].axhline(.2,color='k',ls='--');axes[0,0].set(xlabel='Relative to native worst peak (s)',ylabel='Max wheel speed magnitude (rad/s)');axes[0,0].legend(ncol=2)
    axes[0,1].set(xlabel='Time since final zero phase (s)',ylabel='Signed forward displacement (mm)');axes[0,1].legend(ncol=2)
    axes[1,0].set(xlabel='Time since final zero phase (s)',ylabel='Planar body speed (m/s)');axes[1,1].set_ylabel('Maximum recoil in zero phase (mm)')
    finish(fig,'17_holding','Wheel-local peaks and actual body recoil are distinct','Zero phase follows2s smooth deceleration; not directly comparable to node1 abrupt braking distance')
    fig,axes=panels()
    for ax,c in zip(axes.flat,CASES):
        x=series[c];run=(HISTORY if c=='E02' else root)/c;z=pd.read_csv(run/'deployment_observations.csv')
        enc=z[[w+'_encoder_rad_s' for w in WHEELS]].to_numpy();received=2*task.previous.historical.half_difference(enc)
        ax.plot(x.post_time_s,x.actual_diff_rad_s,color=COLORS[c],lw=.7,label='True diff(10ms view)')
        fifty=np.isclose(x.post_time_s/.05,np.rint(x.post_time_s/.05),atol=1e-9)
        ax.scatter(x.post_time_s[fifty],x.actual_diff_rad_s[fifty],s=2,color=COLORS[c],label='Truth50ms samples')
        ax.step(z.observation_time_s,received,where='post',color='k',lw=.6,label='Received asynchronous diff')
        ax.plot(z.observation_time_s,z.imu_yaw_rate_rad_s,color='#ac5f24',lw=.7,label='Received IMU yaw')
        decorate(ax,c,'Angular rate (rad/s)');ax.legend()
    finish(fig,'18_deployment','Truth and causal received signals are not synchronous measurements','Held wheel samples retain their timestamps; all actual Iq invalid; no online classifier implemented')
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for ax,col,scale,label in [(axes[0,0],'last2_diff_ratio',100,'Last2s differential (%)'),(axes[0,1],'last2_signed_yaw_ratio',100,'Last2s yaw (%)'),
                              (axes[1,0],'last2_vx_m_s',1,'Last2s longitudinal speed (m/s)')]:
        ax.bar(CASES,[table.loc[c,col]*scale for c in CASES],color=[COLORS[c] for c in CASES]);ax.set_ylabel(label)
    axes[1,1].axis('off');labels=[[c,table.loc[c,'category'],str(table.loc[c,'stable_gate']),str(table.loc[c,'contact_pass']),
        'NA' if pd.isna(table.loc[c,'stop_hold_after_confirmation']) else str(table.loc[c,'stop_hold_after_confirmation'])] for c in CASES]
    tt=axes[1,1].table(cellText=labels,colLabels=['Case','Class','Stable','Contact','Hold'],loc='center',cellLoc='center');tt.auto_set_font_size(False);tt.set_fontsize(9);tt.scale(1,1.8)
    finish(fig,'19_summary','Separate motion, contact and holding conclusions; no hardware certification',
        'Hold NA: no first confirmation, NOT a pass; E04/E05 same trajectory; stable low yaw is not1.2rad/s tracking')
    fig,axes=plt.subplots(1,2,figsize=(12,5));q=pd.read_csv(root/'straight_data_qualification.csv');ss=json.loads((root/'straight_qualification_summary.json').read_text())
    axes[0].bar(list(ss['classes']),list(ss['classes'].values()),color=['#238b75','#426b9b','#a2a4a7','#c86f2b','#a44c7c'])
    axes[0].set(xlabel='Purpose classes (overlap allowed)',ylabel='Physical runs')
    for i,(k,v) in enumerate(ss['classes'].items()):axes[0].text(i,v+2,str(v),ha='center')
    axes[1].axis('off');axes[1].text(.03,.85,f"Physical runs: {ss['physical_runs']}\nDistinct recorded trajectories: {ss['unique_recorded_trajectories']}\nQualified normal runs: {ss['direct_normal_count']}\nFully qualified low-traction pairs: {ss['fully_qualified_oil_pair_count']}\nIndependent blind holdouts: 0\n\nUsed-in-design data remain development evidence.\nFull-run contact failures are not normal training data.\nNo new straight or slope physics in this audit.",va='top',linespacing=1.8)
    finish(fig,'20_history_qualification','Historical straight-data qualification and evidence gaps','Counts are complete physical runs, not samples/phases; aliases deduplicated; deterministic repeats separately marked')
    save(root/'figure_manifest.json',manifest)
    print('FIGURES',len(manifest),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
