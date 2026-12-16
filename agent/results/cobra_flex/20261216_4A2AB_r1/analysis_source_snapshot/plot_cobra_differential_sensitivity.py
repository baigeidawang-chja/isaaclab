"""Twenty4A2AB figures; physical-time comparison, no smoothing or hidden failures."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_cobra_differential_diagnosis import DATA,task,digest,save
from run_cobra_differential_sensitivity import task as candidate

W=['front_left','front_right','rear_left','rear_right'];short=['FL','FR','RL','RR']
plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    hist=DATA/'cobra_flex_differential_diagnosis/20261215_4A1_r1'
    output=root/'figures';output.mkdir(exist_ok=True);saved=[]
    cases=['G-S00','G-L03','G-L12']+candidate.registry()['order']
    paths={c:(hist if c.startswith('G-') else root)/c for c in cases}
    analyses={c:root/('history_analysis' if c.startswith('G-') else 'analysis')/c for c in cases}
    x={c:pd.read_csv(analyses[c]/'timeseries_10ms.csv') for c in cases}
    meta={c:__import__('json').loads((paths[c]/'metadata.json').read_text()) for c in cases}
    summaries=pd.concat([pd.read_csv(root/'historical_recomputed_summary.csv'),pd.read_csv(root/'summary.csv')]).set_index('case')
    nums=pd.read_csv(root/'numerical_consistency.csv');wheel=pd.read_csv(root/'wheel_integrals.csv')
    contacts=pd.read_csv(root/'contact_statistics.csv');recovery=pd.read_csv(root/'recovery_events.csv')
    internal=pd.read_csv(root/'internal_recovery.csv');offset=pd.read_csv(root/'contact_offset_frames.csv')
    moment={c:pd.read_csv(analyses[c]/'contact_moments_10ms.csv').groupby('time_s').sum(numeric_only=True).reset_index() for c in cases}
    ph={p['name']:p for p in task.schedule('G-L03')['phases']};on=ph['turn_in']['start_s'];off=ph['turn_out']['end_s']
    def label(c):return c+(' (.25ms)' if meta[c]['physics_dt_s']==.00025 else ' (.5ms)')
    def axes(n,title,cols=1):
        fig,ax=plt.subplots(n,cols,figsize=(12,3*n),squeeze=False,layout='constrained')
        fig.suptitle(title+'\n4A2AB | fixed servo1ms / control50ms | one run per case; N01 perturbation NOT applied\n10ms plotted samples unless raw noted; all acceptance from unfiltered native samples',fontsize=10)
        return fig,ax.ravel()
    def clock(ax):
        for t in (on,ph['steady_turn']['start_s'],ph['steady_turn']['end_s'],off,ph['deceleration']['start_s'],ph['final_hold']['start_s']):
            ax.axvline(t,color='.5',ls=':',lw=.6)
        ax.set_xlabel('Formal physical time (s)')
    def events(ax,c):
        caps=pd.read_csv(analyses[c]/'cap_time_estimates.csv').actual_first_limit_s.dropna()
        if len(caps):ax.axvline(on+caps.min(),color='.4',ls='--',lw=.8,label='first limit '+c)
        r=recovery[(recovery.case==c)&(recovery.kind=='joint')].confirm_s.iloc[0]
        if pd.notna(r):ax.axvline(r,color='.2',ls='-.',lw=.8,label='first recovery confirm '+c)
    def finish(fig,name):
        for ax in fig.axes:
            h,l=ax.get_legend_handles_labels()
            if h and not getattr(ax,'_review_legend_fixed',False):ax.legend(fontsize=7,ncol=2,loc='best',framealpha=.8)
        fig.savefig(output/(name+'.png'),dpi=260,bbox_inches='tight');fig.savefig(output/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
        saved.append(dict(name=name,png_sha256=digest(output/(name+'.png')),pdf_sha256=digest(output/(name+'.pdf'))))
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained');ax.axis('off')
    table=[['Case','Historical','Single change','Physics / servo','Variable audit']]
    settlement=pd.read_csv(root/'settling_audit.csv')
    for c in candidate.registry()['order']:
        cc=candidate.registry()['cases'][c];change=[k+'='+str(v) for k,v in cc.items() if k!='baseline'][0]
        valid=settlement[settlement.case==c].initial_pose_applied.all()
        audit='envelope audited' if c.startswith('E') else ('dt/servo audited' if c in ('N03','N04') else 'pose applied')
        table.append([c,cc['baseline'],change,f"{meta[c]['physics_dt_s']*1000:g} / 1 ms",audit if valid else 'INVALID pose perturbation'])
    tbl=ax.table(cellText=table,loc='center',cellLoc='left',colWidths=[.07,.12,.45,.15,.23]);tbl.auto_set_font_size(False);tbl.set_fontsize(9);tbl.scale(1,2)
    ax.set_title('01 | Registered seven single-variable cases; historical data read-only\nNo extra physical rerun after N01 initialization precision failure')
    finish(fig,'01_matrix')
    fig,aa=axes(2,'02 | Requested roll versus actual USD/PhysX initialization and settling')
    for c in ['N01','N02']:
        z=pd.read_csv(paths[c]/'settling_truth.csv')
        aa[0].plot(z.post_time_s,z.roll_rad*1e6,label=c+' actual');aa[0].axhline(meta[c]['initial_roll_rad']*1e6,ls='--',lw=.6,label=c+' requested')
        aa[1].plot(z.post_time_s,z.system_com_z_m*1000,label=c)
    aa[0].set_ylabel('Roll (microrad)');aa[1].set_ylabel('System COM z (mm)')
    for ax in aa:ax.set_xlabel('Time relative to formal start (s)')
    finish(fig,'02_roll_settling')
    fig,aa=axes(2,'03 | Stationary normal support; full-run contact gate not waived')
    for c in ['G-S00','N01','N02']:
        z=contacts[(contacts.case==c)&(contacts.phase=='stationary')].set_index('wheel').loc[W]
        aa[0].plot(short,z.mean_n,'o-',label=label(c));aa[1].plot(short,z.std_n,'o-',label=label(c))
    aa[0].set_ylabel('Mean normal force (N)');aa[1].set_ylabel('Normal-force std (N)');finish(fig,'03_load_distribution')
    fig,aa=axes(1,'04 | Stationary contact points within +/-10mm edges; black cross = weighted mean',cols=3)
    for ax,c in zip(aa,['G-S00','N01','N02']):
        z=pd.read_csv(root/'numerics'/c/'stationary_contact_points.csv')
        for w,l in zip(W,short):
            m=z.wheel==w;ax.scatter(z.body_offset_y_m[m]*1000,z.body_offset_x_m[m]*1000,s=2,alpha=.15,label=l)
        for edge in (-10,10):ax.axvline(edge,ls='--',color='.3',lw=.7)
        mean=np.average(z[['body_offset_y_m','body_offset_x_m']],axis=0,weights=z.force_n)*1000
        ax.scatter(*mean,color='black',marker='x',s=40,label='weighted mean')
        ax.set_title(c);ax.set_xlabel('Wheel-relative body y (mm)');ax.set_ylabel('Wheel-relative body x (mm)');ax.set_xlim(-12,12)
    finish(fig,'04_contact_points')
    fig,aa=axes(1,'05 | Same wheel-relative offsets in world and initial-body frames',cols=2)
    for ax,frame in zip(aa,['world','initial']):
        z=offset[(offset.frame==frame)&(offset.wheel=='all')&offset.case.isin(['G-L03','N05'])]
        for j,(_,r) in enumerate(z.iterrows()):
            ax.quiver(0,0,r.x_m*1000,r.y_m*1000,angles='xy',scale_units='xy',scale=1,color=f'C{j}',label=r['case'])
            ax.annotate(r['case'],(r.x_m*1000,r.y_m*1000),xytext=((8 if j==0 else -48),(-18 if j==0 else 6)),textcoords='offset points',color=f'C{j}')
        ax.legend(loc='lower right',fontsize=7);ax._review_legend_fixed=True
        ax.set_xlim(-12,12);ax.set_ylim(-12,12);ax.set_aspect('equal');ax.set_xlabel(frame+' x offset (mm)');ax.set_ylabel(frame+' y offset (mm)')
    finish(fig,'05_yaw_contact_frame')
    fig,aa=axes(2,'06 | Fixed1ms servo; physics-only refinement',cols=2)
    for pair,axs in zip([['G-L03','N03'],['G-L12','N04']],[aa[:2],aa[2:]]):
        for c in pair:
            z=x[c];axs[0].plot(z.post_time_s,z.actual_diff_rad_s,label=label(c));axs[1].plot(z.post_time_s,z.body_vx_m_s,label=label(c))
        axs[0].set_ylabel('Right-left speed (rad/s)');axs[1].set_ylabel('Body vx (m/s)')
        for ax in axs:clock(ax)
    finish(fig,'06_timestep_wheels')
    fig,aa=axes(2,'07 | Measured yaw rate and quaternion heading; no initial-yaw error')
    for c in ['G-L03','N03','G-L12','N04']:
        z=x[c];aa[0].plot(z.post_time_s,z.body_yaw_rate_rad_s,lw=.6,label=label(c));aa[1].plot(z.post_time_s,np.rad2deg(z.heading_unwrapped_rad-z.heading_unwrapped_rad.iloc[0]),label=label(c))
    aa[0].set_ylabel('Body yaw rate (rad/s)');aa[1].set_ylabel('Heading change (deg)')
    for ax in aa:clock(ax)
    finish(fig,'07_yaw_heading')
    fig,aa=axes(2,'08 | Quaternion heading minus strict Euler-rate integral (same10ms intervals)')
    for c in ['G-L03','N03','G-L12','N04','N05']:
        z=pd.read_csv(root/'numerics'/c/'attitude_10ms.csv');aa[0].plot(z.time_s,z.strict_error_rad,label=label(c))
        z=nums[(nums.case==c)&(nums.phase=='whole')&(nums.sampling=='common10ms')]
        aa[1].scatter(c,z.com_error_norm_m*1000,label=label(c))
    aa[0].set_ylabel('Strict heading inconsistency (rad)');clock(aa[0]);aa[1].set_ylabel('System COM integral error norm (mm)')
    finish(fig,'08_kinematic_consistency')
    fig,aa=axes(2,'09 | Joint-angle increment minus raw trapezoidal wheel-speed integral')
    for c in ['G-L03','N03','G-L12','N04','E01','E02']:
        for ax,phase in zip(aa,['steady_turn','final_hold']):
            z=wheel[(wheel.case==c)&(wheel.phase==phase)].set_index('wheel').loc[W];ax.plot(short,z.residual_rad,'o-',label=label(c));ax.set_title(phase);ax.set_ylabel('Angle residual (rad)')
    finish(fig,'09_wheel_integrals')
    fig,aa=axes(2,'10 | Native-step contact gaps and raw load window (no filtering)')
    for c in ['G-L03','N03','G-L12','N04']:
        z=contacts[(contacts.case==c)&(contacts.phase=='whole')].set_index('wheel').loc[W];aa[0].plot(short,z.longest_low_s*1000,'o-',label=label(c))
        z=pd.read_csv(root/'numerics'/c/'startup_raw.csv');z=z[(z.wheel=='front_left')&(z.post_time_s<=.06)]
        aa[1].plot(z.post_time_s,z.contact_fz_n,lw=.6,label=label(c))
    aa[0].axhline(2,color='r',ls='--',label='frozen2ms gate');aa[0].set_ylabel('Longest low-load interval (ms)');aa[1].set_ylabel('FL raw normal force (N)');aa[1].set_xlabel('Physical time (s)')
    finish(fig,'10_contact_gaps')
    fig,aa=axes(1,'11 | Envelope-only candidate, same0.080Nm limit; NOT calibrated FOC',cols=2)
    w=np.linspace(-23,23,1000);u,l=candidate.bounds(w);old_u=.08*np.clip(1-w/18.84955592153876,0,1);old_l=-.08*np.clip(1+w/18.84955592153876,0,1)
    for ax,bounds,title in zip(aa,[(old_u,old_l),(u,l)],['Historical linear','Low-speed constant candidate']):
        ax.plot(w,bounds[0],label='upper');ax.plot(w,bounds[1],label='lower');ax.set_title(title);ax.set_xlabel('Actual speed (rad/s)');ax.set_ylabel('Permitted request (N m)');ax.axvline(8,color='.4',ls=':');ax.axvline(-8,color='.4',ls=':')
    finish(fig,'11_envelope')
    fig,aa=axes(2,'12 | Candidate inner/outer measured and message targets',cols=2)
    for axs,pair in zip([aa[:2],aa[2:]],[['G-L03','E01'],['G-L12','E02']]):
        for ax,c in zip(axs,pair):
            z=x[c]
            for ww,side in [([W[0],W[2]],'inner'),([W[1],W[3]],'outer')]:
                ax.plot(z.post_time_s,z[[w+'_post_speed_rad_s' for w in ww]].mean(axis=1),label=c+' '+side)
                ax.plot(z.post_time_s,z[[w+'_message_target_rad_s' for w in ww]].mean(axis=1),'--',lw=.8,label=side+' target')
            ax.set_ylabel('Wheel speed (rad/s)');clock(ax);events(ax,c)
    finish(fig,'12_candidate_wheels')
    fig,aa=axes(2,'13 | Integral half difference and cumulative anti-windup',cols=2)
    for axs,pair in zip([aa[:2],aa[2:]],[['G-L03','E01'],['G-L12','E02']]):
        for c in pair:
            for ax,col in zip(axs,['I_half_nm','aw_cumulative_half_nm']):ax.plot(x[c].post_time_s,x[c][col],label=label(c));ax.set_ylabel(col+' (N m)');clock(ax)
    finish(fig,'13_pi_aw')
    fig,aa=axes(2,'14 | Actual recorded outer capacity versus request/submitted torque',cols=2)
    for ax,c in zip(aa,['G-L03','E01','G-L12','E02']):
        z=x[c]
        for col,ls,name in [('dynamic_upper_nm','--','upper bound'),('requested_torque_nm',':','requested'),('submitted_torque_nm','-','submitted')]:
            ax.plot(z.post_time_s,z[[w+'_'+col for w in [W[1],W[3]]]].mean(axis=1),ls,label=name)
        ax.set_title(c);ax.set_ylabel('Outer mean torque (N m)');clock(ax);events(ax,c)
        ax.legend(loc='lower right',fontsize=7,ncol=1);ax._review_legend_fixed=True
    finish(fig,'14_dynamic_capacity')
    fig,aa=axes(3,'15 | External contact moments about system COM;10ms instantaneous samples',cols=2)
    for ax,c in zip(aa,['G-L03','N03','N05','E01','G-L12','E02']):
        z=moment[c];ax.plot(z.time_s,z.drive_nm,label=c+' longitudinal');ax.plot(z.time_s,z.resist_nm,label='lateral');ax.plot(z.time_s,z.drive_nm+z.resist_nm,':',lw=.7,label='net')
        ax.set_ylabel('Body-z moment (N m)');clock(ax)
    finish(fig,'15_contact_moments')
    fig,aa=axes(3,'16 | Longitudinal speed versus inner/outer commanded circumferential speed',cols=2)
    for ax,c in zip(aa,['G-L03','N03','N05','E01','G-L12','E02']):
        z=x[c];ax.plot(z.post_time_s,z.body_vx_m_s,label=c+' actual')
        for ww,side in [([W[0],W[2]],'inner'),([W[1],W[3]],'outer')]:ax.plot(z.post_time_s,z[[w+'_message_target_rad_s' for w in ww]].mean(axis=1)*.03724474087357522,'--',lw=.8,label=side+' command')
        ax.set_ylabel('Speed (m/s)');clock(ax)
    finish(fig,'16_speed_coupling')
    fig,aa=axes(3,'17 | Withdrawal recovery; first sustained confirmation is not permanent recovery')
    for c in ['G-L03','N03','N05','E01','G-L12','N04','E02']:
        z=x[c];m=(z.post_time_s>=off-.5)&(z.post_time_s<=off+5)
        for ax,col in zip(aa,['body_vx_m_s','body_yaw_rate_rad_s','actual_diff_rad_s']):ax.plot(z.post_time_s[m]-off,z.loc[m,col],lw=.8,label=label(c))
    for ax,y in zip(aa,['Body vx (m/s)','Yaw (rad/s)','Right-left speed (rad/s)']):ax.set_ylabel(y);ax.set_xlabel('Time since withdrawal end (s)')
    for c in ['G-L03','N03','N05','E01','G-L12','N04','E02']:
        confirm=recovery[(recovery.case==c)&(recovery.kind=='joint')].confirm_s.iloc[0]
        if pd.notna(confirm):aa[0].plot(confirm-off,np.interp(confirm,x[c].post_time_s,x[c].body_vx_m_s),'kv',ms=4)
    aa[0].text(.01,.02,'Black triangles: first joint confirmation; later exits remain in CSV',transform=aa[0].transAxes,fontsize=7)
    aa[2].axhline(.1,color='.3',ls='--',lw=.6)
    aa[2].axhline(-.1,color='.3',ls='--',lw=.6)
    finish(fig,'17_recovery')
    fig,aa=axes(2,'18 | Internal residual torque survives kinematic recovery')
    for c in ['G-S00','G-L03','N03','N05','E01','G-L12','N04','E02']:
        z=x[c];m=z.post_time_s>=off
        for ax,col in zip(aa,['I_half_nm','torque_half_nm']):ax.plot(z.post_time_s[m]-off,z.loc[m,col],label=label(c));ax.set_ylabel(col+' (N m)');ax.set_xlabel('Time since withdrawal end (s)')
    finish(fig,'18_residual')
    fig,aa=axes(2,'19 | Strict hold: raw wheel peaks retained; body drift is a separate quantity')
    for c in ['G-S00','G-L03','N03','N05','E01','G-L12','N04','E02']:
        raw=pd.read_csv(paths[c]/'physics_steps.csv',usecols=['post_time_s','post_speed_rad_s']);raw=raw[raw.post_time_s>=ph['final_hold']['start_s']]
        z=raw.assign(absolute=abs(raw.post_speed_rad_s)).groupby('post_time_s').absolute.max()
        aa[0].plot(z.index-ph['final_hold']['start_s'],z.values,lw=.5,label=label(c))
        v=pd.read_csv(root/'numerics'/c/'initial_frame_10ms.csv');m=v.post_time_s>=ph['final_hold']['start_s'];pos=v.initial_x_m[m]
        aa[1].plot(v.post_time_s[m]-ph['final_hold']['start_s'],(pos-pos.iloc[0])*1000,label=label(c))
    aa[0].axhline(.2,color='r',ls='--',label='raw wheel gate');aa[0].set_ylabel('Max |wheel speed| (rad/s)');aa[1].set_ylabel('Initial-heading COM displacement (mm)')
    for ax in aa:ax.set_xlabel('Time since zero-hold phase (s)')
    finish(fig,'19_hold')
    fig,aa=axes(3,'20 | Motion and contact summary; holding separately audited; NA is not zero')
    order=['G-S00','N01','N02','G-L03','N03','N05','E01','G-L12','N04','E02'];z=summaries.loc[order]
    positions=np.arange(len(order))
    aa[0].bar(positions,100*z.last2_diff_ratio);aa[0].set_ylabel('Last2s actual/target diff (%)')
    for i,val in enumerate(z.last2_diff_ratio):
        if pd.isna(val):aa[0].text(i,.1,'NA',ha='center',fontsize=8)
    aa[1].bar(positions,z.last2_vx_m_s);aa[1].axhline(.15,color='.3',ls='--');aa[1].set_ylabel('Last2s body vx (m/s)')
    gap=contacts[contacts.phase=='whole'].groupby('case').longest_low_s.max().reindex(order)
    aa[2].bar(positions,1000*gap);aa[2].axhline(2,color='r',ls='--');aa[2].set_ylabel('Max low-load interval (ms)')
    for ax in aa:ax.set_xticks(positions,order);ax.set_xlim(-.6,len(order)-.4)
    finish(fig,'20_summary')
    fig,aa=axes(3,'21 | Native raw hold peaks: each panel around its own largest wheel-speed sample',cols=2)
    for ax,c in zip(aa,['G-L03','N03','G-L12','N04','E01','E02']):
        z=pd.read_csv(root/'numerics'/c/'worst_hold_raw.csv')
        peak=z.loc[z.post_speed_rad_s.abs().idxmax(),'post_time_s']
        m=(z.post_time_s>=peak-.012)&(z.post_time_s<=peak+.012)
        for w,l in zip(W,short):
            zz=z[m&(z.wheel==w)];ax.plot((zz.post_time_s-peak)*1000,zz.post_speed_rad_s,label=l,lw=.8)
        ax.axhline(.2,color='r',ls='--',lw=.6);ax.axhline(-.2,color='r',ls='--',lw=.6)
        ax.set_title(label(c)+f' | peak at {peak:.5f}s');ax.set_xlabel('Time relative to panel peak (ms)');ax.set_ylabel('Signed raw wheel speed (rad/s)')
    finish(fig,'21_native_hold_peaks')
    save(root/'figure_manifest.json',saved)

if __name__=='__main__':main()
