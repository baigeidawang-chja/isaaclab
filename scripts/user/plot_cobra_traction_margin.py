"""Paper figures from real3C2 CSVs; plotting aggregation is not a new detector."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import read, write_json, WHEELS


COLORS=['#30343b','#c43c39','#b78a00','#27806a','#4163ad','#864ca8']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    root=a.root;out=root/'figures';out.mkdir(exist_ok=True)
    rows=pd.read_csv(root/'results.csv').set_index('id');ids=list(rows.index)
    colors=dict(zip(ids,COLORS));progress={k:pd.read_csv(root/'analysis'/k/'progress.csv') for k in ids}
    dynamics={k:pd.read_csv(root/'detail'/k/'dynamics_windows.csv') for k in ids}
    dw={k:z[np.isclose(z.window_s,.05)] for k,z in dynamics.items()}
    theory=pd.read_csv(root/'theoretical_margins.csv').set_index('id');inventory=[]
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.25,'pdf.fonttype':42})

    def save(fig,num,title,note):
        fig.suptitle(title,fontsize=13)
        fig.text(.01,.012,'3C2 | physics0.5ms / servo1ms / control50ms | '+note,fontsize=8)
        fig.text(.01,.032,'IDs: G08/G07 = grade8%/7%; D = dry.80/.60; O07/O08/O09 = oil static.10, dynamic.07/.08/.09. Raw CSV, one run/ID.',fontsize=8)
        fig.tight_layout(rect=(0,.065,1,.96))
        name=f'{num:02d}'
        fig.savefig(out/(name+'.png'),dpi=200);fig.savefig(out/(name+'.pdf'));plt.close(fig)
        inventory.append(dict(number=num,title=title,note=note,png=name+'.png',pdf=name+'.pdf',visual_review='pending'))

    def curves(ax,selected,key='actual_progress_m_s',source=None):
        for k in selected:
            z=(source or progress)[k];ax.plot(z.end_s,z[key],label=k,color=colors[k],lw=1.2)
        ax.set_xlabel('Task time [s]');ax.legend(ncol=2,fontsize=8)

    fig,axs=plt.subplots(3,2,figsize=(12,9))
    for ax,k in zip(axs.flat,ids):
        z=progress[k];ax.plot(z.end_s,z.actual_progress_m_s,color=colors[k],label='COM progress /50ms')
        ax.step(z.start_s,z.reference_m_s,where='post',color='black',ls='--',label='reference')
        ax.set(title=k,ylabel='Speed [m/s]',xlabel='Task time [s]');ax.legend(fontsize=8)
    save(fig,1,'Six actual runs: progress and clock-only reference','one run/case; reused dry is not repeated evidence')
    fig,axs=plt.subplots(2,1,figsize=(12,8))
    curves(axs[0],ids,'cumulative_actual_m');axs[0].set_ylabel('COM net displacement [m]')
    for k in ids:
        z=dw[k];axs[1].plot(z.end_s,z.rear_left_s_m,color=colors[k],label=k)
    axs[1].axhline(.3,color='black',ls=':');axs[1].axhline(2.3,color='black',ls='--')
    axs[1].set(xlabel='Task time [s]',ylabel='Rear-left along-slope position [m]');axs[1].legend(ncol=3)
    save(fig,2,'Progress and offline strip geometry','entry0.30 / exit2.30m; all-exit uses all four raw wheel centers')
    for num,selected,title in [(3,['G08-O07','G08-O08','G08-O09'],'Fixed8% grade: dynamic friction .07/.08/.09'),
        (4,['G07-D','G07-O08','G08-D','G08-O08'],'Same oil.10/.08, different grades7% and8%'),
        (5,['G08-O09','G07-O08'],'Similar ideal dynamic margin, different gravity and static margin')]:
        fig,axs=plt.subplots(2,1,figsize=(12,8));curves(axs[0],selected);curves(axs[1],selected,'cumulative_actual_m')
        axs[0].set_ylabel('Progress [m/s]');axs[1].set_ylabel('COM displacement [m]')
        save(fig,num,title,'own measured trajectories; no alignment by row number')
    oil=[k for k in ids if '-O' in k];fig,axs=plt.subplots(1,2,figsize=(12,5));x=np.arange(4)
    for shift,key,label in [(-.18,'static_margin_m_s2','Ideal static'),(.18,'dynamic_margin_m_s2','Ideal fully sliding')]:
        axs[0].bar(x+shift,theory.loc[oil,key],.36,label=label)
    axs[0].axhline(0,color='black');axs[0].set_xticks(x,oil,rotation=20);axs[0].set_ylabel('Ideal acceleration margin [m/s2]');axs[0].legend()
    for k in oil:
        z=dw[k];z=z[(z.end_s>=14)&(z.end_s<=20)]
        axs[1].plot(z.end_s,z.base_acceleration_m_s2,label=k,color=colors[k])
    axs[1].set(xlim=(14,20),xlabel='Task time [s]',ylabel='Actual base acceleration /50ms [m/s2]');axs[1].legend()
    save(fig,6,'Ideal traction bounds versus actual acceleration','ideal bound is not actual force or a failure criterion; m=2.375kg')
    fig,axs=plt.subplots(2,1,figsize=(12,8));curves(axs[0],ids);curves(axs[1],oil,'required_force_n',dw)
    for ax in axs:ax.set_xlim(14,18);ax.axvline(15,color='black',ls=':')
    axs[0].set_ylabel('Progress [m/s]');axs[1].set_ylabel('mg sin(theta) + m dv/dt [N]')
    save(fig,7,'15s command transition','50ms actual COM progress and base-momentum demand, unknown losses omitted')
    fig,axs=plt.subplots(4,2,figsize=(13,11))
    for i,q in enumerate(WHEELS):
        for k in oil:
            z=dw[k];axs[i,0].plot(z.end_s,z[q+'_omega'],color=colors[k],label=k)
            axs[i,1].plot(z.end_s,z[q+'_mismatch_collision_m_s'],color=colors[k],label=k)
        axs[i,0].set_ylabel(q+' [rad/s]');axs[i,1].set_ylabel('R omega - ground [m/s]')
    for ax in axs.flat:ax.set_xlabel('Task time [s]')
    axs[0,0].legend(ncol=2,fontsize=8);axs[0,1].legend(ncol=2,fontsize=8)
    save(fig,8,'Wheel rotation and longitudinal mismatch','50ms means; Rcollision=.03725m; mismatch uses simulator wheel-center velocity')
    fig,axs=plt.subplots(4,3,figsize=(15,11))
    for i,q in enumerate(WHEELS):
        for k in oil:
            z=dw[k]
            for j,key in enumerate(('torque','integral','saturated')):axs[i,j].plot(z.end_s,z[q+'_'+key],color=colors[k],label=k)
            axs[i,0].plot(z.end_s,z[q+'_request'],color=colors[k],ls='--',lw=.9)
        for j,unit in enumerate(('Submitted torque [Nm]','PI integral torque [Nm]','Saturation fraction')):axs[i,j].set(ylabel=q+'\n'+unit,xlabel='Task time [s]')
    axs[0,0].legend(ncol=2,fontsize=8)
    save(fig,9,'Frozen wheel servo response','50ms mean; torque solid=submitted, dashed=request; no current is measured Iq')
    fig,axs=plt.subplots(4,2,figsize=(13,11))
    for i,q in enumerate(WHEELS):
        for k in oil:
            z=dw[k];axs[i,0].plot(z.end_s,z[q+'_normal_n'],label=k,color=colors[k]);axs[i,1].plot(z.end_s,z[q+'_contact'],label=k,color=colors[k])
        axs[i,0].set_ylabel(q+' normal [N]');axs[i,1].set_ylabel('Nonzero-force fraction')
    for ax in axs.flat:ax.set_xlabel('Task time [s]')
    axs[0,0].legend(ncol=2,fontsize=8)
    save(fig,10,'Normal load and contact-record validity','50ms mean; normal is not tangential force; zero record is not proven flight')
    fig,axs=plt.subplots(4,2,figsize=(13,11))
    for i,k in enumerate(oil):
        for j,width in enumerate((.05,.2)):
            z=dynamics[k];z=z[np.isclose(z.window_s,width)&(z.end_s>=14)&(z.end_s<=20)]
            axs[i,j].plot(z.end_s,z.estimated_total_Fx_n,label='Axle inverse estimate')
            axs[i,j].plot(z.end_s,z.required_force_n,label='Gravity + base momentum')
            axs[i,j].plot(z.end_s,z[[q+'_dynamic_upper_n' for q in WHEELS]].sum(axis=1),ls=':',label='Local dynamic upper')
            axs[i,j].set(title=f'{k}, {width*1000:.0f}ms',xlim=(14,20),ylabel='Force [N]',xlabel='Task time [s]')
    axs[0,0].legend(fontsize=8)
    save(fig,11,'Fixed-time dynamics windows','inverse estimate omits unknown losses; per-wheel material times normal, not measured traction')
    fig,ax=plt.subplots(figsize=(13,6));events=read(root/'failure_events.json');geometry=read(root/'geometry_events.json')
    markers={'first_front_s':'>','first_rear_s':'|','confirmation_s':'x','recovery_observed_s':'o','exit_s':'s','reverse_entry_exit':'v'}
    for i,k in enumerate(ids):
        z=progress[k];ax.hlines(i,0,rows.loc[k,'evaluation_end_s'],color=colors[k],alpha=.4,lw=4)
        for name in ('first_front_s','first_rear_s','exit_s'):
            value=rows.loc[k,name]
            if pd.notna(value):ax.scatter(value,i,marker=markers[name],s=60,color=colors[k])
        for event in events[k]:
            for name in ('confirmation_s','recovery_observed_s'):
                if event[name] is not None:ax.scatter(event[name],i,marker=markers[name],s=60,color=colors[k])
        for event in geometry[k]:
            if event['kind']=='reverse_entry_exit':ax.scatter(event['time_s'],i+.16,marker='v',s=25,color=colors[k])
        bad=z[z.bad];ax.scatter(bad.end_s,np.full(len(bad),i-.1),s=2,color=colors[k])
    ax.set(yticks=np.arange(6),yticklabels=ids,xlabel='Task time [s]')
    ax.legend(handles=[Line2D([],[],marker=v,color='black',ls='',label=k) for k,v in markers.items()],loc='upper right',fontsize=8)
    save(fig,12,'Geometry, confirmed deficit, recovery and forward exit','points below runs are bad50ms intervals; absent event remains NA')
    feats={k:pd.read_csv(root/'causal'/f'{k}_enhanced_0.0.csv') for k in ids}
    keys=['axle_residual','imu_ax_m_s2','axle_model_current']
    # Resolve the established feature schema, not an invented proxy.
    keys=[next(c for c in feats[ids[0]] if c==v) for v in keys]
    fig,axs=plt.subplots(2,1,figsize=(12,8))
    for ax,selected in zip(axs,[['G08-D','G08-O07','G08-O08','G08-O09'],['G07-D','G07-O08']]):
        for k in selected:
            z=feats[k];z=z[(z.time_s>=7)&(z.time_s<=13)];ax.plot(z.time_s,z[keys[0]],label=k,color=colors[k])
        ax.set(xlim=(7,13),ylabel='Aligned axle residual [rad/s]',xlabel='Received time [s]');ax.legend(ncol=2)
    save(fig,13,'Causal early encoder evidence','enhanced phase0; held values not new samples; paired evidence is not a single-vehicle alarm')
    fig,axs=plt.subplots(2,1,figsize=(12,8))
    for k in ids:
        z=feats[k];z=z[(z.time_s>=7)&(z.time_s<=13)]
        for ax,key in zip(axs,keys[1:]):ax.plot(z.time_s,z[key],label=k,color=colors[k])
    for ax in axs:ax.set(xlim=(7,13),xlabel='Received time [s]');ax.legend(ncol=3)
    axs[0].set_ylabel('Longitudinal specific force [m/s2]');axs[1].set_ylabel('Model-current axle difference [A]')
    save(fig,14,'IMU and candidate current, early window','model current is torque/.30; real Iq invalid; no truth speed input')
    vis=pd.read_csv(root/'causal/visibility.csv');fig,axs=plt.subplots(1,2,figsize=(12,5))
    for k in oil:
        v=vis[(vis.layer=='presence')&(vis.comparison_id==k)&(vis['mode']=='enhanced')&(vis.phase_s==0)]
        v=v[v.signal==keys[0]];value=v.early_send_s.iloc[0] if len(v) else np.nan
        for ax,key in zip(axs,['bad_duration_s','matched_dry_progress_loss_30_m']):
            if pd.notna(value):ax.scatter(value,rows.loc[k,key],color=colors[k],label=k,s=55);ax.annotate(k,(value,rows.loc[k,key]),xytext=(5,5),textcoords='offset points',fontsize=8)
    axs[0].set_ylabel('Bad-interval duration [s]');axs[1].set_ylabel('Matched dry progress loss at30s [m]')
    for ax in axs:ax.set_xlabel('Paired aligned-axle candidate send [s]');ax.margins(x=.17,y=.12)
    save(fig,15,'Early evidence versus later ability: descriptive only','four oil trajectories; no fitted trend, classifier, significance or causal prediction claim')
    fig,axs=plt.subplots(1,3,figsize=(14,5))
    for ax,key,label in zip(axs,['exit_s','deficit_eligible_m','post15_rollback_m'],['All-wheel forward exit [s]','Positive eligible deficit [m]','Post15 maximum retreat [m]']):
        vals=rows[key];ax.bar(np.arange(6),vals,color=COLORS);ax.set_xticks(np.arange(6),ids,rotation=45,ha='right');ax.set_ylabel(label)
        for i,v in enumerate(vals):
            if pd.isna(v):ax.text(i,0,'NA',ha='center')
    save(fig,16,'Passage, demand deficit and retreat','own effective windows; missing exit is right-censored, not zero')
    cross=pd.read_csv(root/'cross_evaluation.csv');fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,key in zip(axs,['bad_duration_s','deficit_eligible_m']):
        mat=cross.pivot(index='id',columns='evaluation',values=key).reindex(ids)
        im=ax.imshow(mat,aspect='auto',cmap='YlOrRd');ax.set(xticks=range(3),xticklabels=mat.columns,yticks=range(6),yticklabels=ids,title=key)
        for i in range(6):
            for j in range(3):ax.text(j,i,f'{mat.iloc[i,j]:.2f}',ha='center',va='center',color='white' if im.norm(mat.iloc[i,j])>.65 else 'black')
        ax.grid(False)
        fig.colorbar(im,ax=ax)
    save(fig,17,'Reference cross-evaluation on identical0-30s trajectories','columns are evaluation references, not extra physical runs; V2 diagonal regressed')
    c=pd.read_csv(root/'history_review/contact_windows.csv');fig,axs=plt.subplots(2,1,figsize=(13,8))
    windows=['common0_15','historical0_30','after30','central_interior','seam_near','effective']
    available=list(c.window.unique());windows=[s for s in windows if s in available]
    for i,k in enumerate(['V1-D','V2-D','V3-D']):
        sub=c[c.id==k].groupby('window');xs=np.arange(len(windows))+(i-1)*.24
        axs[0].bar(xs,[sub.get_group(w).contact_fraction.min() if w in sub.groups else np.nan for w in windows],.24,label=k)
        axs[1].bar(xs,[sub.get_group(w).max_no_force_s.max()*1000 if w in sub.groups else np.nan for w in windows],.24,label=k)
        for x,w in zip(xs,windows):
            if w not in sub.groups:
                for ax in axs:ax.text(x,.02,'NA',ha='center',fontsize=7,rotation=90)
    for ax in axs:ax.set_xticks(np.arange(len(windows)),windows,rotation=15);ax.legend(ncol=3)
    axs[0].axhline(.95,color='black',ls='--');axs[0].set_ylabel('Minimum wheel contact fraction')
    axs[1].axhline(2,color='black',ls='--');axs[1].set_ylabel('Longest zero-force span [ms]')
    save(fig,18,'Historical V1 dry contact limitations, not removed','unchanged thresholds; partial physical intervals clipped to each named window')
    fig,axs=plt.subplots(3,1,figsize=(12,9));k='G08-O07';z=dw[k];z=z[z.end_s>=12]
    axs[0].plot(progress[k].end_s,progress[k].actual_progress_m_s,label='COM displacement /50ms')
    axs[0].set_ylabel('Actual progress [m/s]')
    for q in WHEELS[2:]:axs[1].plot(z.end_s,1000*(z[q+'_s_m']-.3),label=q)
    axs[1].axhline(0,color='black',ls=':');axs[1].set(ylabel='Rear-center distance inside entry [mm]',ylim=(-5,12))
    axs[2].plot(z.end_s,z.estimated_total_Fx_n,label='Axle inverse estimate')
    axs[2].plot(z.end_s,z[[q+'_dynamic_upper_n' for q in WHEELS]].sum(axis=1),label='Point-center material upper')
    axs[2].axhline(theory.loc[k,'gravity_n'],ls='--',color='black',label='Downslope gravity')
    axs[2].set_ylabel('Force /50ms [N]')
    for ax in axs:ax.set_xlim(12,75);ax.set_xlabel('Task time [s]');ax.legend(fontsize=8)
    save(fig,19,'O07 near-entry residence: contact attribution remains unresolved','geometric centers do not locate all contact points; inverse force is NOT tangential truth')
    write_json(out/'inventory.json',inventory)


if __name__=='__main__':main()
