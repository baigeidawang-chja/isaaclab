"""Real3C3 trajectories only. Raw wheel traces are never smoothed for acceptance."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from analyze_cobra_motion_demand import read,write_json,WHEELS
from strip_length import settings


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    out=root/'figures';out.mkdir(exist_ok=True);keys=list(settings()['lengths_m']);colors=plt.cm.tab10(np.arange(6))
    r=pd.read_csv(root/'results.csv').set_index('id');geo=read(root/'geometry_audit.json')
    traces={s['id']:pd.read_csv(root/'detail'/s['id']/'trace.csv') for s in read(root/'run_index.json')}
    prog={k:pd.read_csv(root/'analysis'/k/'progress.csv') for k in traces}
    vis=pd.read_csv(root/'causal/visibility.csv');sets=pd.read_csv(root/'causal/sensor_sets.csv')
    fresh=pd.read_csv(root/'causal/recovery_feedback_opportunities.csv');manifest=[]
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2,'legend.fontsize':8,'pdf.fonttype':42})

    def save(fig,name,description):
        fig.suptitle(description+'\n8% slope; .5 ms physics / 1 ms servo; one run per case; wheel-center geometry',fontsize=12)
        fig.tight_layout(rect=(0,0,1,.94));fig.savefig(out/(name+'.png'),dpi=200);fig.savefig(out/(name+'.pdf'));plt.close(fig)
        manifest.append(dict(name=name,description=description,png=name+'.png',pdf=name+'.pdf',data='raw CSV derived; fixed criteria; no acceptance smoothing'))

    fig,ax=plt.subplots(figsize=(12,6));entry=settings()['entry_s_m'];wheelbase=settings()['wheelbase_m']
    for i,k in enumerate(keys):
        end=geo[k+'-O']['geometry']['end_s_m'];ax.add_patch(Rectangle((entry,i-.25),end-entry,.5,color=colors[i],alpha=.6))
        ax.plot([entry-wheelbase,entry],[i,i],'ko-');ax.text(end+.03,i,f'{k}: {end-entry:.4f} m',va='center')
    ax.set(xlim=(0,2.8),ylim=(-.6,5.6),yticks=range(6),yticklabels=keys,xlabel='Along-slope s [m]; front at entry, rear154 mm upstream')
    ax.axvline(entry,color='black',ls='--');save(fig,'01_geometry','Registered geometry and axle spacing')

    fig,axs=plt.subplots(3,2,figsize=(13,10),sharex=True,sharey=True)
    for ax,k,c in zip(axs.flat,keys,colors):
        for condition,style in [('D','--'),('O','-')]:
            z=prog[k+'-'+condition];ax.plot(z.end_s,z.actual_progress_m_s,style,label=condition,color='gray' if condition=='D' else c)
        ax.step(z.end_s,z.reference_m_s,where='pre',c='k',ls=':',label='Reference');ax.set(title=k,ylabel='COM progress [m/s]');ax.legend()
    for ax in axs[-1]:ax.set_xlabel('Formal time [s]')
    save(fig,'02_speed','Complete50 ms progress intervals and reference')

    fig,axs=plt.subplots(3,2,figsize=(13,10),sharex=True)
    for ax,k,c in zip(axs.flat,keys,colors):
        for condition in ('D','O'):
            z=prog[k+'-'+condition];ax.plot(z.end_s,z.cumulative_actual_m,label=condition,c='gray' if condition=='D' else c)
        ax.set(title=k,ylabel='Cumulative COM progress [m]');ax.legend()
    for ax in axs[-1]:ax.set_xlabel('Formal time [s]')
    save(fig,'03_progress','Matched dry/oil cumulative travel; unequal full horizons shown')

    fig,axs=plt.subplots(6,1,figsize=(13,13),sharex=True)
    for ax,k in zip(axs,keys):
        z=traces[k+'-O'];entry,exit=[geo[k+'-O']['geometry'][n] for n in ('start_s_m','end_s_m')]
        for j,q in enumerate(WHEELS):
            pos=z[q+'_s_m'].to_numpy();state=np.where(pos<entry,0,np.where(pos<exit,1,2))
            changes=np.r_[0,np.flatnonzero(state[1:]!=state[:-1])+1,len(state)]
            for lo,hi in zip(changes[:-1],changes[1:]):ax.broken_barh([(z.pre_time_s.iloc[lo],z.time_s.iloc[hi-1]-z.pre_time_s.iloc[lo])],(j-.35,.7),facecolors=['#aaaaaa','#df8f24','#4baf7a'][state[lo]])
        ax.set(yticks=range(4),yticklabels=['FL','FR','RL','RR'],ylabel=k);ax.axvline(15,c='k',ls=':')
    axs[-1].set_xlabel('Formal time [s]; gray upstream, orange central, green downstream')
    save(fig,'04_regions','Independent wheel regions, including reversals and re-entry')

    x=np.arange(6);oil=r.loc[[k+'-O' for k in keys]]
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    axs[0].bar(x,oil.all_inside_total_s,color=colors);axs[1].bar(x,oil.common_inside_s,color=colors)
    for ax,title in zip(axs,['Total','Longest continuous']):
        ax.set(xticks=x,xticklabels=keys,ylabel='Four-wheel common occupancy [s]',title=title)
        ax.bar_label(ax.containers[0],fmt='%.3f',padding=3);ax.margins(y=.15)
    save(fig,'05_common_occupancy','Short strips may have zero all-four occupancy; not a failure')

    fig,axs=plt.subplots(1,2,figsize=(12,5))
    axs[0].bar(x,oil.longest_bad_duration_s,color=colors);axs[0].set(ylabel='Longest insufficient progress [s]')
    axs[0].bar_label(axs[0].containers[0],fmt='%.3f',padding=3);axs[0].margins(y=.15)
    for i,k in enumerate(keys):
        ev=read(root/'analysis'/(k+'-O')/'events.json')
        for e in ev:
            if e['confirmation_s'] is not None:
                axs[1].plot([e['onset_s'],e['confirmation_s']],[i,i],lw=4,c=colors[i]);axs[1].scatter([e['confirmation_s']],[i],marker='x',c=[colors[i]])
        if np.isfinite(oil.loc[k+'-O','first_recovery_s']):axs[1].scatter(oil.loc[k+'-O','first_recovery_s'],i,marker='o',c=[colors[i]])
    axs[0].set(xticks=x,xticklabels=keys);axs[1].set(yticks=x,yticklabels=keys,xlabel='Formal time [s]; x confirm, o first recovery')
    save(fig,'06_deficit','Original deficit labels; no event is not a missing result')

    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,col,unit in zip(axs,['matched_dry_progress_loss_30_m','matched_dry_exit_delay_s'],['30 s displacement loss [m]','Exit delay relative to same geometry dry [s]']):
        ax.bar(x,oil[col],color=colors);ax.set(xticks=x,xticklabels=keys,ylabel=unit)
        ax.bar_label(ax.containers[0],fmt='%.3f',padding=3);ax.margins(y=.15)
    save(fig,'07_passage_cost','No protective action: observed unprotected passage costs')

    fig,axs=plt.subplots(3,1,figsize=(13,9),sharex=True)
    for ax,k in zip(axs,['L05','L10','LONG']):
        z=traces[k+'-O']
        for q in WHEELS:ax.plot(z.time_s,z[q+'_omega'],lw=.45,label=q)
        ax.plot(z.time_s,z.front_left_target,'k--',label='Target');ax.set(ylabel=k+' [rad/s]');ax.legend(ncol=5)
    axs[-1].set_xlabel('Formal time [s]');save(fig,'08_raw_wheels','Raw physical wheel speeds, no smoothing')

    fig,axs=plt.subplots(3,2,figsize=(14,10))
    for col,k in enumerate(['L10','LONG']):
        z=traces[k+'-O']
        for ax,key,unit in zip(axs[:,col],['torque','normal_n','mismatch_m_s'],['Motor torque [N m]','Normal force [N]','R omega - wheel-center speed [m/s]']):
            view=z[(z.time_s>=8.75)&(z.time_s<=8.85)] if key=='normal_n' else z
            for q in WHEELS:ax.plot(view.time_s,view[q+'_'+key],lw=.6,label=q)
            ax.set(title=k+(' raw entry window' if key=='normal_n' else ''),ylabel=unit,xlabel='Formal time [s]');ax.legend(ncol=2)
        axs[-1,col].set_xlabel('Formal time [s]')
    save(fig,'09_wheel_diagnostics','Wheel response; normal force is NOT longitudinal friction')

    fig,axs=plt.subplots(3,1,figsize=(13,9),sharex=True)
    for k,c in zip(['L09','L10','L11'],colors[1:4]):
        z=traces[k+'-O'];g=geo[k+'-O']['geometry'];mask=(z.time_s>=9)&(z.time_s<=13)
        axs[0].plot(z.time_s[mask],z.front_left_s_m[mask]-g['end_s_m'],c=c,label=k+' front to exit')
        axs[1].plot(z.time_s[mask],z.rear_left_s_m[mask]-g['start_s_m'],c=c,label=k+' rear to entry')
        f=pd.read_csv(root/'causal'/f'{k}-O_enhanced_0.0.csv');f=f[(f.time_s>=9)&(f.time_s<=13)]
        axs[2].plot(f.time_s,f.axle_residual,c=c,label=k)
    for ax,unit in zip(axs,['Front margin [m]','Rear margin [m]','Aligned axle residual [rad/s]']):ax.set(xlim=(9,13),ylabel=unit);ax.axhline(0,c='k',ls=':');ax.legend()
    axs[-1].set_xlabel('Formal time [s]');save(fig,'10_near_axle_length','0.9L / 1.0L / 1.1L geometric and received evidence')

    fig,ax=plt.subplots(figsize=(12,5));ax.bar(x,oil.front_recovery_to_first_rear_s,color=colors)
    ax.bar_label(ax.containers[0],fmt='%.4f',padding=3);ax.margins(y=.15)
    ax.axhline(0,c='k');ax.set(xticks=x,xticklabels=keys,ylabel='First rear entry - BOTH front exit [s]')
    save(fig,'11_recovery_window','Negative means no front-recovered-before-rear window; not a stopping budget')

    fig,axs=plt.subplots(3,1,figsize=(13,9),sharex=True)
    for k,c in zip(keys,colors):
        f=pd.read_csv(root/'causal'/f'{k}-O_enhanced_0.0.csv')
        f=f[(f.time_s>=7)&(f.time_s<=15)]
        for ax,col in zip(axs,['front_error','rear_error','axle_residual']):ax.plot(f.time_s,f[col],label=k,c=c,lw=.8)
    for ax,name in zip(axs,['Front residual','Rear residual','Aligned axle residual']):ax.set(xlim=(7,15),ylabel=name+' [rad/s]');ax.legend(ncol=6)
    axs[-1].set_xlabel('Observation receive time [s]');save(fig,'12_axle_evidence','Causal features, enhanced timestamps, phase0')

    fig,axs=plt.subplots(5,1,figsize=(13,12),sharex=True)
    for ax,k,c in zip(axs,keys[:-1],colors):
        f,g=[pd.read_csv(root/'causal'/f'{label}_enhanced_0.0.csv') for label in (k+'-O','LONG-O')]
        mask=(f.time_s>=7)&(f.time_s<=15)
        ax.plot(f.time_s[mask],(f.axle_residual-g.axle_residual)[mask],c=c,label=k+'-LONG oil')
        fd,gd=[pd.read_csv(root/'causal'/f'{label}_enhanced_0.0.csv') for label in (k+'-D','LONG-D')]
        ax.plot(fd.time_s[mask],(fd.axle_residual-gd.axle_residual)[mask],c='gray',lw=.65,ls=':',label='Same contrast dry')
        ax.axhline(.05,c='gray',ls=':');ax.axhline(-.05,c='gray',ls=':')
        ax.axvline(min(r.loc[k+'-O','first_rear_s'],r.loc['LONG-O','first_rear_s']),c='red',ls='--',label='First rear')
        ax.set(xlim=(7,15),ylabel='rad/s');ax.legend(loc='upper left')
    axs[-1].set_xlabel('Observation receive time [s]');save(fig,'13_length_difference','Paired short/long difference; NOT a single-vehicle detector')

    fig,axs=plt.subplots(1,2,figsize=(13,6),sharey=True)
    for ax,mode in zip(axs,['standard','enhanced']):
        for j,k in enumerate(keys[:-1]):
            z=sets[(sets.layer=='length')&(sets['mode']==mode)&(sets.reference_id==k+'-O')&(sets.sensors=='W')]
            for n,v in enumerate(z.early_send_s):
                if pd.notna(v):ax.scatter(v,j+(n-1.5)*.08,color=colors[j])
                else:ax.text(8,j+(n-1.5)*.08,'NA',fontsize=6)
        ax.set(title=mode,xlabel='Valid next send [s]; phases offset vertically',yticks=range(5),yticklabels=keys[:-1],xlim=(7.8,12.5))
    save(fig,'14_timing_modes','Paired W differences across geometries; NOT validated length sensing')

    fig,axs=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
    for ax,q in zip(axs.flat,WHEELS):
        for mode,offset in [('standard',-.17),('enhanced',.17)]:
            z=fresh[(fresh.wheel==q)&(fresh['mode']==mode)]
            for i,k in enumerate(keys):
                vals=z[z.id==k+'-O'].sort_values('phase_s').new_evidence_updates.to_numpy()
                ax.scatter(i+offset+np.linspace(-.06,.06,len(vals)),vals,color='#2874a6' if mode=='standard' else '#d77916',marker='x' if mode=='standard' else 'o',label=mode if i==0 else None)
        ax.set(title=q,xticks=x,xticklabels=keys,ylabel='New evidence updates');ax.legend()
    for ax in axs[-1]:ax.set_xlabel('Four points left to right: phase0 /22.75 /45.5 /68.25 ms')
    save(fig,'15_feedback_opportunities','Front recovery to rear entry; four replay phases, not independent runs')

    fig,ax=plt.subplots(figsize=(12,6));ax.axis('off')
    cells=[[k,str(r.loc[k+'-O','primary_class']),str(int(r.loc[k+'-O','failure_count'])),f"{r.loc[k+'-O','exit_s']:.4f}",str(bool(r.loc[k+'-O','contact_ok'])),str(r.loc[k+'-O','regions_at15_FL_FR_RL_RR'])] for k in keys]
    tab=ax.table(cellText=cells,colLabels=['Length','P/N/U','Confirmed','Exit [s]','Contact audit','Region at15'],loc='center',cellLoc='center');tab.scale(1,2)
    ax.text(.5,.1,'U short cases: matching dry contact audit failed, not task failure.\nRegions FL/FR/RL/RR: 1 central, 2 downstream.',ha='center',transform=ax.transAxes)
    save(fig,'16_classification','Oil-case task applicability; NOT field hazard calibration')

    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for c,offset in [('D',-.18),('O',.18)]:
        z=r.loc[[k+'-'+c for k in keys]]
        axs[0].bar(x+offset,z.contact_min_fraction,.35,label=c);axs[1].bar(x+offset,z.max_no_contact_s*1000,.35,label=c)
    axs[0].axhline(.95,c='r',ls='--');axs[1].axhline(2,c='r',ls='--')
    for ax,unit in zip(axs,['Minimum wheel contact fraction','Longest zero-force record [ms]']):ax.set(xticks=x,xticklabels=keys,ylabel=unit);ax.legend()
    save(fig,'17_contact_audit','Frozen95percent /2ms criteria; zero force does not establish physical lift-off')

    old=read(root/'remediation/run_index.json');path=Path(next(s['path'] for s in old if s['id']=='G08-O07'))
    from analyze_cobra_brake_hold_review import load_trace
    z=load_trace(path)[3];oldg=read(path/'slope_strip.json')['geometry'];fig,axs=plt.subplots(2,1,figsize=(13,8),sharex=True)
    for q in WHEELS:axs[0].plot(z.time_s,(z[q+'_s_m']-oldg['start_s_m'])*1000,label=q,lw=.8)
    axs[0].axhline(0,c='k');axs[0].set(ylabel='Wheel center - entry [mm]',ylim=(-10,175));axs[0].legend(ncol=4)
    regions_=((z[[q+'_s_m' for q in WHEELS]]>=oldg['start_s_m'])&(z[[q+'_s_m' for q in WHEELS]]<oldg['end_s_m'])).all(axis=1)
    axs[1].step(z.time_s,regions_.astype(int),where='post');axs[1].set(ylabel='All four inside',xlabel='Formal time [s]',xlim=(12.2,15.8),yticks=[0,1])
    for ax in axs:
        for e in read(root/'remediation/geometry_audit.json')['G08-O07']['confirmed_events']:
            ax.axvspan(e['onset_s'],e['confirmation_s'],color='orange',alpha=.15)
    save(fig,'18_O07_remediation','Historical O07: original confirmation windows fail continuous all-four geometry')
    write_json(out/'manifest.json',manifest)


if __name__=='__main__':main()
