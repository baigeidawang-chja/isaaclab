"""Paper figures from real 3B-R tables. Raw acceptance is never plot-filtered."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_cobra_brake_hold_review import read,write_json,WHEELS
from run_cobra_numerical_reliability import REVIEW

COLORS=['#0072b2','#d55e00','#009e73','#cc79a7','#333333']
COMBOS=[(.001,.001),(.0005,.0005),(.0005,.001),(.00025,.00025),(.00025,.001)]


def label(r):return f"{r['run_id']}: {r['physics_dt_s']*1000:g}/{r['servo_dt_s']*1000:g} ms"


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();analysis=a.root/'analysis';out=a.root/'figures';out.mkdir(exist_ok=False)
    rows=pd.read_csv(analysis/'reference_comparison.csv').to_dict('records')
    progress={r['run_id']:pd.read_csv(analysis/r['run_id']/'progress.csv') for r in rows}
    dyn={r['run_id']:pd.read_csv(analysis/r['run_id']/'dynamics_windows.csv') for r in rows}
    for k,d in dyn.items():dyn[k]=d[abs(d.window_s-.05)<1e-9]
    def selected(offset=0.,condition='oil'):
        return sorted([r for r in rows if r['offset']==offset and r['condition']==condition],key=lambda r:COMBOS.index((r['physics_dt_s'],r['servo_dt_s'])))
    index=[]
    def save(fig,name,description):
        fig.text(.01,.005,'3B-R | kp_x2; 8% grade; n=1 per curve; deterministic references | physics/servo periods in labels',fontsize=8)
        fig.tight_layout(rect=(0,.03,1,.96));fig.savefig(out/(name+'.png'),dpi=200);fig.savefig(out/(name+'.pdf'))
        plt.close(fig);index.append(dict(figure=name,description=description))
    def decorate(ax,xlabel='Formal physical time (s)'):
        ax.set_xlabel(xlabel);ax.grid(alpha=.25)
    def outside_legend(ax):
        ax.legend(fontsize=7,loc='center left',bbox_to_anchor=(1.01,.5))
    for number,key,ylabel,title,xlim in [
        ('01','actual_progress_m_s','COM interval progress (m/s)','Unbraked reference tracking',(0,30)),
        ('02','cumulative_actual_m','COM displacement from formal start (m)','Unbraked progress and downstream exit',(0,30)),
        ('03','actual_progress_m_s','COM interval progress (m/s)','Acceleration: 50 ms displacement intervals',(14.5,17.5))]:
        fig,axes=plt.subplots(2,2,figsize=(15,9))
        for col,offset in enumerate((0.,-.05)):
            for rowidx,condition in enumerate(('dry','oil')):
                ax=axes[rowidx,col]
                for color,r in zip(COLORS,selected(offset,condition)):
                    d=progress[r['run_id']];ax.plot(d.end_s,d[key],color=color,lw=1,label=label(r))
                    if number=='02' and np.isfinite(r['exit_s']):
                        ax.plot(r['exit_s'],np.interp(r['exit_s'],d.end_s,d[key]),'o',color=color,ms=4)
                if number!='02':ax.step(d.end_s,d.reference_m_s,'k--',where='pre',lw=.8,label='Reference')
                ax.set(xlim=xlim,ylabel=ylabel,title=f'{condition}, origin offset {offset:g} m');decorate(ax)
                outside_legend(ax)
        fig.suptitle(title);save(fig,number+'_'+key,'All20 references; each speed is complete50ms displacement / time; circles=all-wheel exit')
    for number,signals,units,title in [
        ('04',['omega','mismatch_usd_radius_m_s'],['Wheel speed (rad/s)','R omega - wheel-center speed (m/s)'],'Wheel response, original-origin oil; 50 ms means'),
        ('05',['normal_n','contact'],['Normal load (N)','Nonzero-force flag fraction'],'Contact diagnostics, original-origin oil; NOT tangential force')]:
        fig,axes=plt.subplots(4,2,figsize=(15,12),sharex=True)
        for i,q in enumerate(WHEELS):
            for j,signal in enumerate(signals):
                ax=axes[i,j]
                for color,r in zip(COLORS,selected()):
                    d=dyn[r['run_id']];ax.plot(d.end_s,d[q+'_'+signal],color=color,lw=.7,label=label(r))
                ax.set_ylabel(q.replace('_',' ')+'\n'+units[j]);decorate(ax)
        outside_legend(axes[0,0]);fig.suptitle(title)
        save(fig,number+'_wheel_diagnostics',title+'; no raw spike removed from acceptance; raw traces archived')
    fig,axes=plt.subplots(3,2,figsize=(15,10),sharex=True)
    for col,axis in enumerate(('front','rear')):
        qs=[q for q in WHEELS if axis in q]
        for i,key in enumerate(('request','torque','integral')):
            ax=axes[i,col]
            for color,r in zip(COLORS,selected()):
                d=dyn[r['run_id']];ax.plot(d.end_s,d[[q+'_'+key for q in qs]].mean(axis=1),color=color,lw=.9,label=label(r))
            ax.set_ylabel(f'{axis} mean {key} (N m)');decorate(ax)
    outside_legend(axes[0,0]);fig.suptitle('06 Execution history: original-origin oil; 50 ms/axle means')
    save(fig,'06_actuator_history','Request vs submission vs PI memory; not hardware-readable PI')
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for col,offset in enumerate((0.,-.05)):
        for color,r in zip(COLORS,selected(offset)):
            d=dyn[r['run_id']]
            d=d[(d.mid_s>=14.5)&(d.mid_s<=17.5)]
            axes[0,col].plot(d.mid_s,d.system_com_momentum_rate_n,color=color,lw=.8,label=label(r))
            axes[1,col].plot(d.mid_s,d.Fx_est_mean_n-d.gravity_n,color=color,lw=.8,label=label(r))
        axes[0,col].set(ylabel='Five-body COM momentum rate (N)',xlim=(14.5,17.5),title=f'Oil; offset {offset:g} m')
        axes[1,col].set(ylabel='Wheel-dynamics force estimate - gravity (N)',xlim=(14.5,17.5))
        for ax in axes[:,col]:decorate(ax)
    for ax in axes[0]:outside_legend(ax)
    fig.suptitle('07 Momentum and inferred force; different estimates, NOT independent closure proof')
    save(fig,'07_momentum','System COM from5body mass-weighted positions; adjacent50ms mean velocities; unknown losses/constraints')
    fig,ax=plt.subplots(figsize=(15,10))
    ordered=sorted(rows,key=lambda r:(r['offset'],r['condition'],COMBOS.index((r['physics_dt_s'],r['servo_dt_s']))))
    for i,r in enumerate(ordered):
        events=read(analysis/r['run_id']/'events.json')
        for e in events:
            ax.plot([e['onset_s'],e['onset_s']+e['duration_s']],[i,i],color='#d55e00',lw=3 if e['confirmation_s'] is not None else 1)
            if e['confirmation_s'] is not None:ax.scatter(e['confirmation_s'],i,marker='x',c='black',s=28)
            if e['recovery_observed_s'] is not None:ax.scatter(e['recovery_observed_s'],i,marker='^',c='#009e73',s=25)
        if np.isfinite(r['exit_s']):ax.scatter(r['exit_s'],i,marker='o',c='#0072b2',s=22)
    ax.set_yticks(range(len(ordered)),[label(r)+f" {r['condition']} {r['offset']:g}m" for r in ordered],fontsize=8)
    ax.set(xlim=(14,30.3),title='08 Orange: insufficient streak (thin = unconfirmed); x: confirmed failure\nTriangle: end of streak, NOT necessarily recovery from failure; circle: all-wheel exit')
    decorate(ax);save(fig,'08_events','Original20interval labels; a recovery marker is NOT sustained recovery')
    fig,axes=plt.subplots(3,2,figsize=(15,11))
    for col,offset in enumerate((0.,-.05)):
        for color,r in zip(COLORS,selected(offset)):
            dry=next(a for a in rows if a['condition']=='dry' and a['offset']==offset and a['physics_dt_s']==r['physics_dt_s'] and a['servo_dt_s']==r['servo_dt_s'])
            folder=a.root/'preentry'/r['run_id']
            oil,dry_f=[pd.read_csv(folder/f'{x["run_id"]}_enhanced_0.0_features.csv') for x in (r,dry)]
            visible=(oil.time_s>= (8 if offset==0 else 9))&(oil.time_s<= (12 if offset==0 else 13))
            for ax,key,unit in zip(axes[:,col],('axle_residual','imu_ax_m_s2','axle_model_current'),('rad/s','m/s2','A model-derived')):
                ax.plot(oil.time_s[visible],(oil[key]-dry_f[key])[visible],color=color,lw=.85,label=label(r))
                ax.set(xlim=(8 if offset==0 else 9,12 if offset==0 else 13),ylabel=key+'\n'+unit);decorate(ax)
        for ax,threshold in zip(axes[:,col],(.05,.05,.003)):
            ax.axhline(threshold,color='gray',ls='--',lw=.6);ax.axhline(-threshold,color='gray',ls='--',lw=.6)
        axes[0,col].set_title(f'Offset {offset:g} m; enhanced timing, phase0');outside_legend(axes[0,col])
    fig.suptitle('09 Causal features, OFFLINE oil-minus-dry paired evidence, NOT single-vehicle alarms')
    save(fig,'09_early_evidence','Frozen3A thresholds; same-trajectory phase replay not new experiment')
    visibility=pd.read_csv(a.root/'preentry/pair_visibility.csv')
    fig,ax=plt.subplots(figsize=(15,8));oilrows=[r for r in ordered if r['condition']=='oil']
    for i,r in enumerate(oilrows):
        ax.plot([r['first_front_s'],r['first_rear_s']],[i,i],color='gray',lw=2)
        ax.scatter(r['first_front_s'],i,c='green',marker='>');ax.scatter(r['first_rear_s'],i,c='red',marker='<')
        v=visibility[(visibility.pair==r['run_id'])&(visibility['mode']=='enhanced')&(visibility.phase_s==0)&(visibility.signal=='axle_residual')].iloc[0]
        if np.isfinite(v.early_confirmation_s):ax.scatter(v.early_confirmation_s,i,marker='s',c='#0072b2')
        if np.isfinite(v.early_send_s):ax.scatter(v.early_send_s,i,marker='v',c='black')
    ax.set_yticks(range(len(oilrows)),[label(r)+f" offset{r['offset']:g}" for r in oilrows],fontsize=8)
    ax.set_title('10 First-front > to first-rear <; aligned-axle confirmation square; next-send triangle\nGeometric lead is NOT a stopping/holding budget')
    decorate(ax);save(fig,'10_candidate_times','10oil trajectories, causal phase0; wheel-center geometry offline only')
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    for color,r in zip(COLORS,selected()):
        tr=pd.read_csv(analysis/r['run_id']/'trace.csv');initial=read(Path(r['path'])/'initial_state.json')
        origin=float(np.asarray(initial['com_position_w_m'])@np.array([1,0,.08])/np.sqrt(1+.08**2))
        mask=tr.time_s<=3
        axes[0].plot(tr.time_s[mask],1000*(tr.com_s_m[mask]-origin),color=color,label=label(r))
    for name in ('LONG_N_0915_D','LONG_N_0915_O','LONG_S_1015_O','LONG_N_0920_O'):
        tr=pd.read_csv(REVIEW/'analysis'/name/'trace.csv');m=read(REVIEW/name/'metadata.json');send=m['brake_send_s']
        origin=np.interp(send,tr.time_s,tr.com_s_m);mask=tr.time_s>=send
        axes[1].plot(tr.time_s[mask]-send,1000*(tr.com_s_m[mask]-origin),label=name,lw=.9)
    axes[0].set_title('Initial zero command, original oil, 0-3 s');axes[1].set_title('Historical1ms braking, elapsed0-30 s; no new brakes')
    for ax in axes:
        ax.set_ylabel('Signed COM displacement (mm)');decorate(ax,'Elapsed time in indicated window (s)');outside_legend(ax)
    fig.suptitle('11 Zero velocity reference is not fixed-position holding')
    save(fig,'11_rollback','Different time origins explicitly separated; historical long-hold raw data unchanged')
    # Raw high-frequency detail complements the fixed-window dynamics figures.
    fig,axes=plt.subplots(7,1,figsize=(15,17),sharex=True)
    for index_row,(color,r) in enumerate(zip(COLORS,selected())):
        tr=pd.read_csv(analysis/r['run_id']/'trace.csv');part=tr[(tr.time_s>=15)&(tr.time_s<=15.2)]
        for ax,key in zip((axes[0],axes[index_row+1],axes[-1]),('front_left_omega','front_left_normal_n','front_left_torque')):
            ax.plot(part.time_s,part[key],color=color,lw=.6,label=label(r))
        axes[index_row+1].set_title(label(r),fontsize=8,loc='left')
    for ax,unit in zip(axes,['FL omega (rad/s)']+['FL normal load (N)']*5+['FL submitted torque (N m)']):
        ax.set_ylabel(unit);decorate(ax)
    outside_legend(axes[0]);fig.suptitle('12 Unfiltered physical samples, original oil, first200ms after acceleration')
    save(fig,'12_raw_detail','All physical samples shown in bounded window; no clipping or smoothing')
    write_json(out/'index.json',index)


if __name__=='__main__':main()
