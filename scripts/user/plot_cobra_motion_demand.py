"""Fifteen publication figures from real3C1 CSVs; no synthetic trajectory plots."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_cobra_motion_demand import read, write_json, WHEELS

COLORS=['#2468a2','#d04c32','#32835a','#925b9c']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    out=root/'figures';out.mkdir(exist_ok=True)
    result=pd.read_csv(root/'results.csv').set_index('id');cross=pd.read_csv(root/'cross_evaluation.csv')
    data={};progress={}
    for label in result.index:
        z=pd.read_csv(root/'detail'/label/'dynamics_windows.csv');data[label]=z[z.window_s==.05].reset_index(drop=True)
        progress[label]=pd.read_csv(root/'analysis'/label/'progress.csv')
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2,'pdf.fonttype':42})
    figures=[]
    def save(fig,num,name,caption):
        fig.suptitle(f'3C-1 | {name} | physics0.5ms / servo1ms / control50ms',fontsize=13)
        fig.text(.02,.012,caption,fontsize=8)
        fig.tight_layout(rect=(0,.045,1,.95))
        stem=f'{num:02d}_{name.replace(" ","_")}'
        fig.savefig(out/(stem+'.png'),dpi=220);fig.savefig(out/(stem+'.pdf'));plt.close(fig)
        figures.append(dict(number=num,file=stem,caption=caption,manual_review='pending'))
    def speed(ax,label,ref=False):
        z=progress[label];color=COLORS[int(label[1])-1]
        ax.plot(z.end_s,z.actual_progress_m_s,label=label,color=color,ls='-' if label.endswith('O') else '--',lw=1)
        if ref:ax.step(z.start_s,z.reference_m_s,where='post',color='black',lw=.9,label='task reference')
        ax.set_ylabel('Progress [m/s]');ax.set_xlabel('Formal time [s]')
    fig,axes=plt.subplots(3,2,figsize=(13,10))
    for ax,label in zip(axes.flat,result.index):
        speed(ax,label,True);ax.set_title(label);ax.axvline(30,color='gray',ls=':');ax.legend(fontsize=8)
    save(fig,1,'Reference and measured progress','Six physical trajectories; V2-D reused. Progress from complete50ms base-COM displacements; no extrapolation.')
    fig,ax=plt.subplots(figsize=(12,6))
    for label,z in progress.items():
        line=ax.plot(z.end_s,z.cumulative_actual_m,label=label,ls='-' if label.endswith('O') else '--')[0]
        ex=result.loc[label,'exit_s']
        if pd.notna(ex):ax.scatter(ex,np.interp(ex,z.end_s,z.cumulative_actual_m),color=line.get_color(),marker='x')
    ax.set(xlabel='Formal time [s]',ylabel='Base COM displacement [m]');ax.legend(ncol=3)
    save(fig,2,'Cumulative progress and exit','Cross markers: first all-wheel downstream exit; each trace ends at its own valid observation horizon.')
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True)
    for ax,k in zip(axes,('V1','V2','V3')):
        speed(ax,k+'-D');speed(ax,k+'-O',True);ax.set_xlim(14,20);ax.legend()
    save(fig,3,'Demand transition 14 to20s','Actual interval progress, task ZOH reference; identical axes in time, no center filtering.')
    fig,axes=plt.subplots(3,1,figsize=(12,10))
    for ax,k in zip(axes,('V1','V2','V3')):
        label=k+'-O';speed(ax,label,True);z=progress[label]
        ax.step(z.start_s,.5*z.reference_m_s,where='post',label='50percent threshold',color='gray',ls=':');ax.legend()
    save(fig,4,'Actual motion and evaluation threshold','Frozen task predicate; a reference change can change a label without a physical velocity drop.')
    for number,title,suffix,unit in ((5,'Oil wheel speed','omega','rad/s'),(6,'Oil wheel ground mismatch','mismatch_collision_m_s','m/s')):
        fig,axes=plt.subplots(4,3,figsize=(15,12),sharex='col')
        for col,k in enumerate(('V1','V2','V3')):
            z=data[k+'-O']
            for row,q in enumerate(WHEELS):
                ax=axes[row,col];ax.plot(z.end_s,z[q+'_'+suffix],lw=.8)
                if number==5:
                    ax.fill_between(z.end_s,z[q+'_raw_omega_min'],z[q+'_raw_omega_max'],alpha=.2,label='raw50ms range')
                    ax.plot(z.end_s,z[q+'_message'],'k--',lw=.7,label='decoded target')
                ax.set_title(k+'-O '+q);ax.set_ylabel(unit);ax.set_xlabel('Formal time [s]')
        if number==5:axes[0,0].legend(fontsize=8)
        save(fig,number,title,'50ms means; wheel mismatch uses collision radius .03725m and same-interval wheel-center difference, offline only.')
    fig,axes=plt.subplots(3,3,figsize=(16,10),sharex='col')
    for col,k in enumerate(('V1','V2','V3')):
        z=data[k+'-O']
        for row,key in enumerate(('request','torque','integral')):
            for q,color in zip(WHEELS,COLORS):axes[row,col].plot(z.end_s,z[q+'_'+key],color=color,label=q,lw=.7)
            axes[row,col].set_title(k+'-O '+key);axes[row,col].set_ylabel('N m');axes[row,col].set_xlabel('Formal time [s]')
    axes[0,0].legend(fontsize=7)
    save(fig,7,'Actuator torque and PI memory','50ms means. Model current equals submitted torque/.30; not measured Iq. No actuator retuning.')
    fig,axes=plt.subplots(3,2,figsize=(14,10))
    for row,k in enumerate(('V1','V2','V3')):
        z=data[k+'-O']
        for q,color in zip(WHEELS,COLORS):
            axes[row,0].plot(z.end_s,z[q+'_normal_n'],label=q,color=color,lw=.7)
            axes[row,1].plot(z.end_s,z[q+'_contact'],label=q,color=color,lw=.7)
        axes[row,0].set_ylabel(k+'-O normal [N]');axes[row,1].set_ylabel('Contact sample fraction')
        for ax in axes[row]:ax.set_xlabel('Formal time [s]')
    axes[0,0].legend(fontsize=7);axes[0,1].legend(fontsize=7)
    save(fig,8,'Normal loads and contact records','50ms means/fractions of raw0.5ms records. Zero contact record does not prove real tire airborne; normal is not traction.')
    fig,axes=plt.subplots(3,2,figsize=(14,10),sharex=True)
    basis=read(root/'detail/V1-O/dynamics_basis.json')
    for row,k in enumerate(('V1','V2','V3')):
        z=data[k+'-O']
        for key in ('estimated_total_Fx_n','required_force_n'):
            axes[row,0].plot(z.end_s,z[key],label=key,lw=.8)
        for key,ls in (('gravity_n','-.'),('ideal_static_upper_n',':')):axes[row,0].axhline(basis[key],color='gray',ls=ls,label=key)
        axes[row,1].plot(z.end_s,z.unclosed_impulse_ns,label='unclosed impulse',lw=.8)
        axes[row,0].set_ylabel(k+'-O force [N]');axes[row,1].set_ylabel('N s')
        for ax in axes[row]:ax.set_xlim(14,20);ax.set_xlabel('Formal time [s]');ax.legend(fontsize=7)
    save(fig,9,'Traction demand and momentum','50ms windows. Axle inverse Fx omits unknown losses; unclosed impulse is not measured rolling resistance.200ms data also saved.')
    fig,ax=plt.subplots(figsize=(13,6))
    markers={'first_front_s':('>','front','#2468a2'),'first_rear_s':('<','first rear','#d07a25'),
             'failure_confirm_s':('x','failure','#b52a37'),'first_recovery_s':('o','first recovery','#159ca8'),
             'exit_s':('s','all exit','#32835a'),'evaluation_end_s':('|','end','#666666')}
    for i,label in enumerate(result.index):
        ax.hlines(i,0,result.loc[label,'evaluation_end_s'],color='lightgray')
        for key,(marker,legend,color) in markers.items():
            v=result.loc[label,key]
            if pd.notna(v):ax.scatter(v,i,marker=marker,s=65,color=color)
    for marker,legend,color in markers.values():
        ax.scatter([],[],marker=marker,s=65,color=color,label=legend)
    ax.set(yticks=range(6),yticklabels=result.index,xlabel='Formal time [s]')
    ax.legend(ncol=6,loc='lower center',bbox_to_anchor=(.5,1.01),fontsize=9)
    save(fig,10,'Observed event sequence','Missing markers mean not observed/NA, not t=0. One physical run per condition, no random-repeat inference.')
    for num,condition in ((11,'dry'),(12,'oil')):
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        c=cross[cross.condition==condition]
        for ax,key,title in zip(axes,('failure_count','bad_duration_s'),('Confirmed episodes','Total insufficient duration [s]')):
            matrix=c.pivot(index='trajectory',columns='evaluation',values=key).loc[['V1','V2','V3'],['V1','V2','V3']]
            im=ax.imshow(matrix,cmap='YlOrRd',vmin=0);fig.colorbar(im,ax=ax,shrink=.75)
            for i in range(3):
                for j in range(3):
                    value=matrix.iloc[i,j]
                    ax.text(j,i,f'{value:.2f}',ha='center',va='center',
                            color='white' if im.norm(value)>.6 else 'black')
            ax.set(xticks=range(3),xticklabels=matrix.columns,yticks=range(3),yticklabels=matrix.index,
                   xlabel='Offline evaluation reference',ylabel='Actual physical trajectory',title=title);ax.grid(False)
        save(fig,num,condition+' reference cross evaluation','Shared0-30s. Off-diagonal cells change labels only, NOT physical counterfactuals or additional experiments.')
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for row,c in enumerate(('D','O')):
        base=data['V1-'+c]
        for k in ('V2','V3'):
            z=data[k+'-'+c];n=min(len(z),len(base),300)
            axes[row,0].plot(base.end_s.iloc[:n],z.slope_speed_m_s.iloc[:n]-base.slope_speed_m_s.iloc[:n],label=k+' minus V1')
        axes[row,0].set_ylabel(c+' pre15 velocity difference [m/s]');axes[row,0].legend()
        for k in ('V1','V2','V3'):speed(axes[row,1],k+'-'+c)
        axes[row,1].set_xlim(15,max(result.loc['V1-'+c,'evaluation_end_s'],30));axes[row,1].legend()
    save(fig,13,'Shared history different future demand','Pre15 physical difference, completed observation histories and execution queues audited separately; future labels not features.')
    visibility=pd.read_csv(root/'causal/visibility.csv')
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True)
    for ax,k in zip(axes,('V1','V2','V3')):
        fa,fb=[pd.read_csv(root/'causal'/f'{k}-{c}_enhanced_0.0.csv') for c in ('D','O')]
        delta=fb.axle_residual-fa.axle_residual
        ax.plot(fb.time_s,delta,label=k+' paired axle residual')
        ax.axhline(.05,color='gray',ls=':');ax.axhline(-.05,color='gray',ls=':')
        r=visibility[(visibility.pair==k+'-O')&(visibility['mode']=='enhanced')&(visibility.phase_s==0)&(visibility.signal=='axle_residual')].iloc[0]
        for key,color in (('first_front_s','green'),('early_send_s','orange'),('first_rear_s','red')):
            if pd.notna(r[key]):ax.axvline(r[key],color=color,ls='--',label=f'{key} {r[key]:.3f}s')
        limit=max(.06,float(abs(delta[(fb.time_s>=8)&(fb.time_s<=13)]).max()))*1.2
        ax.set_xlim(8,13);ax.set_ylim(-limit,limit);ax.set_ylabel('rad/s');ax.legend(fontsize=8)
    axes[-1].set_xlabel('Formal time [s]')
    save(fig,14,'Early evidence and rear entry','Enhanced timing phase0, frozen paired threshold. Not a single-vehicle alarm or validated braking budget. Other phases/modes in CSV.')
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    labels=list(result.index);x=np.arange(6)
    axes[0].bar(x,result.deficit_eligible_m);axes[0].set_ylabel('Eligible positive deficit [m]');axes[0].set_title('Own complete observation window')
    diag=cross[cross.trajectory==cross.evaluation]
    vals=[diag[(diag.trajectory==s[:2])&(diag.condition==('dry' if s.endswith('D') else 'oil'))].deficit_eligible_m.iloc[0] for s in labels]
    axes[1].bar(x,vals);axes[1].set_ylabel('Eligible positive deficit [m]');axes[1].set_title('Shared0-30s')
    for ax in axes[:2]:ax.set_xticks(x,labels,rotation=35)
    delays=[result.loc[k+'-O','exit_s']-result.loc[k+'-D','exit_s'] for k in ('V1','V2','V3')]
    axes[2].bar(range(3),delays);axes[2].set_xticks(range(3),['V1','V2','V3']);axes[2].set_ylabel('Oil minus dry exit time [s]')
    for i,d in enumerate(delays):
        if pd.isna(d):axes[2].text(i,0,'NA',ha='center')
    save(fig,15,'Progress deficit and passage cost','Own-window deficit is not equal-time performance. Right panel uses first all-wheel exit; absent exit is censored, not zero.')
    write_json(out/'figure_manifest.json',figures)


if __name__=='__main__':main()
