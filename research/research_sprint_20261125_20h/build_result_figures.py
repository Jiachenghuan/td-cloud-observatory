"""Scientific result figures from completed confirmation; no outcome-based case selection."""
from pathlib import Path
import hashlib,json,sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];EX=HERE/'execution';OUT=ROOT/'output/research_sprint_20261125_20h/figures'
sys.path.insert(0,str(ROOT/'research/problem_research_20261029/design/research_v6_10h/catboost_deps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
NAVY,BLUE,TEAL,ORANGE,GRAY='#19364b','#376b9e','#4c958b','#ba6a32','#607080'
SEEDS=[2026111201,2026111211,2026111221]

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(fig,name,metadata):
    OUT.mkdir(parents=True,exist_ok=True)
    for suffix in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{suffix}',dpi=250,facecolor='white',bbox_inches='tight',pad_inches=.12)
    plt.close(fig);metadata.update(code_sha256=sha(Path(__file__)),statistics_sha256=sha(HERE/'design/FINAL_STATISTICS.json'))
    (OUT/f'{name}_METADATA.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
def style(ax):
    ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='x',color='#e4eaee',linewidth=.6)

def primary(stats,selection):
    p=stats['primary_comparison'];b=selection['baseline'];c=selection['candidate']
    fig=plt.figure(figsize=(12,8.6));gs=fig.add_gridspec(2,2,width_ratios=[1.12,1.15],height_ratios=[1.35,1],left=.08,right=.97,bottom=.12,top=.90,hspace=.52,wspace=.42)
    ax=fig.add_subplot(gs[0,0]);style(ax);rows=stats['policy_table'];y=np.arange(len(rows))
    labels=[f'{r["config"]} · epoch {r["epoch"]}' for r in rows];values=np.array([r['G'] for r in rows])*100
    colors=[TEAL if r['config']=='E' else BLUE if (r['config'],r['epoch'])==(b['config'],b['epoch']) else '#aebdc7' for r in rows]
    ax.barh(y,values,color=colors,height=.62);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,max(values)*1.25)
    for yy,v in zip(y,values):ax.text(v+max(values)*.025,yy,f'{v:.3f}',va='center',fontsize=10)
    ax.set_xlabel('Radial G (percentage points; lower is better)');ax.set_title('a  All fixed / selected policies',loc='left',weight='bold',color=NAVY)
    ax=fig.add_subplot(gs[1,0]);style(ax);diff=p['mean_difference']*100;lo,hi=np.array(p['CI95'])*100
    span=max(abs(lo),abs(hi),abs(diff),.01)*1.35;ax.set_xlim(-span,span);ax.axvline(0,color=GRAY,lw=1)
    ax.errorbar(diff,0,xerr=[[diff-lo],[hi-diff]],fmt='o',color=TEAL,ms=8,lw=2,capsize=5)
    ax.set_ylim(-1,1);ax.set_yticks([0],[f'E({c["epoch"]}) − {b["config"]}({b["epoch"]})']);ax.set_xlabel('ΔG (percentage points; left favors E)')
    ax.set_title('b  Frozen primary comparison',loc='left',weight='bold',color=NAVY)
    ax.text(.03,.95,f'Δ = {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]\np = {p["signflip"]["p_value"]:.4g} (one-sided)\nRelative reduction: {100*p["relative_G_reduction"]:.2f}%\nMSE ratio: {p["MSE_ratio"]:.4f}',transform=ax.transAxes,va='top',fontsize=10)
    ax=fig.add_subplot(gs[:,1]);style(ax);deltas=np.array(p['storm_differences'])*100;y=np.arange(len(deltas));ax.axvline(0,color=GRAY,lw=1)
    ax.hlines(y,0,deltas,color=[TEAL if x<0 else ORANGE for x in deltas],linewidth=1.2);ax.scatter(deltas,y,c=[TEAL if x<0 else ORANGE for x in deltas],s=23,zorder=3)
    ax.set_yticks(y,p['storms'],fontsize=7.5);ax.invert_yaxis();ax.set_xlabel('Per-storm ΔG (percentage points)');ax.set_title('c  Every confirmation storm',loc='left',weight='bold',color=NAVY)
    fig.suptitle(f'Fresh confirmation: {stats["new_storms"]} storms · {stats["new_passes"]} overpasses · {stats["new_cells"]:,} cells',x=.08,ha='left',weight='bold',fontsize=14,color=NAVY)
    gates=p['practical_gate'];message='E adopted by the fixed project rule' if gates['all'] else 'E not adopted; frozen comparator retained'
    fig.text(.08,.055,f'{message}.  Gates: interval {"pass" if gates["CI"] else "fail"} · ≥5% reduction {"pass" if gates["relative_G"] else "fail"} · MSE ≤1.02 {"pass" if gates["MSE"] else "fail"}',fontsize=10,color=NAVY)
    fig.text(.08,.025,'Storm-paired interval; fitted models fixed. B0: original 160 epochs. Other epochs: continuation from B0. Three seeds, eight transforms.',fontsize=8.7,color=GRAY)
    save(fig,'F2_confirmation',dict(primary=p,policy_table=rows,storm_order='lexicographic; all storms shown'))

def mechanisms(stats):
    rows=stats['mechanism_family']['results'];fig,ax=plt.subplots(figsize=(11.8,5.0));fig.subplots_adjust(left=.17,right=.67,bottom=.23,top=.80);style(ax)
    labels={'D_C':'D − C  |  PMW on overlap','E_D':'E − D  |  budget redistribution','E_C':'E − C  |  total PMW strategy','I_C':'I − C  |  IR self-distillation','E_I':'E − I  |  teacher strategies'}
    for i,r in enumerate(rows):
        d=r['mean_difference']*100;lo,hi=np.array(r['CI95'])*100;color=TEAL if d<0 else ORANGE
        ax.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt='o',ms=7,color=color,lw=2,capsize=4)
        ax.text(1.04,i,f'{r["p_Holm"]:.4g}',transform=ax.get_yaxis_transform(),va='center',fontsize=11)
        ax.text(1.33,i,f'{r["MSE_difference"]:+.5f}',transform=ax.get_yaxis_transform(),va='center',fontsize=11)
    ax.axvline(0,color=GRAY,lw=1);ax.set_yticks(range(5),[labels[r['candidate']+'_'+r['comparator']] for r in rows],fontsize=10);ax.invert_yaxis();ax.set_ylim(4.6,-.6);ax.set_xlabel('ΔG (percentage points; left favors first-listed method)')
    ax.text(1.04,1.08,'Holm p',transform=ax.transAxes,fontsize=10,weight='bold',color=NAVY);ax.text(1.33,1.08,'Δ cell MSE',transform=ax.transAxes,fontsize=10,weight='bold',color=NAVY)
    fig.suptitle('Five prespecified mechanism contrasts',x=.07,y=.96,ha='left',weight='bold',fontsize=15,color=NAVY)
    fig.text(.07,.88,'Common 40 continuation epochs · equal three-seed probability ensembles · same confirmation storms',fontsize=10,color=GRAY)
    fig.text(.07,.085,'Intervals: paired-storm 95% bootstrap, descriptive and not simultaneous. Holm p: two-sided sign-flip tests, family size five.',fontsize=9.2,color=GRAY)
    fig.text(.07,.035,'E − D reallocates a fixed KD budget. E − I compares teacher strategies with different capacities and target-support construction.',fontsize=9.2,color=GRAY)
    save(fig,'F3_mechanisms',stats['mechanism_family'].copy())

def policy_maps(choice,wanted,locks):
    result={pid:np.zeros((4,65,65),float) for pid in wanted}
    for seed in SEEDS:
        m,e=choice['config'],choice['epoch'];path=EX/'confirmation_predictions'/m/f'seed{seed}'/f'PRED_epoch{e}.npz'
        entry=locks[(m,seed,e)];assert sha(path)==entry['prediction_sha256']
        with np.load(path) as z:
            fine=z['fine_prob'];pids=z['pass_id']
            for pid in wanted:
                i=list(pids).index(pid);q=fine[i].astype(float);q=np.maximum(q,0);q/=q.sum(0,keepdims=True)
                result[pid]+=q.reshape(4,65,4,65,4).mean((2,4))/3
    return result

def cases(stats,selection):
    ready=read(EX/'confirmation_inputs/READY.json');records=ready['records'];storms=sorted({r['storm'] for r in records})
    chosen=[storms[i] for i in sorted(set([0,len(storms)//2,len(storms)-1]))]
    # Pass identifiers end in the acquisition UTC timestamp; lexicographic ordering
    # inside a storm agrees with the frozen chronological source order here.
    case_records=[min((r for r in records if r['storm']==s),key=lambda r:r['pass_id'][-14:]) for s in chosen];wanted=[r['pass_id'] for r in case_records]
    lock=read(HERE/'design/CONFIRMATION_PREDICTIONS_LOCK.json');entries={(r['config'],r['seed'],r['epoch']):r for r in lock['predictions']}
    a=policy_maps(selection['candidate'],wanted,entries);b=policy_maps(selection['baseline'],wanted,entries)
    refpath=EX/'confirmation_reference/REFERENCE.npz';assert sha(refpath)==stats['reference_sha256']
    with np.load(refpath) as z:d={k:z[k].copy() for k in ['Yclasses','pass_id','xy','storm']}
    pmw={};valid={}
    if lock['PMW_diagnostic']['status']=='FROZEN_BLIND_PMW_DIAGNOSTIC':
        path=EX/'teacher_confirmation_diagnostic/PREDICTIONS.npz';assert sha(path)==lock['PMW_diagnostic']['prediction_sha256']
        with np.load(path) as z:
            pids=list(z['pass_id']);q=z['probability'];v=z['feature_valid']
            for pid in wanted:pmw[pid]=q[pids.index(pid)];valid[pid]=v[pids.index(pid)]
    ncol=5 if pmw else 4;fig,axes=plt.subplots(len(chosen),ncol,figsize=(12,8.2),squeeze=False)
    fig.subplots_adjust(left=.065,right=.97,bottom=.18,top=.90,wspace=.15,hspace=.20)
    titles=['Current B13 (K)','Radar reference',f'B*: {selection["baseline"]["config"]}','Expanded PMW: E']+(['Frozen PMW teacher'] if pmw else [])
    metadata=[]
    cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#f1f3f5');ir_cmap=plt.get_cmap('gray_r').copy();ir_cmap.set_bad('#f1f3f5')
    for row,record in enumerate(case_records):
        pid=record['pass_id'];path=EX/'confirmation_inputs'/Path(record['file']).name;assert sha(path)==record['sha256']
        with np.load(path) as z:x=z['X'].astype(float)
        temp=x[8,:520,:520]*30+235;temp[x[11,:520,:520]<.5]=np.nan
        ref=np.full((4,65,65),np.nan);take=d['pass_id']==pid;xx=(d['xy'][take,0]/16+32).astype(int);yy=(d['xy'][take,1]/16+32).astype(int);ref[:,yy,xx]=d['Yclasses'][take].T
        mask=np.isfinite(ref[0]);original_count=int(mask.sum())
        if pmw:mask&=valid[pid]
        maps=[temp]+[np.where(mask,q[2],np.nan) for q in [ref,b[pid],a[pid]]]+([np.where(mask,pmw[pid][2],np.nan)] if pmw else [])
        for col,data in enumerate(maps):
            ax=axes[row,col];im=ax.imshow(data,origin='lower',extent=[-520,520,-520,520],cmap=ir_cmap if col==0 else cmap,vmin=190 if col==0 else 0,vmax=300 if col==0 else 1,interpolation='nearest')
            if col==0:ir_image=im
            else:composition_image=im
            ax.add_patch(Circle((0,0),500,fill=False,color=GRAY,lw=.6));ax.plot(0,0,'+',color=ORANGE,ms=5,mew=1)
            ax.set_xticks([-500,0,500]);ax.set_yticks([-500,0,500]);ax.tick_params(labelsize=7.5)
            if row==0:ax.set_title(titles[col],fontsize=9.5,weight='bold',color=NAVY)
            if col==0:ax.set_ylabel(record['storm']+'\nNorthward distance (km)',fontsize=8.5)
            else:ax.set_yticklabels([])
            if row==len(chosen)-1:ax.set_xlabel('Eastward distance (km)',fontsize=8.2)
        metadata.append(dict(storm=record['storm'],pass_id=pid,reference_cells=original_count,common_display_cells=int(mask.sum()),case_rule='first/middle/last lexicographic storm, earliest eligible pass'))
    cb1=fig.add_axes([.09,.09,.21,.015]);fig.colorbar(ir_image,cax=cb1,orientation='horizontal',label='B13 brightness temperature (K)')
    cb2=fig.add_axes([.43,.09,.43,.015]);fig.colorbar(composition_image,cax=cb2,orientation='horizontal',label='Convective fraction (common observed support)')
    fig.suptitle('Fixed confirmation examples: no outcome-based scene selection',x=.065,y=.97,ha='left',fontsize=14,weight='bold',color=NAVY)
    fig.text(.065,.012,'Gray areas in composition panels are unverified / unavailable and are not scored as no rain. Common 0–1 composition scale for all methods.',fontsize=8.8,color=GRAY)
    save(fig,'F5_fixed_cases',dict(cases=metadata,case_rule=read(HERE/'FIGURE_PLAN.json')['figures'][4]['case_rule'],all_composition_panels_common_support=True,full_domain_truth_claimed=False))

def main():
    stats=read(HERE/'design/FINAL_STATISTICS.json');assert stats['status']=='COMPLETE_FIXED_CONFIRMATION_STATISTICS'
    selection=read(HERE/'design/DEVELOPMENT_SELECTION.json');assert stats['selection_sha256']==sha(HERE/'design/DEVELOPMENT_SELECTION.json')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    primary(stats,selection);mechanisms(stats);cases(stats,selection);print('RESULT_FIGURES_COMPLETE')

if __name__=='__main__':main()
