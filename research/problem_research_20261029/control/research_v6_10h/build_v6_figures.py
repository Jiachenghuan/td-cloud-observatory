"""Scientific figures from saved predictions and metrics, never hand-entered scores."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/research_temporal_v6';OUT.mkdir(parents=True,exist_ok=True)
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc');plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':190})
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(name):plt.savefig(OUT/(name+'.png'),bbox_inches='tight');plt.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close()
def label(name):
 table={'local144':'Local CNN (matched capacity)','context64':'Pyramid + attention','context_motion':'Motion context','profile7':'Profile auxiliary','gprof_ce':'GPROF-IR adaptation','HGB':'HGB','CatBoost':'CatBoost','aligned_coarse_none':'Coarse / no alignment','aligned_coarse_learned':'Coarse / learned alignment','aligned_native_none':'Native / no alignment','aligned_native_learned':'Native / learned alignment'}
 table.update(context_motion_vector='Motion (vector-correct)',context_eulerian='Eulerian control',context_repeat_current='Current-repeat control',aligned_coarse_pointmatched='Pointwise (matched MACs)')
 table.update(aligned_coarse_motionraw='Motion-registered fine mixture')
 table.update(distributional_noextra_wv='Final backbone: duplicate spectrum',distributional_current_repeat='Final backbone: current repeated')
 return ' + '.join(table.get(v,v) for v in name.split('__'))

def method_figure():
 # Architecture of the observed probability-aggregation family, not a new operator claim.
 fig,ax=plt.subplots(figsize=(10,5));ax.set_xlim(0,10);ax.set_ylim(0,5);ax.axis('off')
 from matplotlib.patches import FancyBboxPatch
 def box(x,y,w,h,text,color='#e9f1f4'):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',facecolor=color,edgecolor='#587889',linewidth=1));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
 def arrow(start,end):ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color='#587889',lw=1.4))
 box(.1,1.95,1.5,1.1,'4 IR bands\n3 times + xy\n2 view fields')
 box(2,3.25,2.1,.9,'Fine encoder\n3x3 / matched 1x1')
 box(4.6,3.25,2.05,.9,'Fine local logits\n4 classes')
 box(2,.65,2.1,1.05,'Cell summaries\nmean / std / min / max\n+ learned mean / max')
 box(4.6,.65,2.05,1.05,'Pyramid + attention\ncoarse context logits')
 box(7.2,2.45,2.6,.9,'Local + context logits\nsoftmax at fine locations','#e7f0e4')
 box(7.2,.65,2.6,.9,'Mean over 8x8 locations\n16 km class fractions','#e7f0e4')
 arrow((1.6,2.75),(2,3.7));arrow((1.6,2.2),(2,1.2));arrow((4.1,3.7),(4.6,3.7));arrow((4.1,1.15),(4.6,1.15));arrow((3.05,3.25),(3.05,1.7));arrow((6.65,3.7),(7.65,3.35));arrow((6.65,1.2),(7.65,2.45));arrow((8.5,2.45),(8.5,1.55))
 ax.text(.1,4.65,'Context-conditioned probability aggregation',fontsize=14,fontweight='bold');ax.text(.1,.12,'2 km sampling is a latent representation; validation is at 16 km on common observed radar support.',fontsize=9,color='#587889');save('00_method')

def development_figures():
 dev=read(HERE/'DEVELOPMENT_COMPLETE_ANALYSIS.json');fact=read(HERE/'FACTORIAL_INTERACTIONS.json')
 method_figure()
 table=dev['table'];fig,ax=plt.subplots(figsize=(8,4.6));families=sorted(set(v['family'] for v in table));colors=plt.get_cmap('tab10')
 for j,family in enumerate(families):
  rows=[v for v in table if v['family']==family];ax.scatter([v['radial_G']*100 for v in rows],[v['cell_MSE']*1000 for v in rows],s=35,alpha=.8,color=colors(j),label=family.removesuffix('_v1'))
 ax.set(xlabel='Development radial G (percentage points; lower is better)',ylabel='Four-class MSE × 1000',title=f'All {len(table)} completed exploratory neural configurations');ax.legend(fontsize=7,ncol=3);ax.grid(alpha=.18);save('01_exploration')
 selected=[v for v in dev['comparisons'] if v['checkpoint_setting']=='selected_G'];labels={'spectral_extra_band':'Additional WV information','temporal_information':'Past frames vs repeated current','global_vs_equal_capacity_local':'Global vs matched local capacity','joint_subpixel_vs_marginal':'Joint vs marginal subpixel features','vertical_vs_repeated_surface':'Vertical profile vs repeated surface','vertical_vs_location_null':'True vs shuffled profile targets','native_vs_spatial_null':'Native location vs spatial null','geometry_learned_vs_none':'Learned registration alone','joint_geometry_native_vs_none':'Registration + native supervision'}
 fig,ax=plt.subplots(figsize=(8,5.2))
 for i,r in enumerate(selected):
  q=r['metrics']['radial_G'];mu=q['difference']*100;lo,hi=np.array(q['paired_storm_CI95'])*100;ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt='o',color='#216e87',capsize=3)
 ax.axvline(0,color='gray',lw=1);ax.set_yticks(range(len(selected)),[labels[v['comparison']] for v in selected]);ax.invert_yaxis();ax.set(xlabel='Candidate minus control G (percentage points; 95% storm CI)',title='Original 40 storms: exploratory ablations, individually selected checkpoints');ax.grid(axis='x',alpha=.2);save('02_ablation_forest')
 fig,axs=plt.subplots(1,2,figsize=(8,3.5));seeds=dev['auxiliary_three_seeds']
 for ax,key,title,scale in zip(axs,['G','MSE'],['Radial G (percentage points)','Four-class MSE x 1000'],[100,1000]):
  for j,s in enumerate(seeds):q=s[key];ax.plot([0,1],[q['baseline']*scale,q['candidate']*scale],'-o',label=str(s['seed'])[-4:])
  ax.set_xticks([0,1],['Context\nonly','Profile\nauxiliary']);ax.set_title(title);ax.grid(alpha=.2);ax.legend(title='Seed',fontsize=7)
 fig.tight_layout();save('03_seed_replication')
 fig,axs=plt.subplots(2,2,figsize=(8,6));v=fact['results']['native_by_alignment']['common_epoch_metrics']
 for row,ep in enumerate(['80','160']):
  for col,metric in enumerate(['radial_G','cell_MSE']):
   q=v[ep][metric];c=q['cells'];arr=np.array([[c['C0'],c['Ch']],[c['N0'],c['Nh']]])*(100 if col==0 else 1000);ax=axs[row,col];ax.imshow(arr,cmap='Blues_r');ax.set_xticks([0,1],['No alignment','Learned alignment']);ax.set_yticks([0,1],['Coarse loss','+ Native loss']);ax.set_title(f'{ep} epochs | '+('G (pp)' if col==0 else 'MSE × 1000'))
   for i in range(2):
    for j in range(2):ax.text(j,i,f'{arr[i,j]:.3f}',ha='center',va='center',color='black',bbox=dict(facecolor='white',alpha=.7,edgecolor='none',pad=2))
 fig.tight_layout();save('04_factorial_common_epochs')

def main():
 development_figures()
 fresh=read(HERE/'fresh_confirmation_v1/RESULT.json');lock=read(HERE/'CONFIRMATION_LOCK.json')
 from analyze_expanded_factorial import main as expanded_factorial
 ef=expanded_factorial();fig,axs=plt.subplots(2,2,figsize=(8,6))
 for row,setting in enumerate(['160','160_tta']):
  for col,metric in enumerate(['radial_G','cell_MSE']):
   q=ef['results'][setting][metric];c=q['cells'];arr=np.array([[c['C0'],c['Ch']],[c['N0'],c['Nh']]])*(100 if col==0 else 1000);ax=axs[row,col];ax.imshow(arr,cmap='Blues_r');ax.set_xticks([0,1],['No alignment','Learned alignment']);ax.set_yticks([0,1],['Coarse loss','+ Native loss']);ax.set_title(('160 epochs + TTA' if setting.endswith('tta') else '160 epochs')+' | '+('G (pp)' if col==0 else 'MSE x 1000'))
   for i in range(2):
    for j in range(2):ax.text(j,i,f'{arr[i,j]:.3f}',ha='center',va='center',color='black',bbox=dict(facecolor='white',alpha=.7,edgecolor='none',pad=2))
 fig.tight_layout();save('04b_expanded_factorial')
 names=list(lock['records']);names=sorted(names,key=lambda n:lock['records'][n]['metrics']['macro']['radial_G']);primary=[fresh['principal_comparator'],fresh['principal_candidate']];names+= [n for n in primary if n not in names];fig,axs=plt.subplots(1,2,figsize=(8,6));ev=fresh['evaluations']
 for ax,key,title,scale in zip(axs,['radial_G','cell_MSE'],['Fresh 20 storms: radial G','Four-class composition MSE'],[100,1000]):
  vals=[ev[n]['composition']['macro'][key]*scale for n in names];cc=['#d56a32' if n==primary[1] else '#234d68' if n==primary[0] else '#9fbcc7' for n in names];ax.barh(range(len(names)),vals,color=cc);ax.invert_yaxis();ax.set_title(title);ax.set_yticks(range(len(names)),[('Frozen candidate' if n==primary[1] else 'Frozen comparator' if n==primary[0] else label(n)) for n in names] if key=='radial_G' else ['']*len(names));ax.grid(axis='x',alpha=.15);ax.set_xlabel('Percentage points' if key=='radial_G' else 'MSE × 1000')
  for i,value in enumerate(vals):ax.text(value,i,f' {value:.3f}',va='center',fontsize=7)
 fig.tight_layout();save('05_fresh_models')
 aa={v['storm']:v['radial_G'] for v in ev[primary[1]]['composition']['perstorm']};cc={v['storm']:v['radial_G'] for v in ev[primary[0]]['composition']['perstorm']};ss=sorted(aa);delta=np.array([aa[s]-cc[s] for s in ss])*100;fig,ax=plt.subplots(figsize=(8,5));ax.barh(ss,delta,color=np.where(delta<0,'#247a87','#d38262'));ax.axvline(0,c='gray',lw=1);ax.invert_yaxis();ax.set(xlabel='Frozen candidate minus frozen comparator G (percentage points)',title='Every external storm, fixed identity order');save('06_all_external_storms')
 secondary=read(HERE/'fresh_confirmation_v1/MOTION_SECONDARY_RESULT.json');rr=next(r for r in secondary['contrasts'] if r['name']=='distributional_vs_strong_standard');aa={v['storm']:v['radial_G'] for v in ev[rr['candidate']]['composition']['perstorm']};cc={v['storm']:v['radial_G'] for v in ev[rr['comparator']]['composition']['perstorm']};ss=sorted(aa);delta=np.array([aa[s]-cc[s] for s in ss])*100;fig,axs=plt.subplots(1,2,figsize=(10,5));axs[0].barh(ss,delta,color=np.where(delta<0,'#247a87','#d38262'));axs[0].axvline(0,c='gray',lw=1);axs[0].invert_yaxis();axs[0].set(xlabel='Candidate minus standard G (pp)',title='Preregistered representation comparison')
 am=ev[rr['candidate']]['composition']['macro'];cm=ev[rr['comparator']]['composition']['macro'];x=np.arange(4);axs[1].bar(x-.18,np.array(cm['class_MSE'])*1000,.36,label='Frozen standard',color='#9fbcc7');axs[1].bar(x+.18,np.array(am['class_MSE'])*1000,.36,label='Frozen representation',color='#247a87');axs[1].set_xticks(x,['No rain','Stratiform','Convective','Shallow'],rotation=20);axs[1].set(ylabel='Class MSE x 1000',title='All four classes, storm-equal');axs[1].legend(fontsize=8);axs[1].grid(axis='y',alpha=.2);fig.tight_layout();save('06b_representation_external')
 rawrr=next(r for r in secondary['contrasts'] if r['name']=='raw_motion_vs_strong_standard');aa={v['storm']:v['radial_G'] for v in ev[rawrr['candidate']]['composition']['perstorm']};cc={v['storm']:v['radial_G'] for v in ev[rawrr['comparator']]['composition']['perstorm']};ss=sorted(aa);delta=np.array([aa[t]-cc[t] for t in ss])*100;fig,axs=plt.subplots(1,2,figsize=(10,5));axs[0].barh(ss,delta,color=np.where(delta<0,'#247a87','#d38262'));axs[0].axvline(0,c='gray',lw=1);axs[0].invert_yaxis();axs[0].set(xlabel='Motion mixture minus standard G (pp)',title='Registered raw-motion combination')
 am=ev[rawrr['candidate']]['composition']['macro'];cm=ev[rawrr['comparator']]['composition']['macro'];x=np.arange(4);axs[1].bar(x-.18,np.array(cm['class_MSE'])*1000,.36,label='Frozen standard',color='#9fbcc7');axs[1].bar(x+.18,np.array(am['class_MSE'])*1000,.36,label='Motion-registered mixture',color='#247a87');axs[1].set_xticks(x,['No rain','Stratiform','Convective','Shallow'],rotation=20);axs[1].set(ylabel='Class MSE x 1000',title='All four classes, storm-equal');axs[1].legend(fontsize=8);fig.tight_layout();save('06c_raw_motion_external')
 with np.load(HERE/'fresh_confirmation_v1/PREDICTIONS_AND_REFERENCE.npz') as z:d={k:z[k].copy() for k in ['Yclasses','storm','pass_id','tie','xy']};pa=z[primary[1]].copy();pc=z[primary[0]].copy();representation_pa=z[rr['candidate']].copy();representation_pc=z[rr['comparator']].copy();raw_motion_pa=z[rawrr['candidate']].copy();raw_motion_pc=z[rawrr['comparator']].copy()
 fig,axs=plt.subplots(1,4,figsize=(11,3));class_names=['No rain','Stratiform','Convective','Shallow']
 # Equal storm/pass weight for descriptive reliability summaries.
 w=np.zeros(len(pa))
 for st in np.unique(d['storm']):
  pp=np.unique(d['pass_id'][d['storm']==st])
  for pid in pp:
   ix=d['pass_id']==pid;w[ix]=1/(len(pp)*ix.sum())
 for k,ax in enumerate(axs):
  for pred,color,name in [(pc,'#234d68','Comparator'),(pa,'#d56a32','Candidate')]:
   xx=[];yy=[]
   for i in range(10):
    take=(pred[:,k]>=i/10)&((pred[:,k]<(i+1)/10) if i<9 else pred[:,k]<=1)
    if take.sum()>=20:xx.append(np.average(pred[take,k],weights=w[take]));yy.append(np.average(d['Yclasses'][take,k],weights=w[take]))
   ax.plot(xx,yy,'o-',c=color,lw=1,ms=3,label=name)
  ax.plot([0,1],[0,1],'--',c='gray',lw=.8);ax.set(title=class_names[k],xlabel='Predicted fraction',xlim=(0,1),ylim=(0,1))
 axs[0].set_ylabel('Observed fraction');axs[-1].legend(fontsize=7);fig.tight_layout();save('07_fraction_calibration')
 fig,axs=plt.subplots(1,2,figsize=(8,3.6));rr=np.hypot(*d['xy'].T)
 for ax,k in zip(axs,[1,2]):
  for pred,color,name in [(pc,'#234d68','Comparator'),(pa,'#d56a32','Candidate')]:
   means=[];errors=[]
   for lo in range(0,500,100):
    values=[]
    for st in np.unique(d['storm']):
     passes=[]
     for pid in np.unique(d['pass_id'][d['storm']==st]):
      take=(d['pass_id']==pid)&(rr>=lo)&(rr<lo+100)
      if take.sum()>=10:passes.append(np.mean(pred[take,k]-d['Yclasses'][take,k]))
     if passes:values.append(np.mean(passes))
    means.append(np.mean(values)*100);errors.append(np.std(values,ddof=1)/np.sqrt(len(values))*1.96*100)
   ax.errorbar(np.arange(50,500,100),means,yerr=errors,c=color,fmt='o-',capsize=3,label=name)
  ax.axhline(0,c='gray',lw=.8);ax.set(title=class_names[k],xlabel='Radius (km)',ylabel='Mean signed fraction error (pp)');ax.legend(fontsize=7)
 fig.tight_layout();save('08_radial_bias')
 examples=read(HERE/'FIXED_FRESH_EXAMPLES.json')['pass_ids'];manifest=read(HERE/'expanded_v1/formal87/MEMBERSHIP.json');inputs={r['pass_id']:r['input_file'] for r in manifest['external_features_only']}
 ir_cmap=plt.cm.gray_r.copy();ir_cmap.set_bad('#d9e1e5')
 for prefix,case_pc,case_pa,case_comparator_title,case_candidate_title in [('09_examples',pc,pa,'Frozen comparator','Frozen candidate'),('10_representation_examples',representation_pc,representation_pa,'Frozen standard','Frozen aggregation'),('11_raw_motion_examples',raw_motion_pc,raw_motion_pa,'Frozen standard','Motion-registered mixture')]:
  for cls,title in [(1,'stratiform'),(2,'convective')]:
   fig,axs=plt.subplots(len(examples),4,figsize=(10,7.4));im=None
   for row,pid in enumerate(examples):
    take=d['pass_id']==pid;xy=d['xy'][take];cell=((xy[:,1]//16+32)*65+xy[:,0]//16+32).astype(int)
    with np.load(inputs[pid]) as z:ir=z['time'][8,:520,:520].astype(float)*30+235;valid=z['time'][11,:520,:520]>.5;ir[~valid]=np.nan
    ir_image=axs[row,0].imshow(ir,origin='lower',extent=(-520,520,-520,520),vmin=200,vmax=290,cmap=ir_cmap);axs[row,0].set_ylabel(pid.split('_')[2]+'\nNorth (km)')
    for col,value in enumerate([d['Yclasses'][take,cls],case_pc[take,cls],case_pa[take,cls]],1):
     arr=np.full(4225,np.nan);arr[cell]=value;im=axs[row,col].imshow(arr.reshape(65,65),origin='lower',extent=(-520,520,-520,520),vmin=0,vmax=1,cmap='viridis')
    for col in range(4):
     ax=axs[row,col];ax.set_xticks([-400,0,400]);ax.set_yticks([-400,0,400]);ax.set_aspect('equal');ax.set_xlim(-520,520);ax.set_ylim(-520,520)
     if row==0:ax.set_title(['Current IR brightness (K)','Reference on common support',case_comparator_title,case_candidate_title][col],fontsize=8)
     if row==len(examples)-1:ax.set_xlabel('East (km)',fontsize=8)
   fig.subplots_adjust(wspace=.25,hspace=.25,right=.91,bottom=.14);cax=fig.add_axes([.93,.18,.015,.60]);fig.colorbar(im,cax=cax,label=f'{title} fraction');ir_cax=fig.add_axes([.14,.035,.15,.012]);cb=fig.colorbar(ir_image,cax=ir_cax,orientation='horizontal',ticks=[200,245,290]);cb.set_label('Infrared brightness temperature (K)',fontsize=7);cb.ax.tick_params(labelsize=7);save(prefix+'_'+title)
 print(json.dumps(dict(status='COMPLETE_FIGURES',out=str(OUT),figures=len(list(OUT.glob('*.png'))))),flush=True)

if __name__=='__main__':
 if '--method-only' in sys.argv:method_figure()
 elif '--development-only' in sys.argv:development_figures()
 else:main()
