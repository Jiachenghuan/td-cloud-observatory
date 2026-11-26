"""Publication figures from immutable, already evaluated evidence. No model fitting."""
from pathlib import Path
import sys,json,hashlib,shutil
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
from evidence_paths import ROOT,resolve
import os
OLD=ROOT/'research/research_sprint_20261125_20h';OUT=Path(os.environ.get('PAPER_FIGURE_OUTPUT',str(ROOT/'figures')))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Circle,Rectangle
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
BLUE='#2463A0';TEAL='#138476';ORANGE='#C47132';INK='#203343';GRAY='#667784';PALE='#EDF3F7'
def read(p):return json.loads(resolve(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(resolve(p).read_bytes()).hexdigest()
S=read(OLD/'design/FINAL_STATISTICS.json')
F=read(ROOT/'runs/teacher_comparison/comparison.json')
D=read(ROOT/'runs/top5_detection/comparison.json')
def save(fig,name,sources):
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/f'{name}.{ext}',dpi=350,bbox_inches='tight',pad_inches=.04,facecolor='white')
    plt.close(fig)
    (OUT/f'{name}.json').write_text(json.dumps({'sources':{str(p.relative_to(ROOT)):sha(p) for p in sources},'builder_sha256':sha(Path(__file__)),'new_experiments':False},indent=2),encoding='utf8')
def detection():
    fig,axs=plt.subplots(1,2,figsize=(7.16,2.65),gridspec_kw={'width_ratios':[1.05,1]});fig.subplots_adjust(wspace=.35,bottom=.23,top=.88)
    ax=axs[0]
    for k,name,c,ls in [('yolo26n','YOLO26n',GRAY,'--'),('current_yoloe','YOLOE-26s',BLUE,'-'),('fusion_v1','DINO fusion',TEAL,'-')]:
        q=F['methods'][k]['splits']['test']['scores']['0.5'];curve=q['curve']
        ax.step([r['fpi'] for r in curve],100*np.array([r['recall'] for r in curve]),where='post',label=name,color=c,ls=ls,lw=1.5)
    ax.set(xlim=(0,4.3),ylim=(0,100),xlabel='Unmatched boxes per image',ylabel='Target recall (%)');ax.set_title('(a) Detection coverage versus cost',loc='left',weight='bold');ax.grid(alpha=.15);ax.legend(loc='lower right',frameon=False)
    ax=axs[1];names=['YOLO26n original','YOLOE26s original','Top5 fusion'];labels=['YOLO26n','YOLOE-26s','DINO fusion'];y=np.arange(3)
    for off,split,c in [(-.17,'val','#A7BED3'),(.17,'test',BLUE)]:
        vals=[next(r['metrics']['recall']*100 for r in D if r['split']==split and r['name']==n) for n in names]
        bars=ax.barh(y+off,vals,height=.29,label='2024 validation' if split=='val' else '2025 test',color=c)
        for yy,v in zip(y+off,vals):ax.text(v+1,yy,f'{v:.1f}',va='center',fontsize=7)
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set(xlim=(0,105),xlabel='Recall with at most five boxes (%)');ax.set_title('(b) Coverage does not transfer uniformly',loc='left',weight='bold',fontsize=8.5);ax.legend(loc='lower left',bbox_to_anchor=(-.12,-.38),ncol=2,frameon=False)
    save(fig,'fig02_detection_tradeoff',[ROOT/'runs/teacher_comparison/comparison.json',ROOT/'runs/top5_detection/comparison.json'])
def tradeoffs():
    fig,axs=plt.subplots(1,2,figsize=(7.16,2.5));fig.subplots_adjust(wspace=.52,bottom=.25,top=.85)
    b=S['primary_evaluations']['baseline']['macro'];e=S['primary_evaluations']['candidate']['macro'];ax=axs[0]
    keys=['radial_G','cell_MSE','soft_CE','cell_MAE','radial_amplitude_error','centered_radial_shape_error'];labels=['Radial G','Cell MSE','Soft CE','Cell MAE','Radial amplitude','Centered shape'];delta=np.array([100*(e[k]/b[k]-1) for k in keys]);ax.barh(np.arange(6),delta,color=[TEAL if d<0 else ORANGE for d in delta]);ax.set_yticks(range(6),labels);ax.invert_yaxis();ax.axvline(0,c=GRAY,lw=.7);ax.set(xlim=(-10,2.7),xlabel='Relative error change E vs. D (%)');ax.set_title('(a) Benefits and tradeoffs',loc='left',weight='bold')
    for i,d in enumerate(delta):ax.text(d-.15 if d<0 else d+.12,i,f'{d:+.2f}',ha='right' if d<0 else 'left',va='center',fontsize=7)
    ax=axs[1];delta=np.stack([100*(np.array(e[k])/b[k]-1) for k in ['class_MSE','class_MAE','radial_class_MAE']]);lim=max(abs(delta).max(),1);im=ax.imshow(delta,cmap='BrBG_r',vmin=-lim,vmax=lim,aspect='auto');ax.set_xticks(range(4),['No rain','Stratiform','Convective','Shallow'],rotation=18,ha='right');ax.set_yticks(range(3),['Cell MSE','Cell MAE','Radial MAE']);ax.set_title('(b) Class-specific change (%)',loc='left',weight='bold')
    for i in range(3):
        for j in range(4):ax.text(j,i,f'{delta[i,j]:+.1f}',ha='center',va='center',fontsize=8,color='white' if abs(delta[i,j])>lim*.65 else INK)
    save(fig,'fig05_metric_tradeoffs',[OLD/'design/FINAL_STATISTICS.json'])
def radial():
    q=read(ROOT/'output/research_sprint_20261125_20h/RADIAL_PROFILES.json')
    storms=q['storms'];chosen=[storms[0],storms[len(storms)//2],storms[-1]]
    fig,axs=plt.subplots(2,3,figsize=(7.16,3.55),sharex=True,sharey='row');fig.subplots_adjust(wspace=.12,hspace=.32,bottom=.21,top=.88)
    for j,s in enumerate(chosen):
        x=[r['center_km'] for r in s['rings']]
        for i,c in enumerate([1,2]):
            ax=axs[i,j]
            for key,label,col,mark,ls in [('reference','Radar reference',INK,'o','-'),('baseline','Overlap PMW: D',BLUE,'s','--'),('candidate','Expanded PMW: E',TEAL,'^','-')]:
                y=[r[key][c]*100 if r[key] is not None else np.nan for r in s['rings']]
                ax.plot(x,y,color=col,marker=mark,markersize=3,lw=1,label=label,ls=ls)
            if i==0:ax.set_title(s['storm'],weight='bold')
            if j==0:ax.set_ylabel(('Stratiform' if c==1 else 'Convective')+' fraction (%)')
            if i==1:ax.set_xlabel('Radius (km)')
            ax.set_xticks([50,250,450]);ax.set_xlim(0,500);ax.grid(alpha=.16)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,.015))
    save(fig,'figS03_fixed_radial',[ROOT/'output/research_sprint_20261125_20h/RADIAL_PROFILES.json'])
def cohort():
    m=read(OLD/'execution/source/FINAL_MANIFEST.json');rows=m['rows'];xy=np.array([r['metadata']['center_overpass_latlon'] for r in rows]);wind=np.array([r['metadata']['wind_kt'] for r in rows]);years=np.array([int(r['storm'][-4:]) for r in rows])
    fig,axs=plt.subplots(1,2,figsize=(7.16,2.65));fig.subplots_adjust(wspace=.35,bottom=.23,top=.85);ax=axs[0];im=ax.scatter(xy[:,1],xy[:,0],c=wind,cmap='viridis',s=24,edgecolor='white',linewidth=.5,vmin=23,vmax=45);ax.set(xlabel='Longitude (°E)',ylabel='Latitude (°N)');ax.grid(alpha=.2);ax.set_title('(a) Confirmation overpass locations',loc='left',weight='bold',fontsize=8.5);fig.colorbar(im,ax=ax,pad=.02,label='Intensity (kt)')
    ax=axs[1];ys=sorted(set(years));ax.bar(ys,[sum(years==y) for y in ys],color=BLUE);ax.set_xticks(ys,ys,rotation=30);ax.set(ylabel='Number of overpasses',xlabel='Archive year');ax.set_title('(b) Realized availability',loc='left',weight='bold');ax.yaxis.get_major_locator().set_params(integer=True)
    save(fig,'figS01_cohort',[OLD/'execution/source/FINAL_MANIFEST.json'])
