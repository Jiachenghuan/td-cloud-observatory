"""Vector method diagram and plots from frozen evidence; no model fitting."""
from pathlib import Path
import sys,json,hashlib,os
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
P=ROOT/'output/ieee_revision_20261126_v2/latex'
if (HERE.parent/'evidence').exists(): P=HERE.parent
OUT=Path(os.environ.get('PAPER_FIGURE_OUTPUT',str(P/'figures')));OUT.mkdir(parents=True,exist_ok=True)
deps=ROOT/'research/problem_research_20261029/design/research_v6_10h/catboost_deps'
if deps.exists():sys.path.insert(0,str(deps))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch,Circle,Polygon,Arc
from matplotlib.colors import TwoSlopeNorm
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
INK='#20384A';GRAY='#6B7B87';BLUE='#356AA4';TEAL='#158779';ORANGE='#BA6C3D';PURPLE='#8576AC';PALE='#EAF1F6';MINT='#E7F2EB';LILAC='#EEEAF5';PEACH='#FCF0E4';LINE='#CFDCE3'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
S=json.loads((P/'evidence/04_FINAL_STATISTICS.json').read_text(encoding='utf8'))
with np.load(P/'evidence/CASE_ARRAYS.npz') as z:CASES={k:z[k].copy() for k in z.files}
def save(fig,name,source):
    for e in ['pdf','svg','png']:fig.savefig(OUT/f'{name}.{e}',dpi=350,bbox_inches='tight',pad_inches=.04,facecolor='white')
    plt.close(fig)
    (OUT/f'{name}.json').write_text(json.dumps({'source':source,'code_sha256':sha(Path(__file__)),'statistics_sha256':sha(P/'evidence/04_FINAL_STATISTICS.json'),'case_arrays_sha256':sha(P/'evidence/CASE_ARRAYS.npz'),'model_refitting':False},indent=2),encoding='utf8')
def text(ax,x,y,s,size=7,ha='center',color=INK,weight='normal',**kw):return ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,weight=weight,**kw)
def rect(ax,x,y,w,h,fc='white',ec=LINE,rounded=True,lw=.8):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.015,rounding_size=.10',fc=fc,ec=ec,lw=lw) if rounded else Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw)
    ax.add_patch(p);return p
def arrow(ax,pts,color=GRAY,lw=1,ls='-',scale=7):
    if len(pts)>2:ax.plot([p[0] for p in pts[:-1]],[p[1] for p in pts[:-1]],c=color,lw=lw,ls=ls,zorder=2)
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=scale,color=color,lw=lw,linestyle=ls,zorder=3))
def stack(ax,x,y,w,h,colors,image=None):
    for j,c in reversed(list(enumerate(colors))):
        xx=x+j*.11;yy=y+j*.10;rect(ax,xx,yy,w,h,fc=c,ec=GRAY,rounded=False,lw=.6)
    if image is not None:ax.imshow(image,extent=(x,x+w,y,y+h),origin='lower',cmap='gray_r',vmin=190,vmax=300,zorder=4,interpolation='nearest',aspect='auto')
def maps(ax,x,y,w=.8,h=.9):
    cols=['#DAE6EF','#B5D6C0','#ECD8C4','#D8CBE8'];stack(ax,x,y,w,h,cols)
    for i in range(5):
        for j in range(5):rect(ax,x+.06+i*w/5,y+.06+j*h/5,w/6.3,h/6.3,fc=['#D6E7E9','#83BBB5','#397F7F'][(i+2*j)%3],ec='none',rounded=False)
def feature(ax,x,y,w,h,c):
    ax.add_patch(Polygon([(x,y),(x+w,y+.13),(x+w,y+h+.13),(x,y+h)],fc=c,ec=GRAY,lw=.6))
    ax.add_patch(Polygon([(x+w,y+.13),(x+w+.12,y+.24),(x+w+.12,y+h+.24),(x+w,y+h+.13)],fc='#D1DDE2',ec=GRAY,lw=.5))
def network(ax,x,y,scale=1):
    for j,h in enumerate([1.3,1.,.65,1.,1.3]):feature(ax,x+j*.48*scale,y+(1.3-h)*.5*scale,.23*scale,h*scale,[BLUE,'#7C9FC0',PURPLE,'#7BB6AB',TEAL][j])
    for j in range(4):arrow(ax,[(x+j*.48*scale+.36*scale,y+.65*scale),(x+(j+1)*.48*scale,y+.65*scale)],lw=.7,scale=4)
    arrow(ax,[(x+.15*scale,y+1.5*scale),(x+.15*scale,y+1.75*scale),(x+2.07*scale,y+1.75*scale),(x+2.07*scale,y+1.52*scale)],color='#A1B5C3',lw=.7,scale=4)
def lock(ax,x,y):
    ax.add_patch(Arc((x+.12,y+.19),.20,.25,theta1=0,theta2=180,ec=PURPLE,lw=1))
    rect(ax,x,y,.24,.2,fc=LILAC,ec=PURPLE,rounded=False,lw=.7)
    ax.plot(x+.12,y+.10,'o',ms=1.2,c=PURPLE)
def overview():
    fig=plt.figure(figsize=(7.16,5.35));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,14),ylim=(0,10));ax.axis('off')
    rect(ax,.10,6.65,13.8,3.25,fc=LILAC);text(ax,.35,9.58,'a  PMW teacher and supervision support',size=9,ha='left',weight='bold')
    stack(ax,.55,7.50,1.05,1.0,['#F7DBAE','#E7B984','#CFA3CD','#B7CADB'])
    text(ax,1.2,7.12,'13 GMI channels',size=6.8)
    arrow(ax,[(2,8.05),(2.7,8.05)])
    for j in range(8):rect(ax,2.88+j*.12,7.55,.09,.35+(j%4)*.19,fc=[BLUE,TEAL,PURPLE][j%3],ec='none',rounded=False)
    text(ax,3.4,8.83,'Cell statistics',size=7.1,weight='bold');text(ax,3.4,7.13,'13 means + 13 std\n+ coordinates',size=6.0)
    arrow(ax,[(4.0,8.05),(4.55,8.05)])
    xs=[4.88,5.52,6.16]
    for xx,nn in zip(xs,[3,4,3]):
        yy=np.linspace(7.53,8.52,nn)
        if xx!=xs[-1]:
            n2=4 if xx==xs[0] else 3
            for v in yy:
                for w in np.linspace(7.53,8.52,n2):ax.plot([xx,xx+.64],[v,w],lw=.3,c='#B4ADC7',zorder=1)
        for v in yy:ax.add_patch(Circle((xx,v),.085,fc='white',ec=PURPLE,lw=.8,zorder=4))
    text(ax,5.52,8.98,'PMW teacher',size=7.2,weight='bold');lock(ax,6.35,8.78)
    text(ax,5.5,7.13,'Fit + temperature calibration',size=6.2)
    arrow(ax,[(6.48,8.05),(7.18,8.05)]);maps(ax,7.4,7.48,.8,.9);text(ax,7.95,8.98,'Soft targets q',size=7.2,weight='bold')
    for j in range(5):rect(ax,4.35+j*.25,6.82,.18,.13,fc=PURPLE if j==0 else '#CFC7DE',ec='none',rounded=False)
    text(ax,7.30,6.89,'5 folds; target storm held out',size=5.8)
    ax.plot([9.35,9.35],[6.88,9.28],color='#D0C9DC',lw=.8)
    text(ax,11.65,9.28,'Supervision geometry',size=7.2,weight='bold')
    n=13;cx,cy=11.6,8.1;step=.135
    for i in range(-6,7):
        for j in range(-6,7):
            if i*i+j*j<=39:
                inpmw=abs(i-.33*j)<5.5;d=abs(i-.33*j)<1.6
                c=BLUE if d else '#88BFAF' if inpmw else '#E2E6EA'
                rect(ax,cx+i*step,cy+j*step,step*.92,step*.92,fc=c,ec='none',rounded=False)
    ax.add_patch(Circle((cx+.06,cy+.06),.94,fill=False,ec=GRAY,lw=.6))
    rect(ax,10.13,6.99,.15,.15,fc=BLUE,ec='none',rounded=False);text(ax,10.34,7.06,'D: overlap',size=6.2,ha='left')
    rect(ax,11.88,6.99,.15,.15,fc='#88BFAF',ec='none',rounded=False);text(ax,12.10,7.06,'U: extension',size=6.2,ha='left')
    rect(ax,.10,2.40,13.8,4.10,fc='#F5F8FA');text(ax,.35,6.17,'b  Proposed student training',size=9,ha='left',weight='bold')
    stack(ax,.48,4.05,1.20,1.15,['#D7E2E8','#D7E2E8','#D7E2E8'],CASES['ir'][0]);text(ax,1.22,5.67,'IR + geometry',size=7.2,weight='bold');text(ax,1.20,3.76,'22 input channels',size=6.5)
    arrow(ax,[(2.03,4.7),(2.65,4.7)])
    network(ax,2.8,4.03);text(ax,3.95,5.97,'Encoder–decoder',size=7.1,weight='bold');text(ax,3.93,3.76,'Trainable student θ',size=6.5,color=BLUE)
    arrow(ax,[(5.2,4.7),(5.85,4.7)]);maps(ax,6.05,4.15,.8,.9);text(ax,6.63,5.67,'Composition p',size=7.2,weight='bold');text(ax,6.63,3.76,'4 classes · 16 km',size=6.5)
    arrow(ax,[(7.28,4.65),(8.58,4.65)],color=BLUE)
    rect(ax,8.65,3.15,4.8,2.55,fc=PEACH,ec='#DEC9AE')
    text(ax,10.62,5.35,'Radar-reference CE(y, p)',size=7.1)
    for yy,label,c in [(4.62,'0.25 KD on overlap D',BLUE),(3.87,'0.25 KD on extension U',TEAL)]:
        rect(ax,9.08,yy-.23,3.1,.45,fc='white',ec=c);text(ax,10.63,yy,label,size=6.8,color=c)
    ax.add_patch(Circle((12.79,4.63),.23,fc='white',ec=ORANGE,lw=.9));text(ax,12.79,4.63,'+',size=12,color=ORANGE)
    text(ax,12.78,4.06,'Total\nloss',size=6.5)
    arrow(ax,[(8.04,7.43),(8.04,6.73),(10.55,6.73),(10.55,5.73)],color=PURPLE,ls='--',lw=.9)
    text(ax,10.47,6.31,'Fixed q',size=6.3,ha='right',color=PURPLE)
    arrow(ax,[(13.15,7.14),(13.15,5.73)],color=TEAL,lw=.9,ls='--');text(ax,13.02,6.27,'D/U',size=6.3,ha='right',color=TEAL)
    text(ax,11.89,6.17,'Radar y',size=6.3,color=ORANGE);arrow(ax,[(11.89,5.98),(11.89,5.73)],color=ORANGE,lw=.9)
    arrow(ax,[(11.3,3.12),(11.3,2.78),(2.63,2.78),(2.63,3.95)],color=BLUE,lw=1,ls='--')
    text(ax,7.45,2.79,'Update student θ',size=6.5,color=BLUE,bbox=dict(facecolor='#F5F8FA',edgecolor='none',pad=1.5))
    rect(ax,.10,.10,13.8,2.10,fc=MINT);text(ax,.35,1.92,'c  IR-only deployment',size=9,ha='left',weight='bold')
    stack(ax,1.12,.54,.72,.70,['#D7E2E8','#D7E2E8'],CASES['ir'][0]);text(ax,1.55,.30,'IR + geometry',size=6.4)
    arrow(ax,[(2.15,.98),(3.15,.98)],color=TEAL)
    network(ax,3.35,.55,.55);text(ax,4.0,.30,'Trained student',size=6.4)
    arrow(ax,[(4.84,.98),(6.13,.98)],color=TEAL);maps(ax,6.35,.52,.62,.65);text(ax,6.84,.30,'Type composition',size=6.4)
    arrow(ax,[(7.42,.98),(8.65,.98)],color=TEAL)
    ax.plot([9.0,9.0,11.72],[1.48,.52,.52],c=GRAY,lw=.7)
    for offset,c in [(0,TEAL),(.15,BLUE)]:
        xx=np.array([9.15,9.65,10.15,10.65,11.15,11.60]);yy=np.array([1.28,1.35,.93,.8,.72,.63])+offset
        ax.plot(xx,yy,c=c,lw=1.1)
    text(ax,10.4,.30,'Radial organization',size=6.4);text(ax,12.73,1.1,'Known\nstorm\ncenter',size=6.5,color=GRAY)
    save(fig,'fig01_method_overview','Method equations and implementation; schematic swath/tensor glyphs; fixed-case IR thumbnail.')
def confirmation():
    fig=plt.figure(figsize=(7.16,3.8));gs=fig.add_gridspec(2,2,left=.19,right=.98,bottom=.13,top=.91,wspace=.58,hspace=.69,width_ratios=[1.1,1])
    ax=fig.add_subplot(gs[0,0]);rows=S['policy_table'];names={'B0':'Original IR (B0)','C':'CE continuation (C)','D':'Overlap PMW (D)','E':'Expanded PMW (E)','I':'IR self-teacher (I)'}
    vals=np.array([r['G'] for r in rows])*100;yy=np.arange(5)
    ax.barh(yy,vals,color=[TEAL if r['config']=='E' else BLUE if r['config']=='D' else '#BBCBD5' for r in rows],height=.72)
    ax.set_yticks(yy,[names[r['config']] for r in rows],fontsize=6.7);ax.invert_yaxis();ax.set_xlim(0,4.25);ax.set_xlabel('Radial G (pp)');ax.set_title('(a) All retrieval methods',loc='left',weight='bold',fontsize=8.2)
    for i,v in enumerate(vals):ax.text(v+.06,i,f'{v:.3f}',va='center',fontsize=6)
    ax=fig.add_subplot(gs[:,1]);b={r['storm']:r['radial_G'] for r in S['primary_evaluations']['baseline']['perstorm']};e={r['storm']:r['radial_G'] for r in S['primary_evaluations']['candidate']['perstorm']};x=np.array([b[k]*100 for k in sorted(b)]);y=np.array([e[k]*100 for k in sorted(b)]);lim=max(x.max(),y.max())*1.08
    ax.plot([0,lim],[0,lim],c=GRAY,ls='--',lw=.8);ax.scatter(x,y,c=np.where(y<x,TEAL,ORANGE),s=18,ec='white',lw=.4);ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Overlap PMW G (pp)',ylabel='Expanded PMW G (pp)');ax.set_aspect('equal');ax.set_title('(b) Paired storms',loc='left',weight='bold',fontsize=8.2);ax.text(.04,.94,'28 / 38 improved',transform=ax.transAxes,color=TEAL,va='top',fontsize=7)
    ax=fig.add_subplot(gs[1,0]);rows=S['mechanism_family']['results'];labels=['PMW overlap: D − C','Allocation: E − D','Full method: E − C','IR soft targets: I − C','Teachers: E − I']
    for i,r in enumerate(rows):
        v=r['mean_difference']*100;lo,hi=np.array(r['CI95'])*100;ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',ms=3.5,color=TEAL,lw=1.1,capsize=2)
    ax.set_yticks(range(5),labels,fontsize=6.3);ax.set_ylim(4.6,-.6);ax.axvline(0,color=GRAY,lw=.7);ax.set_xlabel('Paired ΔG (pp)');ax.set_title('(c) Controlled contrasts',loc='left',weight='bold',fontsize=8.2);ax.grid(axis='x',alpha=.15)
    save(fig,'fig04_confirmation_named','Frozen confirmation statistics; original identifiers plus readable method names.')
def spatial_errors():
    fig,axes=plt.subplots(3,4,figsize=(7.16,5.5));fig.subplots_adjust(left=.085,right=.985,bottom=.14,top=.93,wspace=.12,hspace=.25)
    cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#E9EDF0');diffc=plt.get_cmap('RdBu_r').copy();diffc.set_bad('#E9EDF0')
    diffs=[]
    for r in range(3):
        y=CASES['reference'][r];b=CASES['baseline'][r];e=CASES['candidate'][r];mask=np.isfinite(y[0]);delta=np.mean((e-y)**2-(b-y)**2,axis=0);diffs.append(delta)
    limit=float(np.nanmax(np.abs(np.stack(diffs))));limit=np.ceil(limit/.01)*.01
    for r in range(3):
        ref=CASES['reference'][r];mask=np.isfinite(ref[0]);b=CASES['baseline'][r];e=CASES['candidate'][r]
        for j,a in enumerate([ref[2],np.where(mask,b[2],np.nan),np.where(mask,e[2],np.nan),diffs[r]]):
            ax=axes[r,j];im=ax.imshow(a,origin='lower',extent=(-520,520,-520,520),cmap=diffc if j==3 else cmap,vmin=-limit if j==3 else 0,vmax=limit if j==3 else 1,interpolation='nearest')
            if j==3:di=im
            else:co=im
            ax.add_patch(Circle((0,0),500,fill=False,ec=GRAY,lw=.5));ax.plot(0,0,'+',c=ORANGE,ms=3,lw=.5);ax.set_xticks([-500,0,500]);ax.set_yticks([-500,0,500]);ax.tick_params(labelsize=5.7,length=2)
            if j==0:ax.set_ylabel(str(CASES['storm'][r])+'\nNorthward (km)',fontsize=6.6)
            else:ax.set_yticklabels([])
            if r==2:ax.set_xlabel('Eastward (km)',fontsize=6.4)
            if r==0:ax.set_title(['Radar reference','Overlap PMW (D)','Expanded PMW (E)','Δ cell MSE: E − D'][j],fontsize=7.1,weight='bold')
    c1=fig.add_axes([.13,.061,.48,.014]);fig.colorbar(co,cax=c1,orientation='horizontal',label='Convective composition');c1.tick_params(labelsize=6)
    c2=fig.add_axes([.75,.061,.20,.014]);fig.colorbar(di,cax=c2,orientation='horizontal',label='Four-class MSE change');c2.tick_params(labelsize=6)
    save(fig,'fig06_spatial_errors',{'case_rule':'Same preselected first/middle/last storms and earliest passes','error':'mean four-class squared error E minus D per cell','symmetric_color_limit':limit,'clipped_values':0,'support':'all reference eligible cells','formal_endpoint_recomputed':False})
if __name__=='__main__':overview();confirmation();spatial_errors();print('REVISED_VISUALS_COMPLETE')
