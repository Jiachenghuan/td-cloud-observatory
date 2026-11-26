"""One deterministic retrospective example, selected without error ranking."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path.cwd();BASE=ROOT/'research/problem_research_20261029';HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/research_temporal_v5'
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc');plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':8})
with np.load(HERE/'compact_short_rf_v1/motion/RETRO_PREDICTIONS.npz') as z:p=z['pred'].copy();d={k:z[k].copy() for k in ['tie','storm','pass_id','xy']}
with np.load(BASE/'design/research_v5_temporal/short_current_v1/FEATURE_ONLY_RETROSPECTIVE_PREDICTIONS.npz') as z:
    np.testing.assert_array_equal(z['tie'],d['tie']);baseline=z['RF500_leaf16'].copy()
with np.load(BASE/'execution/research_v3/independent_source_cohort_v1/sealed_reference/confirmation_bank_v1.npz') as z:
    ix=np.flatnonzero(np.isin(z['tie'],d['tie']));np.testing.assert_array_equal(z['tie'][ix],d['tie']);truth=z['Yclasses'][ix]
ids=np.unique(d['pass_id']);pid=ids[len(ids)//2];take=d['pass_id']==pid;xy=d['xy'][take];cols=['无雨','层状雨','对流雨','浅雨'];rows=['DPR观测支持内参考','三带当前 RF366','三带短窗运动 RF446']
fig,axes=plt.subplots(3,4,figsize=(7.0,5.8),layout='constrained')
cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#f3f5f5')
for i,values in enumerate([truth,baseline,p]):
    for j in range(4):
        ax=axes[i,j];field=np.full((65,65),np.nan);cell=xy//16+32;field[cell[:,1],cell[:,0]]=values[take,j]
        im=ax.imshow(field,origin='lower',extent=[-520,520,-520,520],vmin=0,vmax=1,cmap=cmap,interpolation='nearest')
        for radius in [100,300,500]:ax.add_patch(plt.Circle((0,0),radius,fill=False,color='#929ea4',lw=.55,ls='--'))
        ax.set_xticks([-500,0,500]);ax.set_yticks([-500,0,500]);ax.set_xlim(-520,520);ax.set_ylim(-520,520)
        if i==0:ax.set_title(cols[j],fontsize=10)
        if j==0:ax.set_ylabel(rows[i]+'\n南北距离（km）')
        if i==2:ax.set_xlabel('东西距离（km）')
fig.colorbar(im,ax=axes,location='right',shrink=.75,label='保留类别中的面积支持比例')
fig.suptitle(str(pid).replace('TCPRIMED_v01r01-final_',''),fontsize=10)
fig.savefig(OUT/'FIXED_EXAMPLE.png',dpi=200);plt.close(fig)
(OUT/'FIXED_EXAMPLE.json').write_text(json.dumps(dict(pass_id=str(pid),selection='Middle of lexicographically sorted55common retrospective pass IDs; no ranking by errors or gains',storm=str(d['storm'][take][0]),cells=int(take.sum()),coverage_fraction_grid=float(take.sum()/3069),blank='Unobserved reference support; not assumed no rain',prediction_models=rows[1:]),ensure_ascii=False,indent=2),encoding='utf8')
print(pid,int(take.sum()))
