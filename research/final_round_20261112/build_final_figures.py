"""Standalone scientific PNGs from frozen confirmation results, never hand-entered scores.

Run only after authorized confirmation analysis. Uses the existing CPU plot deps;
does not import Torch, change the training environment, or decode raw references.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EX = HERE/'execution'
OUT = ROOT/'output/final_round_20261112'
sys.path.insert(0, str(ROOT/'research/problem_research_20261029/design/research_v6_10h/catboost_deps'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def save(fig, name):
    destination = OUT/(name+'.png')
    fig.savefig(destination, dpi=175, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return {'file': str(destination), 'sha256': sha(destination)}

def differences(stats):
    r = stats['primary_comparison']; ids = r['storms']; d = np.asarray(r['storm_differences'])*100
    assert len(ids) == len(d) == stats['new_storms']
    order = np.argsort(ids); d = d[order]; ids = np.asarray(ids)[order]
    fig, ax = plt.subplots(figsize=(9.4, 8.0))
    y = np.arange(len(ids)); colors = np.where(d < 0, '#247866', '#b46a42')
    ax.hlines(y, 0, d, color=colors, linewidth=1.8, alpha=.55)
    ax.scatter(d, y, c=colors, s=37, zorder=3)
    ax.axvline(0, color='#7b8582', linestyle='--', linewidth=1)
    mean = r['mean_difference']*100; lo, hi = np.asarray(r['CI95'])*100
    ax.errorbar(mean, len(ids)+.5, xerr=[[mean-lo], [hi-mean]], fmt='D',
                color='#163f46', markersize=6, capsize=5, linewidth=2)
    ax.set_yticks([*y, len(ids)+.5], [*ids, '风暴等权平均 / 95%区间'])
    ax.invert_yaxis(); ax.set_xlabel('候选 − 强基线的径向 G 差（百分点；负值为候选更好）')
    ax.set_title(f"独立确认：{stats['primary_candidate']} 对 {stats['primary_comparator']}，全部 {len(ids)} 个风暴", loc='left', pad=15)
    ax.grid(axis='x', alpha=.2); ax.set_axisbelow(True)
    fig.text(.1, .01, '每个点来自两算法各自的三种子概率平均；区间仅对风暴配对抽样，不把格点或种子视为独立样本。', fontsize=8)
    fig.tight_layout(rect=(0,.035,1,1))
    return save(fig, 'V7_primary_storm_differences')

def calibration(stats):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.0))
    labels = {0:'无雨', 1:'层状', 2:'对流', 4:'浅雨'}
    for ax, i in zip(axes.flat, range(4)):
        ax.plot([0,1], [0,1], color='#b1b6af', linestyle='--', linewidth=1)
        texts = []
        for role, color, name in [('baseline','#247866',stats['primary_comparator']), ('candidate','#b46a42',stats['primary_candidate'])]:
            c = stats['calibration'][role]['classes'][i]; bins = c['bins']
            x = [b['predicted_mean'] for b in bins]; y = [b['observed_fraction_mean'] for b in bins]
            ax.plot(x, y, color=color, linewidth=1.5, label=name)
            ax.scatter(x, y, s=[15+110*b['weight'] for b in bins], color=color, alpha=.85)
            texts.append(f"{name} ECE={c['ECE']:.4f}")
        ax.set(xlim=(0,1), ylim=(0,1), xlabel='预测组成比例', ylabel='参考组成比例均值',
               title=f"{labels[c['class_code']]}（类别 {c['class_code']}）")
        ax.text(.03, .96, '\n'.join(texts), transform=ax.transAxes, va='top', fontsize=8)
        ax.grid(alpha=.15); ax.legend(loc='lower right', fontsize=8)
    fig.suptitle('软组成校准：固定10箱，按风暴 → 过境 → 格点嵌套等权', fontsize=12)
    fig.tight_layout(rect=(0,0,1,.96))
    return save(fig, 'V7_composition_calibration')

def scene_fields(stats, reference_path):
    selection = read(EX/'MODEL_SELECTION_LOCK.json')
    predlock_path = EX/'CONFIRMATION_PREDICTIONS_LOCK.json'
    assert sha(predlock_path) == stats['predictions_lock_sha256']
    entries = read(predlock_path)['predictions']
    manifest_path = EX/'source/FINAL_MANIFEST.json'; manifest = read(manifest_path)
    assert sha(manifest_path) == '60f8e151b84585a6263064dad252d105b64a48245a48e9c4f60ca080c9c24bf0'
    cases = []; seen = set()
    for row in manifest['rows']:
        if row['storm'] not in seen:
            seen.add(row['storm']); cases.append(row)
        if len(cases) == 2: break
    assert len(cases) == 2
    fields = {}
    for role in ['baseline','candidate']:
        p = selection[role]; arrays = []
        for seed in selection['seeds']:
            entry = next(e for e in entries if (e['config'],e['seed'],e['epoch'],e['tta']) == (p['config'],seed,p['epoch'],p['tta']))
            assert sha(entry['file']) == entry['prediction_sha256']
            with np.load(entry['file']) as z:
                ids = list(z['pass_id'].astype(str)); indices = [ids.index(r['pass_id']) for r in cases]
                q = z['fullcell_prob'][indices].astype(np.float64)
            q /= q.sum(1, keepdims=True)
            arrays.append(q)
        fields[role] = np.mean(arrays, axis=0)
    with np.load(reference_path) as z:
        ref = {k:z[k].copy() for k in ['pass_id','xy','Yclasses']}
    ir_inputs = {r['pass_id']:r for r in read(EX/'confirmation_inputs/READY.json')['records']}
    result = []
    for index, row in enumerate(cases):
        pid = row['pass_id']; take = ref['pass_id'] == pid
        cells = ((ref['xy'][take,1]//16+32)*65+ref['xy'][take,0]//16+32).astype(int)
        truth = np.full(4225, np.nan); truth[cells] = ref['Yclasses'][take,2]; truth = truth.reshape(65,65)
        ir_record = ir_inputs[pid]; assert sha(ir_record['file']) == ir_record['sha256']
        with np.load(ir_record['file']) as z: x = z['X'][:,:520,:520].astype(np.float32)
        # Verified legacy mosaic: current channel8=(B13-235)/30; masks11/17.
        bt = np.where((x[11]>.999)&(x[17]>.999), x[8]*30+235, np.nan)
        display = [bt, truth]
        for role in ['baseline','candidate']:
            image = np.full(4225, np.nan); image[cells] = fields[role][index,2].ravel()[cells]
            display.append(image.reshape(65,65))
        fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.0), sharex=True, sharey=True)
        titles = ['当前 B13 / K', '参考对流组成', f"强基线 {stats['primary_comparator']}", f"候选 {stats['primary_candidate']}"]
        for j,(ax,image,title) in enumerate(zip(axes,display,titles)):
            cmap = plt.get_cmap('gray_r' if j==0 else 'viridis').copy(); cmap.set_bad('#e3e6df')
            im = ax.imshow(image, origin='lower', extent=(-520,520,-520,520), cmap=cmap,
                           vmin=180 if j==0 else 0, vmax=310 if j==0 else 1, interpolation='nearest')
            for radius in [100,200,300,400,500]: ax.add_patch(Circle((0,0),radius,fill=False,color='#798782',linewidth=.4,alpha=.6))
            ax.set(title=title, xlabel='东西向距离 / km', xticks=[-400,0,400], yticks=[-400,0,400])
            if j==0: fig.colorbar(im, ax=ax, fraction=.045, pad=.02, label='K')
            elif j==3: fig.colorbar(im, ax=ax, fraction=.045, pad=.02, label='对流组成比例')
        axes[0].set_ylabel('南北向距离 / km')
        utc = datetime.fromtimestamp(row['overpass_epoch'],timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
        fig.suptitle(f"预先固定示例 {index+1}：{row['storm']} / {utc} / {int(take.sum())}个有效16km格", fontsize=11)
        fig.tight_layout(rect=(0,.06,1,.93))
        fig.text(.04,.025,'三个组成面板仅显示相同参考支持；灰色区域无参考真值。示例按采集顺序预定，不按模型效果挑选。',fontsize=8)
        saved = save(fig, f'V7_fixed_scene_{index+1}')
        saved.update(storm=row['storm'],pass_id=pid,selection='First pass of each of first two READY storms, preregistered FIGURE_PLAN.json')
        result.append(saved)
    return result

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--statistics', default=str(HERE/'design/FINAL_STATISTICS.json'))
    parser.add_argument('--reference', required=True); args = parser.parse_args()
    stats = read(args.statistics)
    assert stats['status'] == 'COMPLETE_FIXED_CONFIRMATION_STATISTICS'
    assert stats['post_freeze_analysis_label_access'] and not stats['model_selection_label_exposure_before_prediction_lock']
    assert sha(args.reference) == stats['reference_sha256']
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':9,'axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False})
    OUT.mkdir(exist_ok=True)
    figures = [differences(stats), calibration(stats), *scene_fields(stats, args.reference)]
    receipt = {'status':'GENERATED_FROM_COMPLETE_FROZEN_CONFIRMATION', 'figures':figures,
               'statistics_sha256':sha(args.statistics),'reference_sha256':sha(args.reference),
               'figure_plan_sha256':sha(HERE/'FIGURE_PLAN.json'),'code_sha256':sha(Path(__file__))}
    (OUT/'FIGURE_RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False))

if __name__ == '__main__': main()
