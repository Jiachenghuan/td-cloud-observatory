"""Package verified final results; keep raw data and large models in place."""
from pathlib import Path
import json, hashlib, zipfile
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/research_temporal_v5';PDF=ROOT/'output/pdf/temporal_precipitation_composition_v5.pdf'
def read(p):return json.loads(p.read_text(encoding='utf8'))
qa=read(OUT/'VISUAL_QA.json');assert qa['status']=='PASS'
models=read(OUT/'ALL_MODELS.json');pairs=read(OUT/'PAIRED_COMPARISONS.json');refs=read(OUT/'REFERENCE_SELECTION.json')
assert len(models)==83,len(models)
assert all(m['nrows']>0 for m in models.values())
text=(OUT/'REPORT.txt').read_text(encoding='utf8');assert '未执行' not in text and '仍在运行' not in text and '\ufffd' not in text
before=read(OUT/'PAIRED_BEFORE_CACHE_OPTIMIZATION.json');old={(q['candidate'],q['baseline'],q['split']):q for q in before};errors=[];checked=0
for q in pairs:
    key=(q['candidate'],q['baseline'],q['split'])
    if key not in old:continue
    checked+=1
    for metric,stat in q['statistics'].items():
        for k,value in stat.items():
            previous=old[key]['statistics'][metric][k]
            if isinstance(value,list):errors.extend(abs(a-b) for a,b in zip(value,previous))
            else:errors.append(abs(value-previous))
assert checked>=50 and max(errors)<1e-12,(checked,max(errors))
(OUT/'CACHE_REUSE_AUDIT.json').write_text(json.dumps(dict(status='PASS',unchanged_pairs_checked=checked,max_absolute_statistic_change=max(errors),optimization='Reuse existing per-storm metrics only when saved row identities are exactly identical; bootstrap unchanged'),indent=2),encoding='utf8')
primary=[q for q in pairs if 'strongest development-selected' in q['label'] and q['split']=='retro']
passing=[q for q in primary if q['passes_all']]
lines=['时序红外多类降水组成与径向组织：v5最终实验结果','全部既定单模型、固定权重融合及双树控制已完成。',f'主比较配置43个，配置/分割评估83项，配对比较{len(pairs)}项；另保留已停止扩展的开发负结果。',f'相对最强开发选定树参照，回顾性主比较通过全部内部幅度/误差/区间标准：{len(passing)}项。','', '可保留的输入收益：']
for split in ['dev','retro']:
    q=next(q for q in pairs if q['label']=='B10 added: NN time' and q['split']==split);g=q['statistics']['radial_G'];m=q['statistics']['cell_MSE']
    lines.append(f"{split}: 同时序U-Net新增B10，G {100*g['baseline']:.3f}% -> {100*g['candidate']:.3f}%，下降{100*g['relative_reduction']:.2f}%；MSE下降{100*m['relative_reduction']:.2f}%；G差95%CI [{100*g['CI95'][0]:+.3f}, {100*g['CI95'][1]:+.3f}]个百分点。")
lines += ['', '最强同输入参照与最终候选：']
for q in primary:
    g=q['statistics']['radial_G'];m=q['statistics']['cell_MSE']
    lines.append(f"{q['candidate']} vs {q['baseline']}: G={100*g['candidate']:.3f}% vs {100*g['baseline']:.3f}%；相对下降{100*g['relative_reduction']:.2f}%；95%CI [{100*g['CI95'][0]:+.3f},{100*g['CI95'][1]:+.3f}]个百分点；MSE相对下降{100*m['relative_reduction']:.2f}%；全部标准={q['passes_all']}。")
lines += ['', '科学定位：已有TC微波雨型、时序IR降水、半拉格朗日云追踪及IR垂直降水恢复工作；有限通道四类组成和支持内径向评价是本轮具体问题。已知技术、额外B10和普通凸组合不单独构成新算法。','本轮回顾样本曾被使用，不是新确认集。输出覆盖范围的评价只在共同DPR支持内；没有验证全圆或未来强度预测。','完整模型、折预测、来源和代码仍在原工作区；本压缩包是证据材料，不包含数十GB原始数据或全部训练权重。']
(OUT/'RESULT_SUMMARY.txt').write_text('\n'.join(lines),encoding='utf8')
supplements={
    'FUSION_PLAN.json':HERE/'fusion_v1/PLAN.json',
    'TREE_CONTROL_AMENDMENT.json':HERE/'fusion_v1/TREE_CONTROL_AMENDMENT.json',
    'FUSION_DEVELOPMENT_SELECTION.json':HERE/'fusion_v1/DEVELOPMENT_SELECTION.json',
    'TREE_CONTROL_SELECTION.json':HERE/'fusion_v1/TREE_CONTROL_SELECTION.json',
    'WV_MATCHED_INPUT_AUDIT.json':HERE/'WV_MATCHED_INPUT_AUDIT.json',
    'WV_NN_FOLD_BINDING_AUDIT.json':HERE/'WV_NN_FOLD_BINDING_AUDIT.json',
    'FINAL_ANALYSIS_CODE_AUDIT.json':ROOT/'research/problem_research_20261029/execution/research_v5_short_wv/FINAL_ANALYSIS_CODE_AUDIT.json',
    'FINAL_REPORT_FACTS.json':ROOT/'research/problem_research_20261029/execution/research_v5_short_wv/FINAL_REPORT_FACTS.json',
    'CLAIM_REVIEW_FINAL.json':ROOT/'research/problem_research_20261029/literature/research_v5_temporal/CLAIM_REVIEW_FINAL.json',
    '4DPRECIPNET_PRIOR_ART_ADDENDUM.json':HERE/'4DPRECIPNET_PRIOR_ART_ADDENDUM.json'}
for name,source in supplements.items():(OUT/name).write_bytes(source.read_bytes())
manifest=read(OUT/'EXPERIMENT_MANIFEST.json');manifest['visual_QA']='PASS; see VISUAL_QA.json';manifest['final_source_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')};manifest['post_independent_audit_changes']='Aggregator reuses identical-support cached metrics; adds existing compact controls to reference pool and additional paired ablations. Metric implementation and fixed fusion weights unchanged. Reference-pool strengthening is disclosed.'
(OUT/'EXPERIMENT_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
final=dict(status='COMPLETE_EXPERIMENTS_AND_VISUAL_QA',scientific_goal_achieved=False,practical_gate_achieved=bool(passing),goal_note='A mature new IDEA is not established by ordinary ensemble or input gains alone; no fresh independent confirmation. Practical-gate outcomes are reported separately.',model_configurations=len(set(m['name'] for m in models.values())),evaluations=len(models),paired_comparisons=len(pairs),primary_passes=len(passing),pdf_sha256=hashlib.sha256(PDF.read_bytes()).hexdigest())
(OUT/'FINAL_RESULT.json').write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding='utf8')
archive=ROOT/'output/temporal_precipitation_v5_evidence.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    z.write(PDF,PDF.name)
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.suffix in ['.json','.txt','.png']:z.write(p,p.name)
print(json.dumps(dict(**final,archive=str(archive),archive_bytes=archive.stat().st_size),ensure_ascii=False))
