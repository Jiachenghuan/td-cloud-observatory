"""Result-bound text for the separate spatial teacher/J exploration."""
from pathlib import Path
import hashlib,html,json
HERE=Path(__file__).resolve().parent;EX=HERE/'execution';DES=HERE/'design'
VERSIONS=['PMW_raw','PMW_originalT','joint_raw','joint_originalT','joint_newT']
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def support_mean(rows,support,key):
    by_storm={}
    for row in rows:
        if row['support']==support:by_storm.setdefault(row['storm'],[]).append(row[key])
    return sum(sum(v)/len(v) for v in by_storm.values())/len(by_storm)
def content():
    decision=read(DES/'SPATIAL_EXPLORATION_DECISION.json');stats=read(DES/'SPATIAL_EXPLORATION_STATISTICS.json');selection=read(DES/'DEVELOPMENT_SELECTION.json')
    assert decision['selection_sha256']==sha(DES/'DEVELOPMENT_SELECTION.json')
    assert stats['decision_sha256']==sha(DES/'SPATIAL_EXPLORATION_DECISION.json')
    assert stats['companion_lock_sha256']==sha(DES/'SPATIAL_EXPLORATION_PREDICTIONS_LOCK.json')
    en=[];zh=[];rows=[];comparisons=[]
    if decision['scientific_trigger_evaluated']:
        assert decision['status']=='COMPLETE_SPATIAL_TRIGGER_EVALUATION'
        for name in VERSIONS:
            m=decision['probability_versions'][name]['metrics']['macro']
            rows.append([name,f'{m["radial_G"]:.6f}',f'{m["cell_MSE"]:.6f}',f'{m["soft_CE"]:.6f}'])
        d=decision['values'];g=decision['gates'];support=decision['residual_change_perpass']
        changes={s:support_mean(support,s,'newT_probability_mean_abs_change') for s in ['D','extension']}
        allocation=read(EX/'SPATIAL_TEACHER_ALLOCATION.json')
        en.append(f'The five fixed spatial residual teachers completed their 50-epoch fits in {allocation["allocated_wall_seconds"]:.1f} s of allocated wall time, including their inference and calibration work. Joint-new-temperature G is {d["joint_newT_G"]:.6f} versus {d["PMW_calibrated_G"]:.6f} for the exact original PMW comparator; MSE is {d["joint_newT_MSE"]:.6f} versus {d["PMW_calibrated_MSE"]:.6f}. The teacher non-worsening trigger was {"met" if g["teacher_gate"] else "not met"}; this numerical trigger is not a statistical equivalence or superiority test.')
        en.append('All five probability versions are retained: '+ '; '.join(f'{r[0]}: G {r[1]}, MSE {r[2]}, CE {r[3]}' for r in rows)+'.')
        en.append(f'The equal-storm/pass mean absolute class-probability change from the original calibrated teacher is {changes["D"]:.6f} on overlap and {changes["extension"]:.6f} on extension. This reports the implemented perturbation without equating a small or large perturbation with useful information. The development trigger was {"met" if g["development_gate"] else "not met"}: frozen core E G was {d["core_E_G"]:.6f}, compared with {d["Bstar_G"]:.6f} for B*, and the E development MSE guard {"passed" if selection["development_guard_passed"] else "failed"}. The development condition is an OR: E G no lower than B*, or failure of the MSE guard; E can therefore trigger this condition despite a lower G.')
        zh.append(f'五折空间残差教师均完成固定 50 epochs，含推理和校准的分配用时为 {allocation["allocated_wall_seconds"]:.1f} 秒。联合教师的新温度版本 G={d["joint_newT_G"]:.6f}，原微波教师 G={d["PMW_calibrated_G"]:.6f}；对应 MSE 为 {d["joint_newT_MSE"]:.6f} 和 {d["PMW_calibrated_MSE"]:.6f}。教师数值触发门槛'+('通过' if g['teacher_gate'] else '未通过')+'，它不是统计等价或优越性结论。')
        zh.append(f'相对原校准教师，按风暴/过境等权的平均类别概率绝对变化为：重叠区 {changes["D"]:.6f}，扩展区 {changes["extension"]:.6f}。旧开发集的核心 E G={d["core_E_G"]:.6f}，强参照 G={d["Bstar_G"]:.6f}；E 的开发 MSE 守则'+('通过' if selection['development_guard_passed'] else '未通过')+'。开发触发条件是“E 的 G 不更低，或 MSE 守则失败”，本次'+('满足' if g['development_gate'] else '不满足')+'；因此 E 即使 G 更低，也可能因 MSE 触发。五个概率版本全部列出，不从中另挑最有利版本。')
    else:
        assert decision['status']=='SPATIAL_TEACHER_INCOMPLETE_NO_J'
        failure=decision['operational_failure']
        en.append('The bounded spatial-teacher run did not complete: '+failure['status']+'. The retained operational reason is '+failure.get('error','unspecified')+'. No partial-epoch result is substituted and the scientific J trigger was not evaluated.')
        zh.append('空间教师未完成，保留状态为 '+failure['status']+'；原因：'+failure.get('error','未记录')+'。未把缩短训练或部分折结果冒充完整探针，科学触发门槛没有被评价。')
    if decision['trigger_J']:
        assert stats['status']=='COMPLETE_EXPLORATORY_J40_STATISTICS'
        en.append('Both frozen trigger conditions were met, so all three J students completed the matched 40-epoch continuation and required blind predictions. J remains a separately reported exploratory fixed-checkpoint policy outside the primary comparator pool and adoption rule. It uses the same fresh confirmation storms, not an additional independent confirmation cohort.')
        zh.append('两个事前触发条件同时满足，因此完成了三个种子的 J40 学生和盲预测。J 是单独报告的次级探索，不加入强参照池，不替换固定主候选 E；它使用同一批新确认风暴，不是额外的独立确认队列。')
        for name in ['E40','Bstar']:
            r=stats['comparisons'][name];g=r['G_difference'];lo,hi=g['CI95']
            en.append(f'J40−{name}: mean G difference {g["mean_difference"]:+.6f}, descriptive 95% paired-storm interval [{lo:+.6f}, {hi:+.6f}], and MSE ratio {r["MSE_ratio"]:.5f}. No p value or adoption decision is attached to this secondary comparison.')
            comparisons.append(['J40 − '+name,f'{g["mean_difference"]:+.6f}',f'[{lo:+.6f}, {hi:+.6f}]',f'{r["MSE_ratio"]:.5f}'])
    else:
        assert stats['status']=='NO_J_ANALYSIS_NOT_TRIGGERED'
        if decision['scientific_trigger_evaluated']:
            en.append('The evaluated prespecified conditions did not trigger J. No J student was trained and no hypothetical confirmation score is imputed.')
            zh.append('已评价的事前条件没有触发 J；没有训练 J 学生，也没有填入任何假想的新确认分数。')
        else:
            en.append('The operationally incomplete teacher prevented scientific trigger evaluation. J was not run; this does not establish that its scientific conditions would have failed, and no confirmation score is imputed.')
            zh.append('教师因运行问题未完成，无法评价科学触发门槛，因此没有运行 J；这不代表科学条件已经被证明不满足，也不填入假想分数。')
    en.append('These teacher architecture diagnostics reuse the original 107-storm exploration cohort. Target-storm exclusion from fitting and calibration remains strict, but reused out-of-fold scores are not a new independent architecture test. Spatial IR input and calibrated joint probabilities do not by themselves establish a correct conditional posterior or eliminate overlap-to-extension shift. The core E/B* result and five-contrast testing family remain unchanged.')
    zh.append('空间结构探索重复使用原 107 风暴的外折证据；目标风暴仍不参与对应教师拟合或校准，但这些分数不能称作新的独立架构验证。空间 IR 和温度校准不保证条件后验正确，也不消除扩展区分布偏移。主 E/Bstar 结论和原五项检验保持不变。')
    return dict(english=en,chinese=zh,teacher_rows=rows,comparison_rows=comparisons,trigger_J=decision['trigger_J'],decision_sha256=sha(DES/'SPATIAL_EXPLORATION_DECISION.json'),statistics_sha256=sha(DES/'SPATIAL_EXPLORATION_STATISTICS.json'))
def markup(data,table):
    text='<section id="spatial"><h2>空间联合教师：单独保留的探索</h2>'
    text+=''.join('<p>'+html.escape(p)+'</p>' for p in data['chinese'])
    if data['teacher_rows']:text+=table(['教师概率版本','G','MSE','软交叉熵'],data['teacher_rows'])
    if data['comparison_rows']:
        text+=table(['固定次级比较','ΔG','95% 描述区间','MSE 比值'],data['comparison_rows'])
        text+='<p class="muted">次级区间不作多重比较或选择校正；没有新增 p 值、优越性判定或默认模型采用规则。</p>'
    return text+'</section>'
