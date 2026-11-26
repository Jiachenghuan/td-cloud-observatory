"""Render the completed fixed experiment into the final report chapter."""
import base64
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'output/final_round_20261112'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def number(x, digits=6):
    return '—' if x is None else f'{x:.{digits}f}'


def table(headers, rows):
    cells = lambda tag, row: ''.join(f'<{tag}>{html.escape(str(v))}</{tag}>' for v in row)
    return '<div class="table-wrap"><table><thead><tr>'+cells('th',headers)+'</tr></thead><tbody>'+''.join('<tr>'+cells('td',r)+'</tr>' for r in rows)+'</tbody></table></div>'


def figure(name, caption):
    raw = base64.b64encode((OUT/name).read_bytes()).decode('ascii')
    return f'<figure><img src="data:image/png;base64,{raw}" alt="{html.escape(caption)}" style="width:100%;height:auto"><figcaption>{html.escape(caption)}</figcaption></figure>'


def main():
    stats = read(HERE/'design/FINAL_STATISTICS.json')
    strata = read(HERE/'design/STRATIFIED_DIAGNOSTICS.json')
    dev = read(HERE/'design/INITIAL30_SELECTION_AUDIT_SUMMARY.json')
    cost = read(HERE/'execution/COMPUTE_FINAL_ACCOUNTING.json')
    clean = read(HERE/'SPACE_CLEANUP_FINAL.json')
    primary = stats['primary_comparison']
    assert stats['status'] == 'COMPLETE_FIXED_CONFIRMATION_STATISTICS'
    assert stats['final_model_choice']['config']=='B0' and not primary['practical_gate']['all']
    conclusion = '最后一轮已完成。候选O在20个新风暴上未达到预设采用门槛，最终保留B0的三种子概率平均模型。'
    part = ['<section class="chapter" id="conclusion"><div class="section-no">10 / 最后一轮裁决 · 2026年11月20日</div>',
            '<h2>最终保留 B0，新增目标的可靠收益尚未确立</h2>',
            '<p class="section-intro">六种配置、50次交叉验证训练、10次全量训练与20个新风暴的一次独立确认均已完成。候选O的平均改善很小，置信区间包含零；最终采用方案为B0、160个epoch、八种旋转翻转平均，再对三个训练种子的概率等权平均。</p>',
            '<div class="callout warm" data-qa="primary-result"><h3>独立确认的主结果</h3>',
            table(['指标（越低越好）','基线 B0','候选 O'],[
                ['径向组织 G',number(primary['baseline_G']),number(primary['candidate_G'])],
                ['四类组成 MSE',number(primary['baseline_MSE']),number(primary['candidate_MSE'])]]),
            f'<p>O−B0 的 G 差为 <strong>{number(primary["mean_difference"],8)}</strong>，相对降低 {primary["relative_G_reduction"]*100:.3f}%。95% 配对风暴 bootstrap 区间为 [{number(primary["CI95"][0],6)}, {number(primary["CI95"][1],6)}]，单侧精确符号翻转检验 p={primary["signflip"]["p_value"]:.4f}。20个风暴中11个的G改善，9个变差。</p></div>',
            '<h3>预先固定的四项采用条件</h3>',
            table(['条件','实际结果','裁定'],[
                ['G 相对降低至少10%',f'{100*primary["relative_G_reduction"]:.3f}%','未通过'],
                ['G 绝对降低至少0.005',number(-primary['mean_difference'],8),'未通过'],
                ['G 差的95%区间上界低于0',number(primary['CI95'][1]),'未通过'],
                ['候选平均MSE / 基线平均MSE ≤ 1.02',number(primary['MSE_ratio']),'通过']]),
            '<p>四项条件须同时成立。本轮支持保留B0这一采用决策。现有样本同时允许小幅收益或损失，结论的范围限定在本数据、训练方案与验证设计内。MSE比值是平均性能守则，正式非劣效结论还需要独立的推断设计。</p>',
            figure('V7_primary_storm_differences.png','全部20个新风暴的G差。只有最后一行带均值的95%配对区间，单个风暴以点估计呈现。'),
            '<h3>本轮实际检验了什么</h3>',
            '<p>共同主干为约1010万参数的GPROF-IR四类组成适配，22通道包含四波段、三个时刻的派生输入与两项几何信息。训练使用固定五折、每次160个epoch和批量2。开发选择同时考察40/80/160个epoch与原方向/八变换预测，所有模型可用策略相同。</p>',
            table(['配置','训练目标'],[
                ['B0','完整16 km格的四类组成交叉熵'],['S','共同有效query支持上的组成交叉熵'],
                ['P','S + 等权原生足迹内的逐query类别NLL'],['F','S + 原生足迹内目标类别概率平均后的NLL'],
                ['O','F + 有观测支持格的五个100 km环带径向L1'],['L','B0 + 与O相同的径向L1']]),
            '<p>三种子分别为2026111201、2026111211、2026111221。前30折覆盖六配置；据此冻结B0和O，各补两种子五折，共50折。之后六配置首种子与B0/O的额外种子进行十次全量训练。所有确认预测在参考解封前完成并绑定文件散列。</p>',
            '<h3>数据独立性与统计单位</h3>',
            '<p>开发集含107个已暴露风暴、177次过境、124105个有效格。新确认队列按预先固定顺序排除155个历史触及风暴后获得20个风暴、35次过境、24334个有效格。新旧风暴、GPM轨道及HSD对象的交集均经核对。确认风暴来自2016—2022年，开发年份为2016—2023年，证据适用于已见年份范围内的未见风暴。</p>',
            '<p>评估先按过境在风暴内平均，再对风暴等权平均。主比较采用两侧各三个种子的概率平均，以20个风暴作为配对单位；bootstrap抽样100000次，符号翻转穷举2²⁰种情况。采集质量检查处理过原始类别以生成封存参考，训练、选型和预测阶段的流程均经审计。</p>',
            '<h3>开发选择与种子稳定性</h3>',
            table(['配置','开发G（共同首种子/160/八变换）','开发MSE'],[[k,number(v['radial_G']),number(v['cell_MSE'])] for k,v in dev['common160tta'].items()]),
            '<p>基线池为B0/S/P/L，候选池为F/O。基线池扩充在任何非B0预测产生之前记录为盲态补充合同。完整36策略的独立重算复现B0/O的选择，数值舍入未改变提名。开发集三种子概率平均时，O的G相对降低2.167%；各风暴的方向仍存在种子间变化。</p>',
            table(['确认种子','B0 G','O G','O−B0 G','差的95%区间'],[[r['training_seed'],number(r['baseline_G']),number(r['candidate_G']),number(r['mean_difference']),f'[{number(r["CI95"][0])}, {number(r["CI95"][1])}]'] for r in stats['seed_robustness']]),
            '<p>三个确认种子的G差呈两负一正，其区间均跨零。种子结果用于描述稳健性；正式主判定始终依据预先指定的概率均值模型。</p>',
            '<h3>五项机制对照</h3>',
            table(['固定对照','G差（前者−后者）','双侧p','Holm校正p'],[[r['candidate']+' − '+r['comparator'],number(r['mean_difference']),number(r['p_value'],4),number(r['p_Holm'],4)] for r in stats['mechanism_family']['results']]),
            '<p>五项对照使用共同首种子、160个epoch及八变换预测，Holm校正后均未达到0.05。F−P的G点估计为正，因此本轮没有建立“先平均概率再评分”的可靠性能优势。O−F与O−L同样缺少机制增益的统计支持。S−B0虽有未校正的改善，其Holm校正p约0.088，仍按完整五检验家族解释。</p>',
            '<h3>支持、校准与质量分层</h3>',
            table(['诊断量','B0','O'],[
                ['共同query支持G',number(stats['observed_support_diagnostic']['baseline']['macro']['radial_G']),number(stats['observed_support_diagnostic']['candidate']['macro']['radial_G'])],
                ['中心化径向形状误差',number(stats['primary_evaluations']['baseline']['macro']['centered_radial_shape_error']),number(stats['primary_evaluations']['candidate']['macro']['centered_radial_shape_error'])],
                ['径向幅度误差',number(stats['primary_evaluations']['baseline']['macro']['radial_amplitude_error']),number(stats['primary_evaluations']['candidate']['macro']['radial_amplitude_error'])],
                ['四类平均组成校准误差 ECE',number(stats['calibration']['baseline']['macro_ECE']),number(stats['calibration']['candidate']['macro_ECE'])]]),
            '<p>共同支持G差的区间同样跨零。O在形状误差和组成校准上点估计较好，幅度误差较高；这些诊断保留各自含义。足迹NLL与Jensen差采用固定计算定义，目标类别概率低于10⁻⁷的比例为零；数学聚合关系本身无法替代任务表现的验证。</p>',
            figure('V7_composition_calibration.png','四类软组成比例的固定10箱校准，按风暴、过境、格点嵌套等权。圆点大小反映该箱的权重。')]
    labels = {'fraction_ge_0p9':'完整64-query格占比≥0.9','fraction_lt_0p9':'完整64-query格占比<0.9',
              'coverage_ge_0p2':'有效格覆盖≥0.2','coverage_lt_0p2':'有效格覆盖<0.2',
              'abs_dt_le_300s':'名义时间差≤300秒','abs_dt_gt_300_le_900s':'名义时间差>300且≤900秒',
              'abs_dt_gt_900s':'名义时间差>900秒','unavailable':'名义时间缺失'}
    part.append(table(['固定分层','过境数','风暴数','O−B0 G','O−B0 MSE'],[[labels.get(r['group'],r['group']),len(r['pass_ids']),r['primary_descriptive_difference']['full']['radial_G']['n_storms'],number(r['primary_descriptive_difference']['full']['radial_G']['mean_difference']),number(r['primary_descriptive_difference']['full']['cell_MSE']['mean_difference'])] for r in strata['layers']]))
    part += ['<p>分层仅作描述，同一风暴可以跨层出现，空层按零样本列出。名义时间差由最近600秒帧构造，全部≤300秒；实际像元与卫星足迹扫描时差仍属于本数据的测量限制。</p>',
             '<h3>预先固定的两个空间示例</h3>',
             figure('V7_fixed_scene_1.png','WP182022的首个可用过境，按采集顺序预先确定。'),
             figure('V7_fixed_scene_2.png','WP272016的首个可用过境，按采集顺序预先确定。'),
             '<p>网络细输出为4 km，重复映射到2 km查询点后汇总为16 km组成。图中三个组成面板只显示共同有效参考格，灰区缺少参考。类别字段表示足迹主导降水类型，近邻查询归属由处理规则给定。当前证据的分辨率与观测范围据此限定。</p>',
             '<h3>完整执行与空间清理</h3>',
             f'<p>计费计算合计 <strong>{cost["total_charged_hours"]:.3f} GPU小时</strong>，包含50次交叉验证、10次全量训练、10次确认预测、两次中断尝试及120秒保守预留。S首折曾被磁盘保护暂停，L最后一折曾因显存不足中断；均在归档后按原种子完整重跑。原种子重跑的第40轮数值存在差异，代码未启用逐位确定性保证，恢复记录如实保留。</p>',
             f'<p>项目实际节省 <strong>{clean["project_GiB_reclaimed"]:.2f} GiB</strong>。历史库与影像采用Windows无损压缩并逐文件核对SHA，另清理195个可重建字节码缓存。原始数据、模型、预测和失败记录均有保留。所有训练及确认预测在40 GPU小时预算内完成。</p>',
             '<h3>最终科学结论与采用模型</h3>',
             '<p>本轮完成了支持明确的监督聚合与径向目标在同输入强主干上的检验。独立确认未建立候选O相对B0的可靠、实用增益，也未建立聚合顺序或径向组合的机制优势。最终保留B0三种子概率均值。现有证据支持这项限定范围内的负结果及可复核实验，方法创新或高水平发表的强主张仍缺少支持。本轮到此结项。</p>',
             '<p>GPROF-IR提供主干先例，标签比例学习提供聚合监督的既有背景，TC PRIMED提供类别语义依据。具体版本、许可与方法边界可见随包文献卡和源代码回执。<a href="../../research/final_round_20261112/literature/A_IMPLEMENTATION_AND_BOUNDARY.txt">文献与实现边界</a></p>',
             '<div class="callout"><strong>完整证据</strong><p><a href="../../research/final_round_20261112/design/FINAL_STATISTICS.json">最终统计与逐风暴结果</a> · <a href="../../research/final_round_20261112/design/STRATIFIED_DIAGNOSTICS.json">固定质量分层</a> · <a href="../../research/final_round_20261112/SPACE_CLEANUP_FINAL.json">空间清理记录</a> · <a href="../../research/final_round_20261112/replay_published_primary.py">主比较复算入口</a></p><p>压缩包《最后一轮研究证据.zip》包含模型、全部确认预测、参考、统计、代码、运行及恢复记录；MEMBERS.json逐项列出SHA。保留项目目录结构解压后，使用Python 3.12与NumPy运行主比较复算入口即可校验正式主结果。</p></div></section>']
    (HERE/'FINAL_CHAPTER.html').write_text('\n'.join(part),encoding='utf-8')
    result = dict(experiment_analysis_complete=True,confirmation_evaluated_once=True,final_model_choice=stats['final_model_choice'],
                  conclusion=conclusion,primary_comparison=primary,completed_cv_fits=50,completed_full_fits=10,new_storms=20,
                  new_passes=35,new_cells=24334,compute_charged_GPU_hours=cost['total_charged_hours'],reclaimed_GiB=clean['project_GiB_reclaimed'],
                  statistics_sha256=read(OUT/'FIGURE_RECEIPT.json')['statistics_sha256'],
                  limitations=['20 independent storms within years overlapping development','Two historical interrupted fits were rerun with their original seeds','GPU training was not bitwise deterministic','Mechanism inference uses a single matched seed and Holm correction'],
                  scientific_conclusion='No established practical advantage of O over B0; retain B0. Fixed round complete.')
    (HERE/'FINAL_ADJUDICATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
