"""Evidence-led research revision; preserves the frozen v3 article and package."""
from pathlib import Path
import json,sys,shutil
import numpy as np
ROOT=Path.cwd();BASE=ROOT/'research/problem_research_20261029';HERE=Path(__file__).resolve().parent
OUT=ROOT/'output/research_positioning_v4';OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'research/auto_research'))
from persistent_coordinator_disk_guard_v1 import PersistentDiskGate
PersistentDiskGate(ROOT/'research/auto_research/PAUSED_DISK_LATCH.json').check()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
evidence=read(BASE/'literature/research_v4_literature/RELATED_WORK_EVIDENCE.json')
value=read(BASE/'design/research_v4_literature/VALUE_AUDIT.json')
unified=read(BASE/'execution/research_v4_baselines/UNIFIED_EVALUATION.json')
methods={v['model_id']:v for v in unified['methods'].values() if v['split_id']=='RETROSPECTIVE40'}
summary={k:v['macro'] for k,v in methods.items()}
names=list(methods)
print('AVAILABLE_MODELS',names)

def choose(*options):
    for k in options:
        if k in methods:return k
    raise KeyError(options)

# Explicit configuration IDs will be resolved against the completed score manifest.
def find(fragment,exclude=()):
    found=[k for k in names if fragment in k and not any(x in k for x in exclude)]
    assert len(found)==1,(fragment,found)
    return found[0]

unet_sel=read(HERE/'scene_unet_v1/SELECTION.json')['selected']
cst_sel=read(HERE/'cst_geometry_v1/SELECTION.json')['name']
entries=[
 ('冷云排序',choose('COLD','V3_COLD')),
 ('CST冷核几何适配',choose(cst_sel)),
 ('RF：三通道点特征',choose('RF500_RAW6_P20')),
 ('RF：光谱+GLCM适配',choose('RF500_GLCM57_ADAPT_P20')),
 ('RF：158项统计/上下文',choose('RF500_STATS158_P20')),
 ('RF：同366项输入',choose('RF500_ALL366_P20')),
 ('全场U-Net：OOF排序选型',choose(unet_sel['precision20'])),
 ('单HGB366',choose('SELECTED_TREE','V3_SELECTED_TREE')),
 ('原v3：HGB+三个CNN',choose('CANDIDATE','V3_CANDIDATE'))]

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(9.2,3.8),layout='constrained')
for ax,metric,label,scale in [(axs[0],'precision20','选中20%参考域内的class2支持（%）',100),(axs[1],'soft_reference_MSE','支持比例均方误差（×1000）',1000)]:
    usable=[(a,b) for a,b in entries if metric in summary[b] and summary[b][metric] is not None]
    vals=[summary[b][metric]*scale for _,b in usable]
    ax.barh([a for a,b in usable],vals,color=['#92a8b0']*(len(vals)-2)+['#2c7987','#b35d3b']);ax.invert_yaxis();ax.set_xlabel(label);ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
    for i,v in enumerate(vals):ax.text(v+.01*max(vals),i,f'{v:.2f}',va='center',fontsize=8)
    ax.set_xlim(0,max(vals)*1.18)
fig.savefig(OUT/'BASELINE_COMPARISON.png',dpi=180);plt.close(fig)

fig,ax=plt.subplots(figsize=(8.4,3.1),layout='constrained')
bb=[('随机选区',value['top20_macro_precision']['RANDOM_EXPECTATION']),('同数据v2',value['top20_macro_precision']['V2_REFIT40']),('单HGB',value['top20_macro_precision']['SELECTED_TREE']),('原v3融合',value['top20_macro_precision']['CANDIDATE']),('真值排序上界',value['top20_macro_precision']['ORACLE'])]
ax.barh([a for a,b in bb],[100*b for a,b in bb],color=['#a4b6bc','#7299a4','#2c7987','#b35d3b','#c5cdd0']);ax.invert_yaxis();ax.set_xlim(0,35)
for i,(a,b) in enumerate(bb):ax.text(100*b+.35,i,f'{100*b:.2f}%',va='center')
ax.set_xlabel('共同参考域中的top20支持；真值上界不代表IR可达性能');ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
fig.savefig(OUT/'ABSOLUTE_VALUE.png',dpi=180);plt.close(fig)

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,PageBreak
from xml.sax.saxutils import escape
from PIL import Image as PI
pdfmetrics.registerFont(TTFont('YaHei','C:/Windows/Fonts/msyh.ttc'))
styles={k:ParagraphStyle(k,fontName='YaHei',fontSize=size,leading=leading,textColor=colors.HexColor('#203749'),wordWrap='CJK',spaceAfter=7) for k,size,leading in [('title',22,31),('h',16,23),('sub',11.5,18),('p',9.6,15.2),('small',8.1,12.4)]}
story=[];plain=[]
def p(t,style='p'):
    plain.append(t);story.append(Paragraph(escape(t).replace('\n','<br/>'),styles[style]))
def page():story.append(PageBreak())
def table(rows,widths):
    tb=Table([[Paragraph(escape(str(v)),styles['small']) for v in row] for row in rows],colWidths=[w*mm for w in widths],hAlign='LEFT',repeatRows=1)
    tb.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5eef1')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,-1),.25,colors.HexColor('#cbd8dd')),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]));story.append(tb);story.append(Spacer(1,3*mm));plain.extend(' | '.join(map(str,r)) for r in rows)
def figure(name,width=174):
    with PI.open(OUT/name) as im:w,h=im.size
    story.append(Image(str(OUT/name),width=width*mm,height=width*mm*h/w));story.append(Spacer(1,3*mm))
def n(v,scale=1,digits=3):return '-' if v is None else f'{v*scale:.{digits}f}'

p('弱热带气旋红外降水结构研究\n领域定位与强基准修订','title')
p('2026-11-05 | 对v3的实质性修订；保留历史冻结结果','small')
p('结论：邻近科学问题值得研究；当前融合排序器尚不足以构成成熟的方法贡献。','sub')
p('最关键的新结果：同366项输入的普通随机森林达到15.2788% top20支持，原v3融合为15.2703%，几乎相同。现有证据不能把排序收益归为该融合架构的独特优势。')
p('原v3证明了固定评价协议下的平均排序增量，但没有建立20%选区的外部需求，也缺少直接领域方法对照。本次整理14篇原始研究，实际补跑冷核几何、光谱纹理随机森林和全场U-Net，重新评价支持比例、覆盖域统计及模型复杂度。新增实验在已经暴露的40个风暴上作回顾性基准，不升级为新独立确认。')
figure('ABSOLUTE_VALUE.png',168)
p('效应大小需要重新解释','sub')
p('原v3相对同数据v2：15.2703%对14.4475%，增加0.8228个百分点。该增量只关闭v2到真值选区上界剩余差距的5.22%。相对单HGB366，融合仅增加0.2078个百分点；本次事后配对风暴bootstrap区间为[-0.2218,+0.6574]个百分点，尚未确认复杂融合的额外收益。')
p('每100个选中格，增加的是0.823个“整格class2支持等价量”，不是0.823个额外正确分类的二元格。原20%选区以雷达共同参考域为分母：该域平均仅覆盖500 km圆域约22.42%，选区约占全圆4.47%。因此现结果不能解释为完整风暴面积上的识别收益。','small')

page();p('1  领域依据：应恢复什么，为什么','h')
p('热带气旋组织研究关心不同降水类型的覆盖、位置与演变。Tao等(2017)在所选快速增强样本中观察到内核层状覆盖扩张先于增强开始；Jiang等(2018)进一步区分浅对流、深对流和层状微波特征。Wadler等(2023)研究对流位置及其相对最大风半径和切变方向的关系。这些结果支持研究降水组成与组织，不能简化成“class2越集中越有用”。[TAO17, JIANG18, WAD23]')
p('GEO红外高频观测云顶，而雷达与微波提供不同的降水信息。用雷达监督红外反演有明确的方法前例；困难在于砧云遮蔽、时间/空间匹配、混合足迹，以及云顶与下方降水的非唯一对应。[UP21P, LAG21, RAZ26]')
table([['原始研究','与本项目的直接联系','对当前主张的约束'],['Tao 2017 / Jiang 2018','覆盖及雨型随增强阶段变化；微波能区分云顶下的降水组成。','相关性与合成时序不是因果，也不是独立未来预报。'],['Wadler 2023','降水相对中心、最大风半径及切变的空间位置有意义。','飓风样本不直接代表本项目10-45 kt弱系统。'],['McNeely 2020：ORB','直接从IR提取组织、径向与整体形态，联系快速强度变化。','若主张强度价值，必须超过直接IR组织+环境基线。'],['Razin 2026：TC微波RF','TC PRIMED五类降水识别，讨论混合足迹与比例回归。','是标签/任务近邻；微波为不同观测资源，不能混入IR-only公平排名。']],[37,70,67])
p('本次收紧的问题','sub')
p('现有可立即验证的问题是：在未参与训练的弱热带气旋上，三个AHI红外通道能否恢复DPR来源的class2支持比例，并保留共同覆盖域内的平均量与径向差异？top20保留为辅助富集指标。联合恢复层状、对流和浅雨，以及它们的演变，是下一阶段的科学方向，不能由当前仅class2、单时次实验代替。')
p('本轮文献未找到固定20%检查配额的直接需求；这不是对所有潜在用途的否定。当前不为该比例虚构人员成本或预警场景。','small')

page();p('2  直接方法前作与本文基线','h')
table([['方法链 / 原始来源','原任务与输入','本次比较身份'],['CST：Adler & Negri 1988；Negri等2002','局部IR极小值、背景偏离、云团雨区标定；含雨率和层状分支。','实际运行冷核几何启发版本；未复现原雨率、判别线和层状分支。'],['Giannakos & Feidas 2013','SEVIRI光谱/纹理，C/S分类；概率模型与MLP比较。','文献定位；未复现。光谱+纹理已是已有路线。'],['Grams等2016','云顶产品与地面雷达匹配的朴素贝叶斯雨型概率。','统计方法前例；缺原云产品，未宣称同条件复现。'],['Upadhyaya等2021两篇伴随论文','5个ABI通道、差分、GLCM及NWP；RF500；通道/纹理诊断。','实际运行3通道GLCM-RF57适配；另运行RAW6/158/366三组公平算法控制。'],['Lagerquist等2021','7个AHI通道及历史帧，雷达SL3D标签；U-Net、时间U-Net、U-Net++、FSS。','实际运行单时次3通道全场U-Net，BCE及FSS适配；非原配置复现。'],['Lee等2021','GOES时空编码器-解码器、雷达监督；含可见光。','相关现代方法；不能借其成绩代表本任务的全天IR性能。'],['Razin等2026','TC微波亮温+纹理RF，DPR五类别。','最近的TC任务近邻；未在现IR数据上冒称原模型复现。']],[44,67,63])
p('这些工作排除了“首次联合光谱与空间纹理识别对流”的创新表述。Upadhyaya两篇是伴随研究，不视为两份独立验证。本文的受控消融仍可说明指定流程中的信息贡献，但不能自动变成新的云物理发现。')
p('不把论文公开的OA、CSI、HSS、POD与本项目的软比例top20并排判胜负。它们的标签、人群、分辨率、时间提前量和评价分母不同。完整文献表记录了读取深度：AN88、GF13仅摘要/预览，其余阅读了方法或实验的选定部分。','small')
p('邻域的近期方法生态还包括SatRain基准与GPROF-IR时序降水反演。它们强化了比较时空CNN与成熟降水产品的必要性，但目标主要是降水量，不能直接作为本次class2软支持的成绩。GPROF-IR此处按2026年9月预印本版本引用。[SUP1, SUP2]','small')

page();p('3  同条件实验与复现边界','h')
p('训练/选择使用旧40风暴、74次过境、51,765格，沿用固定的5折风暴隔离划分。评价使用原v3已暴露40风暴、64次过境、43,255格。新增方法在旧40 OOF上确定配置后应用于后40；后40已被历史研究查看，本次只能作回顾性基准。')
p('目标为16 km格内共同有效查询点的class2比例。Yclasses列顺序是无雨、层状、对流、浅雨；class3 other不在当前已知类别中，浅雨class4另列。每格8×8个2 km查询至少52个有效，它们可能重复使用雷达足迹。预测输入不含雷达类别或可评价mask；未知参考只在损失和评价中排除。')
table([['已运行方法','固定实现与选型','与直接论文的区别'],['RF四组','500树，sqrt列抽样，最小叶4/16；每组5折。三通道点值、158统计、366全部特征、57光谱/GLCM。','GLCM为8×8子点、4方向、32灰度级；缺原5ABI/NWP/天顶角；软比例回归替代硬多类。'],['全场U-Net','520×520的2 km输入补到528；4级编码/解码；宽16/32；20/40/80轮；GroupNorm。','3谱变换+IR mask+xy；单时次；细网格sigmoid平均到16 km，仅在该尺度监督。'],['空间目标扩展','宽16再训练3×3粗格masked FSS+0.1 BCE；与BCE组相同5折。','48 km邻域是本任务敏感性实验，不是原论文约5 km容差的复现。'],['CST几何启发','4 km局部冷核、8邻域背景差、温差相关高斯足迹；尺度0.5/1/2；训练折Platt。','仅借用冷核与足迹思想；不是完整CST算法，不能把此成绩归给原作者。'],['历史强基准','同数据v2、单HGB366、原v3融合均保留。','既有模型分数直接评分；新评价不改变历史冻结身份。']],[30,83,61])
p('U-Net共15次交叉验证训练；其后按OOF排序和比例MSE分别选型并完整重训。网络参数约196万/785万。相同soft-BCE对照没有因验证效果弱而删除；FSS扩展在其回顾性评价前记录。所有方法先按过境再按风暴等权。')
p('校准只用旧40 OOF分数与目标拟合正斜率Platt；校准后的同一OOF误差是拟合内诊断，不能称无偏验证。排序以原分数为准，避免数值饱和或并列改变选区。新增区间为固定已拟合模型的事后风暴重抽样，未作多重比较校正。','small')

page();p('4  实际基准结果：排序与比例误差','h')
table([['方法（OOF排序选型）','top20支持↑','支持捕获率↑','比例MSE↓'],*[[label,n(summary[k]['precision20'],100,3)+'%',n(summary[k]['capture20'],100,2)+'%',n(summary[k].get('soft_reference_MSE'),1,5)] for label,k in entries]],[81,31,31,31])
figure('BASELINE_COMPARISON.png',174)
p('本表来自同一后40风暴的回顾性评分。支持捕获率为所选区域的class2支持总量占该过境全部已知class2支持的比例；它不是硬二元POD。没有class2支持的过境不定义捕获率，但仍保留在top20均值中。')
p('原v3与其单HGB必须直接比较。原v3对v2的历史正向区间保留；本次针对单HGB的探索性比较并未确认额外增益。即使v3超过新加入的某些基线，也不能用这一点替代明确的领域输出价值或证明全场U-Net普遍较差。训练规模只有40个风暴，结论限于列出的配置、数据与预算。')
p('同输入RF366为15.2788%，原v3为15.2703%；常规RF已追平排序成绩。GLCM-RF适配为14.5399%，全场U-Net为13.5772%。这一区分很重要：优于某个有限输入的文献适配版本，并不等于优于同信息的常规学习器。','small')
p('v3减RF366的top20差为-0.0085个百分点，事后95%配对区间[-0.4964,+0.4593]个百分点。比例MSE、覆盖均值MAE及径向MAE的差值区间也都跨零；本次未确认v3相对这一同输入强基线的优势。','small')

page();p('5  校准与覆盖域结构检验','h')
cal_entries=[]
for label,raw in entries:
    options=[raw+'_PLATT']
    if raw.endswith('_P20'): options.append(raw.replace('_P20','_MSE_PLATT'))
    if raw in ('COLD','V3_COLD'): options.append('COLD_T13_PLATT')
    ck=next((k for k in options if k in methods),None)
    if ck:cal_entries.append((label,ck))
if not cal_entries:
    raise RuntimeError('Need completed calibrated-method manifest before building final report')
table([['校准方法 / 使用OOF误差选型时另记','比例MSE↓','覆盖均值MAE↓','径向均值MAE↓'],*[[label,n(summary[k]['soft_reference_MSE'],1,5),n(summary[k]['mean_fraction_absolute_error'],100,3)+'pp',n(summary[k]['radial_mean_fraction_MAE'],100,3)+'pp'] for label,k in cal_entries]],[83,28,32,31])
p('表中RF若使用MSE选型，其叶节点配置可能与上一页的P20选型不同，已在模型标识中记录。Platt处理对所有可获取完整旧OOF的参照模型一致实施；它不是v3方法专属改进。原始分数、校准分数和OOF角色均在完整评分JSON中保留。')
p('三个互补问题','sub')
p('比例MSE检验各格支持比例；它省略了硬子点Brier中的格内混合常数Y(1-Y)，不能与二元文献Brier绝对值互换。覆盖均值MAE检验每次过境的平均预测支持与平均参考支持之差。径向MAE在0-100、100-200、200-300、300-400、400-500 km固定环带内计算均值差，每环至少10个可评价格，然后先环带、再过境、再风暴平均。')
p('它们全部条件于共同雷达覆盖。稀疏条带不能验证完整风暴总面积、闭合雨带、全域方位不对称或完整质心。名义支持等价量256ΣY也不等于独立雷达实际面积或降雨体积。将支持图做成全圆图像，不能补齐条带外的真值。')
p('对研究结论的影响','sub')
p('原始v3融合的比例MSE为0.021668，单HGB为0.022058，误差降低约1.77%；新增事后配对区间对差值为[-0.000726,-0.000093]，支持小幅误差改善。覆盖均值MAE差值区间仍跨零；径向MAE差值约-0.196个百分点，区间[-0.432,+0.020]个百分点也跨零。因此应保留这一真实的小幅比例误差收益，同时收紧完整结构与复杂度价值的主张。')
p('原目标允许任意严格单调变换而不改变top20，因而不能验证概率值和覆盖估计。修订后的主张必须同时面对比例与结构误差；仅在排序上略高、在支持量或结构上无优势的复杂模型，不足以支撑额外方法价值。本文保留完整表格，不按单一最好看的指标删除不利结果。')

page();p('6  保留方向，改变下一轮的研究问题','h')
p('保留：红外观测到雷达降水类别的映射、混合格软标签、风暴隔离评估和多尺度信息。撤下：以复杂树-CNN融合本身为主要创新、以固定20%作为既定业务需求、以信息消融等同物理机制贡献。')
p('建议主IDEA：面向降水组成与径向组织的时序红外反演。','sub')
p('可检验假设是：单帧冷云形态难区分活跃对流、衰减砧云及层状/浅雨；光谱随时间的变化与云团演变可提供额外辨识信息。模型联合输出无雨、层状、class2、浅雨四个归一化比例，并直接检验覆盖域内组成和径向结构。现有单时次class2实验没有验证该假设，不能把它写成已成熟的方法或已获得的显著结果。')
p('时序U-Net和雨型联合识别也有前作，不能把“加历史帧”本身作为新颖性。值得争取的贡献应是：在弱TC外推与混合支持条件下，比同信息的常规方法更可靠地恢复领域结构量；是否成立由下一项实验决定。','small')
table([['决定性实验','必须能排除的替代解释'],['同一新队列：单帧RF/单帧U-Net/时间堆叠U-Net/拟议时序模型','时间信息带来的收益，与特定新模型带来的收益分开。不以更少通道或更短历史削弱基线。'],['四类比例+覆盖/径向指标；附有雨内部C/S诊断','排除仅学到无雨/有雨分离、基率或冷云面积，就宣称理解了C/S结构。'],['时间乱序/复制单帧；保持参数和训练预算','检验收益是否来自真实演变，而非通道增多或容量增长。'],['按年/风暴独立资料确认；报告实际时效和标签误差','近同时诊断不冒充未来预报；轨道覆盖不足不冒充完整组织验证。'],['有条件的下游：未来12/24 h强度变化','至少对比当前强度+趋势、环境、直接IR/ORB，再检验反演组织的额外信息。']],[85,89])
p('领域文献支持“降水组织值得测量”这一问题，但没有替本文证明新模型必然有用。下一轮的大步改进应来自任务与信息的改变；先验证时序与多类组成，再决定是否需要更复杂模型。当前结论仍是一个明确、可复现的反演基准及局限，不是已完成的强度预报系统。')

page();p('参考文献与复现入口','h')
for i,row in enumerate(evidence['papers']):
    if i==7:page();p('参考文献（续）','h')
    p(f"[{row['id']}] {row['authors']} ({row['year']}). {row['title']}.",'small')
    url=row['primary_sources'][0]
    story.append(Paragraph(f'<link href="{escape(url)}" color="#267489">DOI: {escape(row["doi"])}</link>',styles['small']))
    plain.append(url)
p('[SUP1] SatRain (2026), Scientific Data 13,244. DOI:10.1038/s41597-026-06565-0. 官方项目：https://github.com/ipwgml/satrain','small')
p('[SUP2] Pfreundschuh等(2026). GPROF-IR. arXiv:2605.07167v2，2026-09-22预印本；https://arxiv.org/abs/2605.07167','small')
p('复现入口','sub')
p('output/research_positioning_v4 保存本报告、图表、文献证据与精简评分表。完整逐格预测、OOF选择、训练代码和参数位于 research/problem_research_20261029/execution/research_v4_baselines 与 control/research_v4_benchmarks。旧v3报告与模型包保留。','small')
p('研究状态：本次新增比较为回顾性基准；未新增独立确认队列。文献记录区分完整方法阅读、选读和摘要预览，公开代码可读不等于取得可复现权重或已核实许可。','small')

pdf=ROOT/'output/pdf/research_positioning_and_baselines_v4.pdf'
def furniture(c,d):
    c.saveState();c.setFont('YaHei',8);c.setFillColor(colors.HexColor('#53717e'));c.drawString(18*mm,286*mm,'随机信号分析项目 | 领域定位与强基准修订');c.drawString(18*mm,10*mm,'2026-11-05 | 回顾性基准');c.drawRightString(192*mm,10*mm,str(d.page));c.restoreState()
SimpleDocTemplate(str(pdf),pagesize=A4,leftMargin=18*mm,rightMargin=18*mm,topMargin=22*mm,bottomMargin=20*mm,title='弱热带气旋红外降水结构：领域定位与强基准修订',author='Research').build(story,onFirstPage=furniture,onLaterPages=furniture)
pdf.with_suffix('.txt').write_text('\n\n'.join(plain),encoding='utf8')
(OUT/'BENCHMARK_SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
for src in [BASE/'literature/research_v4_literature/RELATED_WORK_EVIDENCE.json',BASE/'literature/research_v4_literature/RELATED_WORK_AND_DOMAIN_CASE.txt',BASE/'design/research_v4_literature/BASELINE_AND_VALUE_REVIEW.txt',HERE/'COMPLEXITY_VALUE.json',HERE/'STRUCTURAL_VALUE.json',HERE/'RF_COMPARISON.json',HERE/'ROOT_ACCOUNTING.json']:
    shutil.copy2(src,OUT/src.name)
from pypdf import PdfReader
rd=PdfReader(pdf);txt='\n\f\n'.join(pg.extract_text() or '' for pg in rd.pages);assert '\ufffd' not in txt and '强基准' in txt
(OUT/'REPORT_EXTRACTED.txt').write_text(txt,encoding='utf8')
print(json.dumps(dict(pdf=str(pdf),pages=len(rd.pages)),ensure_ascii=False))
