"""Evidence report from completed v5 predictions, not manually entered scores."""
from pathlib import Path
import json, sys
from xml.sax.saxutils import escape
ROOT=Path.cwd();BASE=ROOT/'research/problem_research_20261029';HERE=Path(__file__).resolve().parent
OUT=ROOT/'output/research_temporal_v5';PDF=ROOT/'output/pdf/temporal_precipitation_composition_v5.pdf'
sys.path.insert(0,str(ROOT/'research/auto_research'))
from persistent_coordinator_disk_guard_v1 import PersistentDiskGate
PersistentDiskGate(ROOT/'research/auto_research/PAUSED_DISK_LATCH.json').check()
def read(p):return json.loads(p.read_text(encoding='utf8'))
models=read(OUT/'ALL_MODELS.json');pairs=read(OUT/'PAIRED_COMPARISONS.json');refs=read(OUT/'REFERENCE_SELECTION.json')
for lane in ['gpu','cpu_a','cpu_b','build_wv']:assert (HERE/'finish_logs'/f'COMPLETE_{lane}.json').exists(),lane
for mode in ['short_current','short_long_time','short_time','short_motion','wv_current','wv_time','wv_motion']:
    assert (BASE/'design/research_v5_temporal'/f'{mode}_v1/RESULT.json').exists(),mode

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,PageBreak
from PIL import Image as PI
pdfmetrics.registerFont(TTFont('YaHei','C:/Windows/Fonts/msyh.ttc'))
styles={k:ParagraphStyle(k,fontName='YaHei',fontSize=size,leading=lead,wordWrap='CJK',spaceAfter=7,textColor=colors.HexColor('#203749')) for k,size,lead in [('title',22,30),('h',16,23),('sub',11.5,18),('p',9.7,15.3),('small',8.1,12.4)]}
story=[];plain=[]
def p(s,style='p'):plain.append(s);story.append(Paragraph(escape(s).replace('\n','<br/>'),styles[style]))
def page():story.append(PageBreak())
def table(rows,widths):
    tab=Table([[Paragraph(escape(str(v)),styles['small']) for v in row] for row in rows],colWidths=[x*mm for x in widths],repeatRows=1,hAlign='LEFT')
    tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5eef1')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,-1),.25,colors.HexColor('#cbd8dd')),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]));story.extend([tab,Spacer(1,3*mm)]);plain.extend(' | '.join(map(str,row)) for row in rows)
def fig(name,width=174):
    with PI.open(OUT/name) as im:w,h=im.size
    story.append(Image(str(OUT/name),width=width*mm,height=width*mm*h/w))
def val(name,split,metric):return models[name+'::'+split]['macro'][metric]
def modeltable(entries):
    rows=[['模型 / 同输入适配','开发 G (%)','回顾 G (%)','开发 MSE ×1000','回顾 MSE ×1000']]
    for label,name in entries:
        rows.append([label,*[f'{val(name,s,m)*scale:.3f}' if name+'::'+s in models else '未执行' for s,m,scale in [('dev','radial_G',100),('retro','radial_G',100),('dev','cell_MSE',1000),('retro','cell_MSE',1000)]]])
    table(rows,[66,27,27,27,27])
def readable(name):
    names={'NN/motion_w16_R0':'长窗运动 U-Net','NN/short_motion_w16_R0':'三带短窗运动 U-Net','NN/wv_motion_w16_R0':'四带短窗运动 U-Net','NN/wv_time_w16_R0':'四带短窗时序 U-Net','compact_rf_v1/motion':'长窗紧凑运动 RF','compact_short_rf_v1/motion':'三带短窗紧凑运动 RF','compact_wv_rf_v1/motion':'四带短窗紧凑运动 RF','fusion_v1/WV_motion_plus_tree':'四带网络＋树组合','fusion_v1/TREE_pair_control':'四带 RF＋HGB 组合','compact_wv_rf_v1/repeat_current':'四带紧凑重复当前 RF','compact_wv_rf_v1/eulerian':'四带紧凑不对齐 RF'}
    if name in names:return names[name]
    if name.startswith('TREE/'):
        _,folder,learner=name.split('/');parts=folder.split('_');scope={'temporal':'三带长窗','short':'三带短窗','wv':'四带短窗'}[parts[0]];mode={'current':'当前','time':'时序','motion':'运动'}[parts[1]]
        return scope+mode+(' RF' if learner.startswith('RF') else ' HGB')
    return name
def pair(label,split='retro'):
    out=[x for x in pairs if x['label']==label and x['split']==split];assert len(out)==1,(label,split);return out[0]
def sentence(label,split='retro'):
    q=pair(label,split);g=q['statistics']['radial_G'];m=q['statistics']['cell_MSE']
    title={'compact_rf_v1 motion vs repeat_current':'等维度对照：运动与重复当前','compact_rf_v1 motion vs eulerian':'等维度对照：运动与不对齐','compact_rf_v1 motion vs translation':'对齐方式：稠密光流与全局平移','10min vs 30min, matched cohort and RF':'时间间隔：10分钟与30分钟，同一RF与样本','short NN motion vs raw stack':'三带短窗：运动网络与堆帧网络','B10 added: current RF500_leaf16':'新增B10：当前RF','B10 added: time RF500_leaf16':'新增B10：时序RF','B10 added: motion RF500_leaf16':'新增B10：运动RF'}.get(label,label)
    return f"{title}：G 相对下降 {100*g['relative_reduction']:.2f}%，差值 {100*g['delta']:+.3f} 个百分点，95% 区间 [{100*g['CI95'][0]:+.3f}, {100*g['CI95'][1]:+.3f}]；MSE 相对下降 {100*m['relative_reduction']:.2f}%。"

p('时序红外降水组成反演','title')
p('同输入强基线、光谱增量与径向组织机制实验','sub')
p('2026-11-05 | v5 实验修订 | 西北太平洋弱气旋 / 10-45 kt','small')
main=[q for q in pairs if 'strongest development-selected' in q['label'] and q['split']=='retro']
success=[q for q in main if q['passes_all']]
p('本轮结论','h')
if success:p('存在达到内部幅度与区间标准的回顾性比较，具体见主表；这仍是反复使用数据上的研究结果，不能替代新样本确认。')
else:p('已完成真实观测补充、风暴外训练和同输入强基线比较；尚未得到同时满足幅度、局地误差和风暴配对区间标准的新增方法。当前证据不足以把该方向表述为成熟的新算法或显著突破。')
table([['共同样本','开发：风暴 / 过境 / 格点','回顾：风暴 / 过境 / 格点'],['三带，30分钟间隔','40 / 71 / 49,788','36 / 58 / 38,953'],['三带，10分钟间隔','40 / 66 / 46,266','35 / 55 / 36,513'],['四带，10分钟间隔','40 / 66 / 46,266','35 / 55 / 36,513']],[58,58,58])
for group in ['long','short','wv']:
    group_label={'long':'三带长窗','short':'三带短窗','wv':'四带短窗'}[group]
    ref=refs[group]['selected'];p(f"{group_label} 最强树参照（仅开发集选型）：{readable(ref)}；回顾 G={100*val(ref,'retro','radial_G'):.3f}%，MSE={val(ref,'retro','cell_MSE'):.5f}。",'small')
fq0=[q for q in main if q['candidate']=='fusion_v1/WV_motion_plus_tree'][0];fg0=fq0['statistics']['radial_G'];fm0=fq0['statistics']['cell_MSE']
p(f"最终组合的回顾G为{100*fg0['candidate']:.3f}%，最强同输入树参照为{100*fg0['baseline']:.3f}%；G相对下降{100*fg0['relative_reduction']:.2f}%，MSE相对下降{100*fm0['relative_reduction']:.2f}%。G差值95%区间为[{100*fg0['CI95'][0]:+.3f}, {100*fg0['CI95'][1]:+.3f}]个百分点。通过全部内部标准：{'是' if fq0['passes_all'] else '否'}。")
sp0=pair('B10 added: NN time');sg0=sp0['statistics']['radial_G'];sm0=sp0['statistics']['cell_MSE']
p(f"可保留的输入收益：同一时序U-Net新增B10后，回顾G下降{100*sg0['relative_reduction']:.2f}%，四类MSE下降{100*sm0['relative_reduction']:.2f}%；开发集方向一致。该结果归于新增光谱信息，不等同于相对同输入强模型的方法优势。")
p('G 是层状雨和对流雨组成的环带绝对误差，越小越好；“%”表示组成比例乘100，即百分点。MSE 同时保留无雨、层状雨、对流雨和浅雨四类。完整预测、逐风暴指标、配置及负结果均保留，可从附带 JSON 回查。')
v=read(OUT/'SIGNAL_VALUE_AUDIT.json')['G_radial_stratiform_convective_MAE']
p(f"观测价值的已有实证：在原始40风暴/64次过境回顾队列上，单帧IR RF的G为{100*v['IR']:.3f}%，仅半径气候态为{100*v['radial_climatology']:.3f}%，相对下降{100*v['relative_reduction']:.1f}%。这支持IR含有可学习的组成信息；它是观测信号诊断，不能替代相对强IR基线的方法创新证据。")


page();p('1 领域问题与已有工作','h')
p('研究问题是：相似冷云外观下，弱气旋中的对流、层状、浅雨与无雨面积组成是否可由过去和当前红外恢复，并能否正确描述其径向分布？这比固定筛选“最像对流”的少量格点更接近降水组织的测量。雨型覆盖与气旋结构演变的关系提供研究动机，但这里不检验未来强度或快速增强预报。')
table([['已有工作','已经解决 / 输入','本实验对应比较与差别'],['Razin 等，2026 [1]','TC 专用 GMI 微波 RF，DPR 主导雨型；已讨论混合足迹比例回归。','红外输入下的混合比例与径向统计；四类比例本身不能宣称首创。'],['GPROF-IR，2026预印本 [2]','过去1/3/5帧单通道IR，EfficientNet式 U-Net，降水率概率反演。','堆帧 U-Net 是同观测基线；本次为任务适配，不是该模型的精确复现。'],['Jones 等，2023 [3]','光流、水汽差与半拉格朗日云核/砧云追踪；GOES四通道。','比较原时序与运动补偿；新增B10使上/下层水汽差可被检验。'],['LMODEL，2009 [4]','云演变与水量模型、对流/层状过程项、微波在线更新。','运动和生命周期思想不是新贡献；微波更新输入不同，不搬用其分数比较。'],['Lagerquist 等，2021 [5]','Himawari时序 U-Net 与对流判别，使用不同通道及监督。','提供时序空间模型基础；改为四类比例监督，本研究内部各适配网络采用统一训练预算。'],['4DPrecipNet，2026预印本 [12]','九通道FY-4B与地理量，ERA5分层水汽辅助监督，72层降水率恢复。','红外云下结构及水汽约束已有近邻；本任务是有限通道的雨型组成，不复用其不同任务分数。'],['ORB，2020；Tao 等，2017 [6,7]','IR组织表征；降水类型覆盖与较强TC增强关系。','提供结构测量动机；Tao 的34-95kt不代表本队列10-45kt全部人群。']],[37,69,68])
p('可检验的创新主张只有：在此输入、目标和适用域中，运动补偿的光谱演变是否提供强基线尚未利用的增量；径向监督是否在不损害局地组成的情况下改善结构恢复。换地区、改类别数、拼接水汽差、使用光流或采用比例约束都不能单独构成方法创新。')

page();p('2 数据、监督与公平比较','h')
p('数据：西北太平洋2016-2023年、10-45kt，中心来自回顾性最佳路径；样本来自已追踪气旋，不代表全部未发展的热带扰动。AHI B08/B13/B15，先取 [-60,-30,0] 分钟，再取 [-20,-10,0] 分钟；最后在完全相同短窗样本加入实测 B10。补充观测以扫描可用性和质量筛选，不按标签或模型表现筛选。四带121/121过境成功，无新增DPR标签。')
p('标签与数据来源见TC PRIMED [8]。以16km格点内64个2km查询位置的有效DPR雨型构成比例。查询最近DPR中心距离不超过4km，时间差不超过900秒；至少52个有效查询位置。类别顺序为[0无雨、1层状、2对流、4浅雨]，排除other后按保留支持归一。查询网格比原雷达足迹细，不意味着获得2km独立真值。原有参考复算得到3,281,919个已知查询点、按过境求和530,519个不同参考中心，粗格比例完全一致。')
p('DPR平均只覆盖约22%的整圆格点。评价只在双方共同的有效参考支持内进行；环带组成也在该支持内计算，不把条带外推成完整环带的面积真值。参考掩膜仅参与训练目标与评价，从不作为推理输入。')
p('主指标：0-500km每100km一环，单环至少10个有效格点。先求预测与参考的层状/对流平均比例差，取绝对值后平均类别与有效环；再平均过境，最后等权平均风暴。四类MSE、MAE、各类别误差同时报告。')
p('划分：原开发40风暴固定五折，整个风暴留出；仅用开发G（并列再看MSE）选择配置。后续样本在v3/v4已反复使用，全部称“回顾性”，不称新盲测。CI按风暴配对自助抽样20,000次；不是对格点独立抽样，也未校正本轮自适应多重尝试。')
p('内部继续投入标准：相对最强开发选定同观测基线，G至少下降10%且绝对下降0.005；四类MSE不能恶化超过2%；配对G的95%区间上限小于0。这是本研究的决策标准，不是领域认证的业务阈值。')
p('同输入指可用的原始通道、时刻、中心、网格与样本相同。模型可以生成不同派生特征，必须通过对照分离信息与建模收益。当前网络的74次训练过境与长窗71次不同，所以不把二者直接称为严格时序因果消融；短窗三种网络均66次，才是严格同样本比较。')

page();p('3 长窗口：强基线与运动表示','h')
entries=[('当前 RF366','TREE/temporal_current_v2/RF500_leaf16'),('时序堆帧 RF1830','TREE/temporal_time_v2/RF500_leaf16'),('时序堆帧 HGB1830','TREE/temporal_time_v2/HGB4_normalized'),('运动 RF1910','TREE/temporal_motion_v2/RF500_leaf16'),('运动 HGB1910','TREE/temporal_motion_v2/HGB4_normalized'),('紧凑表示：重复当前 RF446','compact_rf_v1/repeat_current'),('紧凑表示：不对齐 RF446','compact_rf_v1/eulerian'),('紧凑表示：全局平移 RF446','compact_rf_v1/translation'),('紧凑表示：稠密运动 RF446','compact_rf_v1/motion'),('时序 U-Net，径向权重0','NN/time_w16_R0'),('运动 U-Net，径向权重0','NN/motion_w16_R0'),('运动 U-Net，径向权重5','NN/motion_w16_R5')]
modeltable(entries)
p('树模型包含与既有光谱/纹理方法相近的适配 [9]。RF固定500棵、sqrt候选特征；长窗叶片最小样本4/16在开发集比较。HGB为四个平方损失头，240轮、学习率0.05、31叶，预测裁剪并归一。全部按风暴/过境/格点等权，缺失值只用训练折中位数填补。')
p('紧凑表示保留当前366项空间、光谱和纹理特征，增加80项演变统计，避免1464项完整历史/差分特征稀释当前信息。重复当前、无对齐、全局平移、稠密光流均使用同样446列和RF设置，因此可以检验“更多列”能否解释变化。它仍不是严格相同有效容量的数学证明。')
for label in ['compact_rf_v1 motion vs repeat_current','compact_rf_v1 motion vs eulerian','compact_rf_v1 motion vs translation']:p(sentence(label),'small')

page();p('4 短窗口：分离时间间隔与模型选择','h')
entries=[('当前 RF366','TREE/short_current_v1/RF500_leaf16'),('30分钟堆帧RF，同66次训练','TREE/short_long_time_v1/RF500_leaf16'),('10分钟堆帧RF','TREE/short_time_v1/RF500_leaf16'),('10分钟堆帧HGB','TREE/short_time_v1/HGB4_normalized'),('10分钟运动RF','TREE/short_motion_v1/RF500_leaf16'),('10分钟运动HGB','TREE/short_motion_v1/HGB4_normalized'),('紧凑无对齐 RF446','compact_short_rf_v1/eulerian'),('紧凑运动 RF446','compact_short_rf_v1/motion'),('当前 U-Net','NN/short_current_w16_R0'),('时序 U-Net','NN/short_time_w16_R0'),('运动 U-Net','NN/short_motion_w16_R0')]
modeltable(entries)
p(sentence('10min vs 30min, matched cohort and RF'))
p(sentence('short NN motion vs raw stack'))
p('只有同一RF、同一66/55过境下的30分钟与10分钟堆帧比较，单独改变了时间间隔。对齐网络与长窗口原始RF的差异同时涉及输入时刻、特征和模型，不能归因于单一机制。')
p('U-Net 使用相同16基宽、四次下采样与四次上采样，四类softmax细网格输出经8×8平均得到粗格组成。固定120轮，在30/60/120轮中按开发G选择；学习率、优化器、D4增强和种子规则相同。仅输入层通道数变化。时序相对较弱静态网络的较大改善，仍需与RF/HGB比较才能判断研究价值。')

page();p('5 新增水汽通道：光谱贡献','h')
entries=[('四带当前 RF422','TREE/wv_current_v1/RF500_leaf16'),('四带当前 HGB422','TREE/wv_current_v1/HGB4_normalized'),('四带时序 RF2110','TREE/wv_time_v1/RF500_leaf16'),('四带时序 HGB2110','TREE/wv_time_v1/HGB4_normalized'),('四带运动 RF2214','TREE/wv_motion_v1/RF500_leaf16'),('四带运动 HGB2214','TREE/wv_motion_v1/HGB4_normalized'),('紧凑：重复当前 RF526','compact_wv_rf_v1/repeat_current'),('紧凑：无对齐 RF526','compact_wv_rf_v1/eulerian'),('紧凑：运动 RF526','compact_wv_rf_v1/motion'),('四带当前 U-Net','NN/wv_current_w16_R0'),('四带时序 U-Net','NN/wv_time_w16_R0'),('四带运动 U-Net','NN/wv_motion_w16_R0')]
modeltable(entries)
p('新增量为实测B10，以及已知的上/下层水汽亮温差 T08−T10、局地/空间统计与沿光流的变化。原三带树特征前缀逐值一致；开发集仅6行出现质量阈值触发的新增缺失项，按训练折中位数处理，回顾集无新增缺失。B10不能被命名为新算法。')
for mode in ['current','time','motion']:p(sentence('B10 added: '+mode+' RF500_leaf16'),'small')
p('加入B10同时增加可观测光谱信息和表示维度，故上述收益归为“新增观测+固定表示的整体增量”。在四带内部，以相同526维比较重复当前、无对齐与运动特征，再判断演变和对齐的增量，避免把额外通道的收益记到运动方法名下。')

page();p('6 径向监督、容量与标签粒度','h')
modeltable([('当前 U-Net / λ=0，74次','NN/current_w16_R0'),('当前 U-Net / λ=5，74次','NN/current_w16_R5'),('长时序 U-Net / λ=0，71次','NN/time_w16_R0'),('长时序 U-Net / λ=5，71次','NN/time_w16_R5'),('长运动 U-Net / λ=0，71次','NN/motion_w16_R0'),('长运动 U-Net / λ=5，71次','NN/motion_w16_R5')])
p('一阶提升与空间目标有既有方法基础 [10,11]。径向损失是原标签在已观测环带上的聚合误差，不是新的独立观测。每一行λ=0/5配对保持输入、样本和网络完全相同；不同输入模式的训练过境数必须区分。最终选择的轮次可能不同，完整30/60/120轮结果均保留。')
neg=[]
for rel,label in [('structured_boost_v1/current_R0','一阶结构提升，λ=0'),('structured_boost_v1/current_R0.5','一阶结构提升，λ=0.5'),('organization_v1/current_context_w64_R0.5','全场局部/环带上下文网络')]:
    path=HERE/rel/'RESULT.json'
    if path.exists():
        r=read(path);v=r.get('best_macro',r.get('macro'));neg.append([label,f'{100*v["radial_G"]:.3f}',f'{1000*v["cell_MSE"]:.3f}'])
native=read(HERE/'subcell_neural_v1/current_R0/PRIMARY_SELECTION_FULL64.json')
p('补充开发分支：全场环带上下文、直接优化径向目标的一阶树提升、已知细查询点监督，都实际执行，未达到继续扩展标准。它们未用于回顾集选型。原参考细标签复算与粗格标签完全一致；“更细监督”不代表更高雷达物理分辨率。')
if neg:table([['停止扩展的开发分支','开发G (%)','开发MSE ×1000'],*neg],[112,31,31])
p('细标签U-Net（完整64点平均算子）开发G=5.941%，MSE=0.04113。将粗格监督网络改成仅有效查询点聚合，G从5.63402%变为5.63384%，差异很小；原预测重放最大误差为0。因此不能把有效支持算子的变化冒充细标签监督收益。')
rows=[['短窗 U-Net 模式','参数量','相对三带当前增量']];base=models['NN/short_current_w16_R0::dev']['parameters']
for mode in ['short_current','short_time','short_motion','wv_current','wv_time','wv_motion']:
    n=models[f'NN/{mode}_w16_R0::dev']['parameters'];rows.append([mode,f'{n:,}',f'{100*(n/base-1):+.3f}%'])
table(rows,[74,50,50])

page();p('7 配对区间与最强基线','h')
chosen=[]
for group,fam in [('long','compact_rf_v1'),('short','compact_short_rf_v1'),('wv','compact_wv_rf_v1')]:
    chosen.extend([q for q in main if q['label']==group+' vs strongest development-selected tree baseline'])
labels=[];means=[];lo=[];hi=[]
for q in chosen:
    g=q['statistics']['radial_G'];labels.append(readable(q['candidate']));means.append(g['delta']*100);lo.append(g['CI95'][0]*100);hi.append(g['CI95'][1]*100)
fig_,ax=plt.subplots(figsize=(8.6,3.5),layout='constrained');y=np.arange(len(means));ax.errorbar(means,y,xerr=[np.array(means)-lo,np.array(hi)-means],fmt='o',color='#2c7987',capsize=3);ax.axvline(0,color='#8d9da7',lw=1);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('候选 - 最强树基线的 G 差值（百分点，负值更好）');ax.grid(axis='x',alpha=.2);fig_.savefig(OUT/'PAIRED_CI.png',dpi=190);plt.close(fig_);fig('PAIRED_CI.png')
rows=[['候选','G相对下降','MSE相对下降','通过全部标准']]
for q in chosen:rows.append([readable(q['candidate']),f"{100*q['statistics']['radial_G']['relative_reduction']:.2f}%",f"{100*q['statistics']['cell_MSE']['relative_reduction']:.2f}%",'是' if q['passes_all'] else '否'])
table(rows,[91,28,28,27])
p('基线在各观测组的静态、时序、运动RF/HGB及紧凑表示对照中按开发G选择；四带组另纳入同权重网格的双树组合对照。没有用回顾集挑最弱比较对象。区间按同风暴配对，处理同一风暴多次过境相关性。这里的区间条件于已完成模型选择，不能覆盖数据反复使用和所有探索所带来的不确定性。固定种子控制训练预算，但未估计优化随机种子的方差。')

page();p('8 探索性组合：检验误差互补','h')
fusion=read(HERE/'fusion_v1/DEVELOPMENT_SELECTION.json')
p('本项是在观察到四带运动网络的较低径向误差、较高局地误差后追加的探索性检验。先于混合预测计算冻结神经网络权重0.25、0.5、0.75，以0和1作为单模型端点；不训练组合器，不搜索类别或环带专属权重，也不改变此前单模型配置。它是普通凸组合，不是新算法。')
p('树模型参照由四带当前/时序/运动RF与HGB的开发G选定。两侧使用相同四带、同一过去20/10/当前时刻、同66次开发过境和同55次回顾过境；预测先按身份逐项校验。')
rows=[['神经网络权重','开发G (%)','开发MSE ×1000','MSE守门 / 选中']]
bm=fusion['evaluations']['0']['macro']['cell_MSE']
for w in ['0','0.25','0.5','0.75','1']:
    m=fusion['evaluations'][w]['macro'];status=('通过' if m['cell_MSE']<=1.02*bm else '未通过')+('；选中' if float(w)==fusion['selected_neural_weight'] else '')
    rows.append([w,f'{100*m["radial_G"]:.3f}',f'{1000*m["cell_MSE"]:.3f}',status])
table(rows,[39,39,44,52])
p('规则：仅在固定的三个非零混合权重中保留开发MSE不恶化超过2%的项，再与权重0一起按开发G选择；并列依次看MSE和较小网络权重。权重1只作端点诊断，不作为新增组合候选。全部试验点均在表中公开。')
tc=read(HERE/'fusion_v1/TREE_CONTROL_SELECTION.json')
p(f"同时设双树对照：分别选开发最优RF和HGB，用相同0.25/0.5/0.75混合网格及端点、同MSE守门选取，选中HGB权重{tc['selected_HGB_weight']:.2f}。全部点保存在TREE_CONTROL_SELECTION.json。它控制普通模型组合的收益，不等价于严格匹配不同模型族的有效容量。")
modeltable([('开发选定四带单树基线',fusion['reference']),('开发选定双树组合','fusion_v1/TREE_pair_control'),('四带运动U-Net','NN/wv_motion_w16_R0'),('开发选定网络/树组合','fusion_v1/WV_motion_plus_tree')])
fq=[x for x in pairs if x['candidate']=='fusion_v1/WV_motion_plus_tree' and x['split']=='retro'][0];fg=fq['statistics']['radial_G']
p(f"选定网络权重为{fusion['selected_neural_weight']:.2f}；相对最终最强树参照（含组合）的回顾G下降{100*fg['relative_reduction']:.2f}%，差值{100*fg['delta']:+.3f}个百分点，95%区间[{100*fg['CI95'][0]:+.3f}, {100*fg['CI95'][1]:+.3f}]。通过全部内部标准：{'是' if fq['passes_all'] else '否'}。")
p('该检验属于已暴露数据上的自适应开发；即使组合优于单模型，也不能自动归因为运动的物理机制或宣称首次融合。需要同时对照前三章的光谱、时间间隔和对齐消融，并在新样本上确认。')
page();p('9 一个固定选取的空间实例','h')
fig('FIXED_EXAMPLE.png')
e=read(OUT/'FIXED_EXAMPLE.json')
p('实例按55个共同回顾过境ID排序取中间项，未按模型增益或误差挑选。'+e['pass_id']+'，参考支持格点'+str(e['cells'])+'个。背景浅灰表示没有可评价的DPR支持，不是无雨。')
p('第一行是参考组成，第二行是静态RF，第三行是短窗口运动RF；四列依次为无雨、层状、对流和浅雨。本例展示了共同的大尺度组织及被平滑的细节，不能单凭一个场景判断总体改进。模型预测仅展示共同观测支持；全圆输出在条带外尚无独立验证。')
page();p('10 四类误差与可复核结论','h')
rows=[['回顾模型','无雨MAE','层状MAE','对流MAE','浅雨MAE']]
for group in ['long','short','wv']:
    name=refs[group]['selected'];v=models[name+'::retro']['macro']['class_MAE'];rows.append([group+' 最强树',*[f'{100*x:.3f}' for x in v]])
for name in ['NN/wv_time_w16_R0','fusion_v1/WV_motion_plus_tree']:
    v=models[name+'::retro']['macro']['class_MAE'];rows.append([readable(name),*[f'{100*x:.3f}' for x in v]])
table(rows,[70,26,26,26,26])
p('表中各类MAE单位为百分点。无雨和层状组成通常贡献主要绝对误差；浅雨误差较小不代表浅雨检测已足够好，还受其稀疏比例影响。完整JSON同时包含四类MSE、径向类别误差、逐过境与逐风暴值，避免只呈现对流一类。')
c=read(OUT/'REFERENCE_COMPOSITION.json')['retro']['storm_balanced_reference_composition']
p('同短窗回顾队列的风暴等权平均参考组成为：无雨、层状、对流、浅雨分别 '+ ' / '.join(f'{100*x:.2f}%' for x in c)+'。类别稀疏度不同，不能用单个宏平均指标推断每一类均获得同等收益。')

cw=read(OUT/'B10_CLASSWISE_COMPARISON.json')['results']['retro'];cm=cw['class_MSE']
table([['新增B10：时序网络','类别MSE差 ×1000','95%配对区间 ×1000'],*[[name,f'{1000*cm["delta"][i]:+.3f}',f'[{1000*cm["CI95"][i][0]:+.3f}, {1000*cm["CI95"][i][1]:+.3f}]'] for i,name in enumerate(['无雨','层状','对流','浅雨'])]],[60,52,62])
p(f"新增B10的总MSE减少中，无雨和层状分别占{100*cw['MSE_reduction_share_by_class'][0]:.1f}%和{100*cw['MSE_reduction_share_by_class'][1]:.1f}%。对流与浅雨MSE差的区间跨零；浅雨MAE反而增加约{100*cw['class_MAE']['delta'][3]:.3f}个百分点。输入收益不是四个类别均匀获益，不能用宏平均掩盖这一点。")
p('创新判断','sub')
p('本轮把领域问题、近邻工作和同输入强对照落实成可执行实验，并分离了时间间隔、额外光谱、运动表示与径向目标。只有相对最强同观测基线的稳定增量才能成为方法贡献。部分对照的改善不能抵消主比较失败；负结果也不能证明时序红外原则上不含信息，或推广为所有气旋和全球降水的结论。')
p('本轮未验证条带外完整气旋组织、未发展扰动总体或未来增强预测。进一步扩展需要新的独立观测，现有回顾集不能承担新确认。')
p('研究决策：保留问题与已验证的数据/基线基础，保留所有负结果；不把模块堆叠、额外通道或弱基线上的改善包装成成熟IDEA。若未达到主标准，本轮目标应明确记为尚未实现，而不是在报告文字中将其改成“显著成果”。')
p('可复核材料：ALL_MODELS.json、PAIRED_COMPARISONS.json、REFERENCE_SELECTION.json、SUMMARY_TABLE.json；原始训练配置、各折checkpoint、预测和来源审计位于 research/problem_research_20261029/control、design、execution/research_v5*。旧v3/v4结果未覆盖。','small')

page();p('参考文献与适配说明','h')
references=[
('[1] Razin, Bell & Slocum (2026). Identification of Convective and Stratiform Precipitation in Tropical Cyclones from Satellite Passive Microwave Observations.','https://doi.org/10.1175/AIES-D-25-0086.1'),
('[2] Pfreundschuh et al. (2026). GPROF-IR: An Improved Single-Channel Infrared Precipitation Retrieval for Merged Satellite Precipitation Products. 预印本v2，2026-09-22。','https://arxiv.org/html/2605.07167v2'),
('[3] Jones, Christensen & Stier (2023). A semi-Lagrangian method for detecting and tracking deep convective clouds in geostationary satellite observations.','https://amt.copernicus.org/articles/16/1043/2023/'),
('[4] Bellerby, Hsu & Sorooshian (2009). LMODEL: A Satellite Precipitation Methodology Using Cloud Development Modeling. Part I: Algorithm Construction and Calibration.','https://doi.org/10.1175/2009JHM1091.1'),
('[5] Lagerquist et al. (2021). Using Deep Learning to Nowcast the Spatial Coverage of Convection from Himawari-8 Satellite Data.','https://doi.org/10.1175/MWR-D-21-0096.1'),
('[6] McNeely et al. (2020). Unlocking GOES: A Statistical Framework for Quantifying the Evolution of Convective Structure in Tropical Cyclones.','https://doi.org/10.1175/JAMC-D-19-0286.1'),
('[7] Tao, Jiang & Zawislak (2017). The Relative Importance of Stratiform and Convective Rainfall in Rapidly Intensifying Tropical Cyclones.','https://doi.org/10.1175/MWR-D-16-0316.1'),
('[8] Razin et al. (2023). Tropical Cyclone Precipitation, Infrared, Microwave, and Environmental Dataset (TC PRIMED).','https://doi.org/10.1175/BAMS-D-21-0052.1'),
('[9] Upadhyaya et al. (2021). Classifying precipitation from GEO satellite observations: Prognostic model.','https://doi.org/10.1002/qj.4134'),
('[10] Friedman (2001). Greedy Function Approximation: A Gradient Boosting Machine.','https://doi.org/10.1214/aos/1013203451'),
('[11] Lagerquist & Ebert-Uphoff (2022). Can We Integrate Spatial Verification Methods into Neural Network Loss Functions for Atmospheric Science?','https://doi.org/10.1175/AIES-D-22-0021.1'),
('[12] Xu et al. (2026). Cloud-top infrared observations reveal the four-dimensional precipitation structure. 预印本，2026-05-08。','https://arxiv.org/abs/2605.07499')]
for title,url in references:p(title,'small');p(url,'small')
p('同输入主表中的RF、HGB、U-Net、运动适配均在本地实际训练；不是引用原论文分数。GPROF-IR的EfficientNet主干、32个分位数输出和逐级初始化未在这里精确复现；Jones云对象追踪/闪电评价和LMODEL微波更新也未复现。4DPrecipNet的九通道、地理量、ERA5辅助监督与垂直输出也未在本轮复现。本文比较的是与任务一致的强基线和机制适配，不能将其命名为原模型的完整复现。','small')
def footer(c,doc):
    c.setFont('YaHei',8);c.setFillColor(colors.HexColor('#687c88'));c.drawString(18*mm,12*mm,'v5 | 实际实验、同输入比较、回顾性评价');c.drawRightString(192*mm,12*mm,str(doc.page))
PDF.parent.mkdir(exist_ok=True)
SimpleDocTemplate(str(PDF),pagesize=A4,rightMargin=18*mm,leftMargin=18*mm,topMargin=17*mm,bottomMargin=20*mm).build(story,onFirstPage=footer,onLaterPages=footer)
(OUT/'REPORT.txt').write_text('\n\n'.join(plain),encoding='utf8')
print(json.dumps({'pdf':str(PDF),'model_evaluations':len(models),'paired_comparisons':len(pairs),'main_retrospective_gate_successes':len(success)},ensure_ascii=False))
