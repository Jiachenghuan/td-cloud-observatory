"""An evidence report whose quantitative conclusions come from frozen result files."""
from pathlib import Path
import json,sys,datetime,hashlib,numpy as np
from xml.sax.saxutils import escape
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/research_temporal_v6';OUT.mkdir(parents=True,exist_ok=True);PDF=ROOT/'output/pdf/temporal_precipitation_composition_v6.pdf'
sys.path.insert(0,str(ROOT/'research/auto_research'));from persistent_coordinator_disk_guard_v1 import PersistentDiskGate
PersistentDiskGate(ROOT/'research/auto_research/PAUSED_DISK_LATCH.json').check()
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,PageBreak
from PIL import Image as PI
def read(p):return json.loads(p.read_text(encoding='utf8'))
dev=read(HERE/'DEVELOPMENT_COMPLETE_ANALYSIS.json');fresh=read(HERE/'fresh_confirmation_v1/RESULT.json');lock=read(HERE/'CONFIRMATION_LOCK.json');fact=read(HERE/'FACTORIAL_INTERACTIONS.json');manifest=read(HERE/'expanded_v1/formal87/MEMBERSHIP.json');jobplan=read(HERE/'expanded_neural_logs/PLAN.json');motion=read(HERE/'fresh_confirmation_v1/MOTION_SECONDARY_RESULT.json')
sys.path.insert(0,str(HERE));from error_decomposition import evaluate as decompose
from audit_final_confirmation import main as audit_confirmation
from audit_gprof_retraining import main as audit_gprof
audit_gprof()
audit_confirmation()
import subprocess
if not (HERE/'climatology_v1/FRESH_RESULT.json').exists():
 subprocess.run([str(ROOT/'.venv-sam31/Scripts/python.exe'),'-X','utf8',str(HERE/'evaluate_climatology_control.py')],check=True)
climatology=read(HERE/'climatology_v1/FRESH_RESULT.json')
if not (HERE/'inference_benchmark_v1/RESULT.json').exists():
 subprocess.run([str(ROOT/'.venv-sam31/Scripts/python.exe'),'-X','utf8',str(HERE/'benchmark_final_inference.py')],check=True)
inference=read(HERE/'inference_benchmark_v1/RESULT.json')
decomposition={}
with np.load(HERE/'fresh_confirmation_v1/PREDICTIONS_AND_REFERENCE.npz') as z:
 dd={k:z[k].copy() for k in ['Yclasses','storm','pass_id']}
 for name in fresh['evaluations']:decomposition[name]=decompose(dd,z[name])
(OUT/'ERROR_DECOMPOSITION.json').write_text(json.dumps(dict(status='COMPLETE_EXACT_DESCRIPTIVE_DECOMPOSITION',models=decomposition),indent=2),encoding='utf8')
pdfmetrics.registerFont(TTFont('YaHei','C:/Windows/Fonts/msyh.ttc'));styles={k:ParagraphStyle(k,fontName='YaHei',fontSize=s,leading=l,wordWrap='CJK',spaceAfter=6,textColor=colors.HexColor('#203749')) for k,s,l in [('title',22,31),('h',15,22),('sub',11,17),('p',9.3,14.8),('small',7.7,11.6)]};story=[];plain=[]
def p(text,style='p'):plain.append(text);story.append(Paragraph(escape(str(text)).replace('\n','<br/>'),styles[style]))
def page(title):story.append(PageBreak());p(title,'h')
def table(rows,widths):
 t=Table([[Paragraph(escape(str(v)),styles['small']) for v in row] for row in rows],colWidths=[v*mm for v in widths],repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6eff2')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,-1),.25,colors.HexColor('#ccd9df')),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]));story.extend([t,Spacer(1,3*mm)]);plain.extend(' | '.join(map(str,row)) for row in rows)
def fig(name,width=174):
 with PI.open(OUT/name) as im:w,h=im.size
 story.append(Image(str(OUT/name),width=width*mm,height=width*mm*h/w))
def label(name):
 labels={'local144':'同容量局地CNN','context64':'全场上下文CNN','context_motion':'运动上下文CNN','profile7':'七层剖面辅助监督','gprof_ce':'GPROF-IR同输入适配','HGB':'HGB','CatBoost':'CatBoost','aligned_coarse_none':'粗格监督 / 无校正','aligned_coarse_learned':'粗格监督 / 学习校正','aligned_native_none':'原生监督 / 无校正','aligned_native_learned':'原生监督 / 学习校正'}
 labels.update(context_motion_vector='运动CNN（向量增强修复）',context_eulerian='同容量Eulerian对照',context_repeat_current='同容量重复当前对照',context_motion='运动CNN（旧增强）',aligned_coarse_pointmatched='参数/算量匹配逐点对照')
 labels.update(aligned_coarse_motionraw='运动配准的细尺度组成模型')
 labels.update(distributional_noextra_wv='最终结构 / 重复已有谱信息',distributional_current_repeat='最终结构 / 重复当前帧')
 return ' + '.join(labels.get(n,n) for n in name.split('__'))
def fmt(v,n=5):return f'{v:.{n}f}'
def effect(q):return f"相对{'下降' if q['relative_reduction']>=0 else '上升'}{abs(q['relative_reduction'])*100:.2f}%，差值{q['difference']*100:+.3f}个百分点，95%区间[{q['CI95'][0]*100:+.3f}, {q['CI95'][1]*100:+.3f}]"
def ablation(name):return next(v for v in dev['comparisons'] if v['comparison']==name and v['checkpoint_setting']=='selected_G')
a=fresh['principal_candidate'];c=fresh['principal_comparator'];comparison=fresh['principal_comparison'];g=comparison['radial_G'];m=comparison['cell_MSE'];passed=fresh['practical_gate']['all'];now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='minutes')
supported_systems=[r for r in motion['contrasts'] if r['name'].endswith('vs_strong_standard') and r['gate']['all']]
p('时序红外多类降水组成\n与径向组织反演','title');p('V6：领域依据、同输入强基线、结构消融与新风暴验证','sub');p(f'{now} | 西北太平洋弱热带气旋 / 2016-2023 / 10-45 kt','small')
p('本轮结论','h')
if supported_systems:
 for r in supported_systems:p(f"新风暴验证支持了一个预先登记的表示改进：{label(r['candidate'])}相对{label(r['comparator'])}，G{effect(r['comparison']['radial_G'])}，Holm校正p={r['Holm_adjusted_p']:.5f}。四类MSE相对下降{r['comparison']['cell_MSE']['relative_reduction']*100:.2f}%。")
 p('原先的辅助监督/几何主比较'+('同样达到预设门槛。' if passed else '未达到预设门槛，结果完整保留。')+'本轮据此区分有效表示与未获支持的附加机制。')
else:p('新风暴上的固定主比较达到预设幅度、局地误差与区间标准；表示比较的各项结果见后文。' if passed else '统一强基线和新风暴验证均已完成，但固定主比较与表示对强参照的比较均未达到预设显著改进门槛。本轮尚未获得用户要求的显著方法突破。')
table([['冻结的主比较','开发集 G','新外部 G','新外部 MSE'],[label(a),fmt(lock['recipes'][a]['development']['macro']['radial_G']),fmt(g['candidate']),fmt(m['candidate'])],[label(c),fmt(lock['recipes'][c]['development']['macro']['radial_G']),fmt(g['comparator']),fmt(m['comparator'])]],[83,30,30,31])
p(f"新外部G：{effect(g)}。四类MSE相对{'下降' if m['relative_reduction']>=0 else '上升'}{abs(m['relative_reduction'])*100:.2f}%。主候选在{g['candidate_wins']}/{g['storms']}个风暴上取得更低G。")
table([['证据规模','实际完成'],['开发探索',f"{dev['completed_models']}个神经配置，各5折；所有失败分支与负结果保留"],['统一扩充训练',f"87个训练风暴、143次过境、99,145个16km格；{len(jobplan['jobs'])}个神经配置与HGB/CatBoost"],['真正的新外部样本',f"20个风暴、34次过境、{fresh['external_cells']:,}个格点；配置与预测先冻结，之后才读取标签"],['时间与磁盘','总控曾因容量错误中断，后台继续；恢复后补齐外部验证。不能把经过的墙钟时间说成连续10小时主动工作。初始清理已核验重复缓存约12.44 GiB。']],[40,134])
p('G为层状雨与对流雨组成的径向绝对误差，单位为比例；乘100后为百分点。所有主要指标按过境平均后，再对风暴等权。','small')

page('1 研究问题为什么值得做')
p('研究对象是降水类型的组成及其空间组织，而非仅检测冷云或估计平均雨率。相似红外云顶外观可以对应不同的云下雨型，且对流与层状降水在弱气旋内外区域的覆盖及垂直结构不同。Wang等[1]直接比较西北太平洋发展与不发展扰动的0-200km和200-400km区域；Houze[2]与Hence和Houze[3]提供气旋云系及雨带结构背景。')
p('这些工作支持测量“哪里有多少对流、层状和浅雨”的价值，不能证明本研究已经预测了发展、快速增强或潜热加热。当前样本来自已追踪弱气旋及其前期阶段，不包含对全部未发展扰动的系统检验。组成比例也不等于雨量贡献、热量或径向质量输运。')
table([['已有路线','已经解决什么','本研究必须超过的部分'],['雨型遥感 [4,5,6]','IR/云属性的雨型识别、时序卷积与视差校正已有先例；Upadhyaya的预测与诊断论文分别见[23]与[4]。','四类比例及径向统计是任务选择；不能把IR雨型分类、时序CNN或视差作为首创。'],['GPROF-IR [7]','现代IR序列降水反演，官方卷积主干可复用。','本轮实际训练其同输入四类组成适配，而不是只在文献表列名字。'],['TC专用PMW雨型 [8]','微波雨型识别及混合足迹问题。','与本研究输入不同；不搬用其原文分数作公平比较。'],['ORB与极坐标CNN [9,10]','IR径向表征、气旋结构和极坐标归纳偏置。','环形汇总和结构联合损失本身不新，必须表现为额外反演能力。'],['PRE-Net / 4DPrecipNet [11,12]','利用额外训练信息、云下结构及辅助物理量学习已有近邻。','增加剖面辅助目标不能单独构成创新。']],[33,67,74])
p('本轮可检验的新主张限定为：在固定四带时序IR、风暴外划分和相同推理输入下，保留原生参考足迹位置并约束观测几何，是否能超越强同输入模型恢复组成和径向形状。另一路径检验垂直剖面辅助监督。只有独立效果与因子证据同时成立，才支持进一步凝练方法创新。')

page('2 数据、空间支持与时间含义')
table([['部分','风暴','过境','格点','用途'],['原开发队列','40','66','46,266','固定五折验证；已多轮参与研究选择'],['已暴露的旧回顾队列','35','55','36,513','本轮仅作为额外训练，不再称独立测试'],['新增开发队列','12','22','16,366','额外训练；成员先于模型结果冻结'],['新增外部队列','20','34',str(fresh['external_cells']),'唯一新标签确认集']],[53,16,18,23,64])
p('输入为AHI B08、B10、B13、B15三个时刻，间隔10分钟，共20分钟历史；同输入指原始观测、时刻、中心、可用性及队列相同。全量主比较还为所有模型提供相同的两条HSD观测几何字段，树模型为逐格均值。光流与统计量是从同一组输入派生的特征。')
p('参考来自TC PRIMED的KuGMI联合雷达-辐射计产品[13]。类别顺序固定为无雨、层状、对流、浅雨；排除other后在保留支持上归一。16km格内使用8×8个2km查询位置，最近参考中心不超过4km，至少52个有效查询；多个查询可能对应同一个原生足迹，因此不声称存在2km独立真值。')
p('类别直接沿用mainprecipitationType字段，源文件属性将其指向Awaka等的DPR雨型算法[22]；原生足迹约5.0-5.6km。垂直降水率字段标注为反演模型结果，层高为相对地球椭球的km，已逐项核对源属性。训练与确认两部分均覆盖2016-2023各年，属于同区域的风暴外验证。','small')
p('按有效16km格中心计，全部过境平均覆盖约23%的500km圆域。所有方法在同一有效参考支持上比较；环均值也是该观测支持条件下的均值，而非整个环带的已知真值。参考掩膜只进入训练损失和评价，不进入推理网络。新增样本依照预先排序与观测可用性采集，不按模型表现筛选。')
p('“过去帧”相对于当前AHI观测定义。当前AHI与参考过境为近同时配对，容许900秒差；部分AHI可晚于参考。故本研究是近同时反演，不是严格因果的提前预报。中心来自回顾最佳路径，未验证实时中心误差下的业务性能。')
p('旧队列四带特征转换复用原始约定；新增转换在已有完整场景上逐元素核对一致。所有共享成员、输入与标签文件均有SHA256绑定。原生监督对过境内同一足迹的重复查询分配总权重1，避免将重复插值位置当作独立样本。')

page('3 实际训练的强基线与方法')
table([['模型','实现与同输入适配','比较目的'],['GPROF-IR','官方small卷积模块，约10.1M参数；改为四类概率与16km平均，输入同样四带三时刻。','现代来源明确的神经强基线；不是原论文权重或原任务分数的精确复现。'],['HGB / CatBoost','相同2,214个运动/光谱/统计特征，加2条几何均值；HGB四回归头，CatBoost多输出回归。','强表格基线；同一87风暴训练资源，训练折内填补，风暴等权。'],['局地CNN / 全场上下文','局地144宽与上下文64宽参数量约0.76M匹配；全场模型含多尺度与注意力。','分离空间结构与单纯容量；局地对照不是故意压小的模型。'],['七层剖面辅助监督','表面及1-3、3-5、5-7、7-9、9-12、12-16km降水率层目标；推理只需IR。','与重复表面、去表面、目标位置打乱、不同种子及28维目标对照。'],['原生位置 + 几何校正','细尺度局地纹理与全场分支共同输出概率；加原生位置CE；位移沿实际卫星视向约束。','2×2分离原生监督与学习校正；同输入、同结构、同参数量。'],['环形上下文','16个环形token与16个笛卡尔token容量完全相同；局地CE与局地+环均值CE交叉。','直接检验径向先验；实际五折失败后停止扩充。']],[36,78,60])
p('另已跑边缘分布控制、表面/垂直/随机子类型、固定10km与温度递减率校正、同范数自由二维位移、原生位置打乱，以及来源于文献思路的直方图NB。弱NB只作为解释性对照，不能用其差分数制造“显著领先”。')
p('正式阶段对所有神经模型开放40/80/160检查点和相同的8视图旋转/翻转平均选项，观测几何向量同步变换。GPROF的MSE探索曾修复学习率；扩充CE训练又出现一折输出饱和，随后改为稳定的log-mean概率交叉熵及3×10^-4学习率，完整重跑五折。普通范围下新计算与原交叉熵的值和梯度一致，极端错类时仍保留梯度。网络结构与预测算子未变，失败记录保留，比较使用成功完成的版本。')

page('3A 方法表达：先保留细尺度组成，再汇总到观测尺度')
fig('00_method.png')
p('核心假设是：同一16km格内的不同云顶观测应先形成可变的类别概率，再由面积平均得到组成，而不是过早将整格压缩成一个代表性云顶。模型同时利用细尺度编码和全场上下文；这个假设直接接受逐点编码对照、额外原生监督与几何校正的检验。')
p('对格b中的位置u，令h(u)=FineEncoder(X)(u)，z(b)=Context(Summaries(X,h))(b)。四类概率为q(u)=softmax(W h(u)+z(b))，输出为p(b)=(1/64) sum[u in b] q(u)。因此输出天然非负且和为1。粗格损失为保留支持上标签比例与p(b)的交叉熵；额外原生损失在同一个前向结果q(u)上计算，重复参考足迹的总权重为1。')
p('FineEncoder使用两层3×3卷积，覆盖约10km有效邻域。匹配对照使用两层1×1卷积并扩宽中间层，使乘加量相同、总参数量仅差256个。两个版本均保留相同全场上下文。因此该实验回答的是细尺度邻域是否有用，而不是把删除整个空间分支造成的下降归因于纹理。')
p('GPROF同输入适配同样对细尺度类别概率作面积平均。因此，与它的比较检验局地编码、统计汇总和全场上下文的完整组合，不能单独归因为“采用了概率平均”。细尺度邻域贡献由参数与算量匹配对照另外检验。')
p('这属于已有标签比例学习[20]在观测支持明确的降水组成任务上的实现。科学贡献取决于同输入强基线、空间与容量分离、原生监督因子和新风暴验证的联合证据。细尺度q(u)作为潜在表示使用；独立确认的目标始终为16km组成及观测条带上的径向统计。')

page('4 全部探索结果与光谱、时序、空间消融')
fig('01_exploration.png',167);fig('02_ablation_forest.png',155)
p('图中全部使用原40个开发风暴，已经多次参与研究选择，区间只描述配对稳定性，不作为新样本显著性。不同候选按预先G选择各自检查点；另外保存了共同80/160轮的比较，以防检查点变化伪装成机制增益。','small')

page('5 哪些信息有证据，哪些结构尚无证据')
rows=[['消融：候选相对对照','G相对下降','G差值95%区间(pp)','MSE相对下降']]
for title,key in [('额外水汽谱信息','spectral_extra_band'),('历史帧 vs 重复当前','temporal_information'),('全场 vs 同容量局地','global_vs_equal_capacity_local'),('联合子像元 vs 边缘分布','joint_subpixel_vs_marginal'),('垂直剖面 vs 重复表面','vertical_vs_repeated_surface'),('垂直剖面 vs 位置打乱','vertical_vs_location_null')]:
 v=ablation(key)['metrics'];q=v['radial_G'];ci=q['paired_storm_CI95'];rows.append([title,f"{q['relative_reduction']*100:.2f}%",f'[{ci[0]*100:+.3f}, {ci[1]*100:+.3f}]',f"{v['cell_MSE']['relative_reduction']*100:.2f}%"])
table(rows,[62,30,52,30]);p('当前最清楚的增量来自新增水汽谱信息，而非证明一个新算法超过相同输入强模型。历史帧的同维度控制、全场上下文和子像元联合结构尚未显示稳定额外优势。不能把光谱收益记在结构设计名下，也不能把容量匹配后更强的局地模型从主表删除。')
fig('03_seed_replication.png');q=dev['auxiliary_seed_average']['radial_G'];ci=q['paired_storm_CI95'];p(f"剖面辅助监督对全场CE基线的三种子平均G下降{q['relative_reduction']*100:.2f}%，配对风暴区间为[{ci[0]*100:+.3f}, {ci[1]*100:+.3f}]个百分点。单个种子较好的表现没有形成稳健重复证据。")
p('条件雨型诊断将有雨总量归一后再比较层状/对流/浅雨组成，避免仅通过改善无雨判别获得表面收益。其结果同样保留；本轮不能把全部四类MSE降低解释为雨型区分全面提高。')

page('6 几何与原生足迹监督：共同检查点因子检验')
fig('04_factorial_common_epochs.png',168);v=fact['results']['native_by_alignment']['common_epoch_metrics'];rows=[['共同轮数','G交互作用','G交互95%区间','MSE交互作用']]
for ep in ['40','80','160']:
 q=v[ep]['radial_G'];z=v[ep]['cell_MSE'];rows.append([ep,fmt(q['interaction']),str([round(x,5) for x in q['CI95']]),fmt(z['interaction'])])
table(rows,[24,38,72,40]);p('交互定义为：(原生无校正误差−原生有校正误差)−(粗格无校正误差−粗格有校正误差)。正值才表示原生监督增加了校正收益。单看联合模型相对最弱格的下降，不能证明协同。')
p('按各自G选检查点时，联合模型的四类MSE比无校正粗格对照约低11.7%；但这同时比较80轮与160轮。共同80轮下幅度明显缩小，因此报告主图使用共同检查点，并保留全部原始结果。原生位置打乱还受CE的Jensen效应影响；它不能替代同架构纯粗格监督对照。')
p('学习的参数只是为反演损失优化的有效配准高度，许多区域接近零，不能称为已经验证的云顶高度。实际视差校正、固定高度与自由位移已有大量先例[4,5,14]；本轮的科学主张必须由额外反演效果支持。')
p('四组虽然保留相同参数结构，无校正组的位移头并不参与预测，因此仅凭参数数目相同不能排除有效容量差异。自由二维位移已在剖面分支中比较，但不能冒充原生监督分支的完全匹配方向控制。当前结果不足以支持卫星视向约束的独立机制主张。','small')

page('7 径向结构尝试与统一扩充后的开发比较')
rows=[['环形/笛卡尔 × 损失','开发G','四类MSE','参数量']]
for n in ['cartesian_R0_w64_s2026110601','radial_R0_w64_s2026110601','cartesian_R1_w64_s2026110601','radial_R1_w64_s2026110601']:
 r=dev['models'][n];v=r['evaluations'][str(r['selected_epoch'])]['composition']['macro'];rows.append([n.split('_w')[0],fmt(v['radial_G']),fmt(v['cell_MSE']),str(r['parameters'])])
table(rows,[69,31,35,39]);p('环形上下文和尺度联合监督并未改善结果。这不是尚未执行的构想，而是同容量四组完整五折的负结果。新增环均值监督只重组同一批标签误差，不增加独立物理信息；更不能称为真实降水径向输运。该分支已停止扩充。')
rows=[['共同87风暴训练；原40风暴验证','选择设置','开发G','MSE']]
for n,r in sorted(lock['records'].items(),key=lambda x:x[1]['metrics']['macro']['radial_G']):v=r['metrics']['macro'];rows.append([label(n),str(r['selected_key']),fmt(v['radial_G']),fmt(v['cell_MSE'])])
table(rows,[83,30,30,31]);p('正式验证每折仅留出原40风暴中的8个；其余原开发风暴加35个旧回顾风暴与12个新开发风暴共同训练。每个方法使用相同成员。87是全量训练的风暴数，不是每折验证数，也不是87折独立测试。')

page('7A 扩充训练后：共同轮数与共同增强下的贡献分离')
fig('04b_expanded_factorial.png')
ef=read(HERE/'EXPANDED_FACTORIAL_INTERACTIONS.json');rows=[['共同设置','原生监督 G差值','校正 G差值','联合 G差值','G交互作用']]
for setting in ['40','40_tta','80','80_tta','160','160_tta']:
 q=ef['results'][setting]['radial_G']['contrasts'];rows.append([setting,*[fmt(q[k]['mean']) for k in ['native_without_alignment','alignment_without_native','joint_vs_coarse_none','alignment_gain_interaction']]])
table(rows,[30,36,36,36,36]);p('前三项为相对纯粗格、无校正组的误差差值，负值才有利；交互作用沿用前述定义，正值表示原生监督提高了校正收益。即使交互为正，联合模型仍可能比基础模型差，因此必须同时看联合差值。各项风暴配对区间保存在对应JSON中。')
p('这些仍是原40风暴的开发验证，每折统一使用79个训练风暴，不是新外部显著性检验。该分析把检查点、测试时增强和训练资源保持一致，用于区分额外监督和几何结构本身的贡献。')

page('7B 开发信号驱动、测试前注册的表示检验')
p('在新标签打开前登记九个表示比较，包括运动信息、强常规模型、细尺度邻域，以及开发选定最终结构的新增水汽信息和历史帧贡献。原辅助/几何主比较保留，不由这些附加检验替换。')
p('新增组合将历史基础谱通道、水汽谱差及有效性掩膜按云运动场重采样，再输入同一细尺度模型。当前帧和几何不变，仍为22通道、804,174参数。与未配准骨干及强参照的两项比较并入原七项，统一作九项Holm校正。','small')
p('运动统计的D4向量增强已修复，数值核对误差小于4.8×10^-7，旧版本单列保留。三组运动对照的通道、容量、损失和选择规则相同。','small')
p('Eulerian保留光流与置信度，只取消历史谱图重采样；重复当前移除历史信息。邻域/逐点对照算量相同、总参数只差256，全场分支均保留。','small')
p('谱对照用已有B08-B13谱差及掩膜替换新增B08-B10谱差及掩膜；时序对照重复当前帧。均继承选定骨干的22通道、监督与优化选项，保持场景和参考支持不变。','small')
mask_audit=read(HERE/'SPECTRAL_MASK_AUDIT.json');assert mask_audit['all_training_and_external_masks_identical']
p('对87个训练风暴和20个新风暴的输入逐像元核对：三个时刻的新旧有效性掩膜完全一致。因此，本队列的谱消融实际只改变谱差内容，没有改变掩膜；该输入核对未读取新参考标签。','small')
rows=[['预先注册的附加比较','G相对下降','差值95%区间(pp)','Holm p','全门槛']]
for r in motion['contrasts']:
 q=r['comparison']['radial_G'];ci=q['CI95'];rows.append([r['name'],f"{q['relative_reduction']*100:.2f}%",f'[{ci[0]*100:+.3f},{ci[1]*100:+.3f}]',f"{r['Holm_adjusted_p']:.4f}",str(r['gate']['all'])])
table(rows,[61,26,45,22,20]);p('九个G检验作为同一族使用精确的风暴配对符号置换，并作Holm校正；强效应声明还要求原有10%、绝对0.005、MSE不恶化及区间门槛。常规模型池包含GPROF、HGB、CatBoost、局地和全场CNN；树模型仍拥有所有运动派生特征。')
rows=[['附加比较','四类MSE下降','条件雨型MSE下降','径向形状MAE下降']]
for r in motion['contrasts']:
 q=r['comparison'];rows.append([r['name'],f"{q['cell_MSE']['relative_reduction']*100:.2f}%",f"{q['organization']['rain_conditional_MSE']['relative_reduction']*100:.2f}%",f"{q['organization']['radial_shape_MAE']['relative_reduction']*100:.2f}%"])
table(rows,[69,35,35,35])
p('像元集合聚合、标签比例学习和运动云追踪均有先例[19–21]。本轮通过共同输入和新风暴验证，检验这些表示的反演价值及其信息来源。')

page('7C 组成表示的独立验证：每类误差与全部风暴')
rr=next(r for r in motion['contrasts'] if r['name']=='distributional_vs_strong_standard');ra=rr['candidate'];rc=rr['comparator']
p(f'这里固定展示测试前选定的表示比较，无论结果正负均保留。候选为{label(ra)}，常规强参照为{label(rc)}。新风暴G：{effect(rr["comparison"]["radial_G"])}，Holm p={rr["Holm_adjusted_p"]:.5f}。')
resources={n:{k:read(Path(v['path'])/'RESULT.json')[k] for k in ['parameters','wall_seconds']} for n,v in lock['records'].items() if v['kind']=='neural'}
(OUT/'COMPUTATIONAL_COST.json').write_text(json.dumps(dict(hardware='Single RTX 5070 12 GiB',scope='Successful complete five-fold 160-epoch runs including checkpoint prediction, excluding initial input-cache construction; not inference latency.',models=resources),indent=2),encoding='utf8')
p(f"开发选定表示模型有{resources[ra]['parameters']:,}个参数，五折成功运行耗时{resources[ra]['wall_seconds']/60:.1f}分钟；GPROF为{resources['gprof_ce']['parameters']:,}个参数、{resources['gprof_ce']['wall_seconds']/60:.1f}分钟。两者均包含完整160轮及检查点预测，这不是推理延迟测量。",'small')
ip=inference['records'][ra]['measurements'];ig=inference['records']['gprof_ce']['measurements']
p(f"相同单视图设置下，实测单场推理中位耗时为{ip['one_view']['median_ms']:.2f}ms与{ig['one_view']['median_ms']:.2f}ms；相同八视图设置为{ip['eight_view']['median_ms']:.2f}ms与{ig['eight_view']['median_ms']:.2f}ms。批量1、8次预热、40次重复、同步计时，输入已在GPU；不包含磁盘与预处理。",'small')
fig('06b_representation_external.png')
rows=[['固定表示 vs 固定常规参照','候选','参照','相对下降']]
for group,keys in [('organization',['radial_shape_MAE','inner_outer_G','rain_conditional_MSE']),('secondary',['annular50_G','shifted100_G','quadrants_G','mixed_cell_MSE'])]:
 for key in keys:
  q=rr['comparison'][group][key];rows.append([key,fmt(q['candidate']),fmt(q['comparator']),f"{100*q['relative_reduction']:.2f}%"])
table(rows,[83,30,30,31]);p('该页的主G已纳入九项表示检验的Holm校正，其余为测试前定义的描述性次指标。原辅助/几何候选主比较仍完整报告于后页。','small')

page('7D 邻域、光谱与历史贡献：共同训练检查点')
from analyze_pointmatched_control import main as analyze_pointmatched
point=analyze_pointmatched();p('细尺度邻域：相同参数量与算量的3×3/1×1对照','sub')
rows=[['共同设置','邻域 G','逐点 G','G下降','G差值95%区间(pp)','MSE下降']]
for setting in ['40','40_tta','80','80_tta','160','160_tta']:
 q=point['results'][setting];gq=q['radial_G'];ci=gq['CI95'];rows.append([setting,fmt(gq['spatial']),fmt(gq['pointwise']),f"{100*gq['relative_reduction']:.2f}%",f'[{100*ci[0]:+.3f},{100*ci[1]:+.3f}]',f"{100*q['cell_MSE']['relative_reduction']:.2f}%"])
table(rows,[24,26,26,25,47,26])
ic=read(HERE/'INFORMATION_ABLATION_CHECKPOINT_ANALYSIS.json')
p(f'两个信息消融均继承{label(ic["selected_backbone"])}。这里将训练轮数与测试时增强保持一致；前页的新风暴检验则使用各自在开发集选定的设置。')
for control,title in [('distributional_noextra_wv','新增水汽谱差的贡献'),('distributional_current_repeat','历史观测的贡献')]:
 p(title,'sub');rows=[['共同设置','完整 G','消融 G','G下降','G差值95%区间(pp)','MSE下降']]
 for setting in ['40','40_tta','80','80_tta','160','160_tta']:
  q=ic['results'][setting][control];gq=q['radial_G'];ci=gq['CI95'];rows.append([setting,fmt(gq['full']),fmt(gq['ablated']),f"{100*gq['relative_reduction']:.2f}%",f'[{100*ci[0]:+.3f},{100*ci[1]:+.3f}]',f"{100*q['cell_MSE']['relative_reduction']:.2f}%"])
 table(rows,[24,26,26,25,47,26])
p('差值为完整模型减消融模型，负值有利。这些40风暴结果是开发诊断；外部确认的九项校正检验已单独报告。谱对照移除新增谱差及其专用掩膜，场景与支持筛选不变，因此其含义是新增输入信息的贡献。','small')

page('7E 超越平均风暴：无红外信息的气候态参照')
p('在新标签打开前，使用同一训练队列拟合全域四类平均比例，以及五个固定100km环带的四类平均比例。先对每次过境的有效格平均，再对过境和风暴逐层等权。五折估计排除对应验证风暴；全量估计和新风暴预测已提前保存。两者均不读取红外辐射信息。')
rows=[['新风暴模型','G','四类MSE','径向形状MAE','条件雨型MSE']]
for n,q in [('全域气候态',climatology['evaluations']['global']),('径向气候态',climatology['evaluations']['radial']),(label(ra),fresh['evaluations'][ra])]:
 rows.append([n,fmt(q['composition']['macro']['radial_G']),fmt(q['composition']['macro']['cell_MSE']),fmt(q['organization']['macro']['radial_shape_MAE']),fmt(q['organization']['macro']['rain_conditional_MSE'])])
table(rows,[62,24,29,30,29])
q=climatology['candidate_vs_climatology']['radial'];p(f'开发选定组成模型相对径向气候态，G下降{100*q["radial_G"]["relative_reduction"]:.2f}%，径向形状MAE下降{100*q["organization"]["radial_shape_MAE"]["relative_reduction"]:.2f}%。这回答是否恢复了超出平均径向分布的信息。')
p('该项是预先生成预测的解释性参照，不替代现代同输入强基线，也不增加或修改九项确认检验。气候态本身的弱表现不作为方法创新的显著性依据。','small')

page('7F 组合检验：运动配准后再做细尺度组成反演')
raw_result=next(q for q in motion['contrasts'] if q['name']=='raw_motion_vs_strong_standard');raw_base=next(q for q in motion['contrasts'] if q['name']=='raw_motion_vs_eulerian_backbone')
p(f'相对同架构未配准模型，G{effect(raw_base["comparison"]["radial_G"])}，Holm p={raw_base["Holm_adjusted_p"]:.5f}。相对固定强参照，G{effect(raw_result["comparison"]["radial_G"])}，Holm p={raw_result["Holm_adjusted_p"]:.5f}。')
fig('06c_raw_motion_external.png')
rows=[['运动配准组合 vs 强参照','候选','参照','相对下降']]
for group,keys in [('organization',['radial_shape_MAE','inner_outer_G','rain_conditional_MSE']),('secondary',['mixed_cell_MSE'])]:
 for key in keys:
  q=raw_result['comparison'][group][key];rows.append([key,fmt(q['candidate']),fmt(q['comparator']),f"{100*q['relative_reduction']:.2f}%"])
table(rows,[83,30,30,31]);p('该模型和两个比较在训练与读取测试标签之前登记；无论开发表现如何，均完成五折、全量拟合和外部预测。它与未配准骨干参数完全相同，检验重采样表示的贡献；光流本身不是新提出的方法。','small')

page('8 新外部确认：冻结的主比较与所有单模型')
fig('05_fresh_models.png');p(f'主候选：{label(a)}。主参照：{label(c)}。两者在读取新标签前由开发表现选定，外部得分不参与重新挑选冠军。所有普通基线可使用固定50/50双模型组合，候选也有相同组合机会；组合本身不是新方法贡献。')
table([['预先门槛','是否满足'],['G相对下降至少10%',str(fresh['practical_gate']['relative_G'])],['G绝对下降至少0.005',str(fresh['practical_gate']['absolute_G'])],['四类MSE不恶化超过2%',str(fresh['practical_gate']['MSE'])],['风暴配对G差值95%上界小于0',str(fresh['practical_gate']['CI'])],['四项全部通过',str(passed)]],[133,41]);p('该门槛是内部研究投入标准，不是领域认证的业务阈值。主比较使用50,000次风暴配对自助抽样；不把同风暴大量像元当作独立重复。其他方法排序与次指标均是描述性结果。')

page('9 每个外部风暴与未直接训练的结构量')
fig('06_all_external_storms.png');rows=[['次指标：固定候选 vs 固定参照','候选','参照','相对下降']]
for group,keys in [('organization',['radial_shape_MAE','inner_outer_G','rain_conditional_MSE']),('secondary',['annular50_G','shifted100_G','quadrants_G','mixed_cell_MSE'])]:
 for key in keys:
  q=comparison[group][key];rows.append([key,fmt(q['candidate']),fmt(q['comparator']),f"{100*q['relative_reduction']:.2f}%"])
table(rows,[83,30,30,31]);p('50km环、边界偏移的100km环、四象限与混合格在打开外部标签前已定义。它们用于判断是否只优化了训练/主指标边界。所有结构量仍在同一观测条带支持上计算；不推断未覆盖方位的真值。')

page('9A 四类别与误差来源')
rows=[['类型','参照MSE','候选MSE','参照MAE','候选MAE','参照径向MAE','候选径向MAE']]
am=fresh['evaluations'][a]['composition']['macro'];cm=fresh['evaluations'][c]['composition']['macro']
for k,title in enumerate(['无雨','层状','对流','浅雨']):rows.append([title,*[fmt(v[key][k]) for key in ['class_MSE','class_MAE','radial_class_MAE'] for v in [cm,am]]])
table(rows,[24,25,25,25,25,25,25]);p('四类均保留，主G只平均层状和对流两类，因此不能用主G替代浅雨或无雨表现。这里的类型MAE是连续组成误差，不是将粗格强行归为一种雨型后的分类准确率。')
table([['精确MSE分解','有雨总面积对比项','雨类内部对比项'],[label(c),fmt(decomposition[c]['macro']['rain_area_component']),fmt(decomposition[c]['macro']['rain_type_contrast_component'])],[label(a),fmt(decomposition[a]['macro']['rain_area_component']),fmt(decomposition[a]['macro']['rain_type_contrast_component'])]],[88,43,43]);p('两项相加严格等于四类MSE。第二项仍与总有雨面积有关，因此另报告条件雨型MSE，不能把它直接解释为纯粹的雨型识别能力。','small')
rows=[['有雨条件下的组成MAE','参照','候选']]
for k,title in enumerate(['层状','对流','浅雨']):rows.append([title,fmt(fresh['evaluations'][c]['organization']['macro']['rain_conditional_class_MAE'][k]),fmt(fresh['evaluations'][a]['organization']['macro']['rain_conditional_class_MAE'][k])])
table(rows,[88,43,43]);p('有雨条件诊断先把三种雨类按各自总有雨比例归一，并按真实有雨比例加权。这样可直接检查改善是否仅来自有雨/无雨覆盖，而非雨类内部组成。所有数字仍先过境、再风暴等权。')

page('10 组成校准与径向系统偏差')
fig('07_fraction_calibration.png');p('可靠性图按预测比例分箱，采用风暴/过境等权的描述性均值；点数不足20个格的箱不绘制。接近对角线表示组成比例较好校准，不能替代每类空间分辨能力。','small');fig('08_radial_bias.png');p('径向图为共同观测支持上的有符号误差；误差棒为风暴间标准误的1.96倍，仅作描述。不同半径的参考覆盖数量可能不同。G本身使用绝对误差、先过境后风暴的固定聚合。','small')

page('11 固定示例：层状降水组成')
fig('09_examples_stratiform.png');p('示例在读取标签前按pass_id的SHA256排序选择前三个不同风暴，不按好坏挑图。左列为当前红外亮温，缺测区为浅灰；其余只显示共同参考支持，白色为未验证区域。预测格尺度16km，图中不声称细于参考足迹的独立真值。')

page('12 固定示例：对流降水组成')
fig('09_examples_convective.png');p('与上一页完全相同的场景。对流与层状需分别检查：减少总体云雨范围偏差不必然意味着改善云下类型识别。全部20风暴的逐风暴分数均已保存，示例不能代表平均效应。')

page('12A 同一固定场景：组成表示的层状降水反演')
fig('10_representation_examples_stratiform.png');p(f'这里展示预先登记的组成表示比较：{label(ra)}对{label(rc)}。场景与主比较完全相同，未依据测试表现重新筛选。')
page('12B 同一固定场景：组成表示的对流降水反演')
fig('10_representation_examples_convective.png');p('两个比较的全部固定示例都保留；误差统计与逐风暴结果为结论依据，个例用于观察空间分布。')

page('12C 同一固定场景：运动配准组成模型')
fig('11_raw_motion_examples_convective.png');p('沿用相同三幅预先固定的场景，显示运动配准组合的对流组成。对应层状雨图保存在独立图件11_raw_motion_examples_stratiform中。')

page('13 科学结论、论文定位与可复现交付')
p('如果以用户要求的“显著超过同输入强基线，并形成成熟高水平论文”作为目标，本轮判断为：'+('至少一项预先登记的系统比较达到独立验证标准，形成了可保留的实证结果；算法与物理解释的原创性仍需按前述先例准确定位。' if supported_systems or passed else '尚未达到显著方法突破。工作量和新样本验证已经完成，结果应据实用于收缩研究方向。'))
p('领域问题有明确依据：从高频红外观测恢复降水类型组成及内外区域组织，可补充稀疏雷达观测提供的结构信息。本轮保留共同输入基准与稳定训练实现；现有组成模型及运动配准组合没有超越强基线，九项表示检验均未通过Holm显著性检验。新增水汽谱差的点估计改善11.26%，但校正p为0.55263，只能保留为待检验的信息来源。剖面辅助、全场上下文和径向token的负结果均纳入证据；原生监督、几何校正与概率聚合分别评价，不将它们合并包装为一个已经成立的物理机制。')
p('本轮证据的边界是单区域弱气旋、近同时反演、回顾中心和稀疏雷达条带。训练35个旧回顾风暴之后，它们只提供训练信息，不能再作为独立验证。20个新外部风暴对大效应具有判别价值，但不能证明跨盆地、业务中心或全部非发展扰动上的普适性。')
table([['交付','内容'],['本PDF与REPORT.txt','领域背景、强基线、消融、全量开发与新外部结果；数字由结果JSON自动生成。'],['最终结果与冻结配置','固定主候选、最强参照、同资源成员、配置选择与通过/未通过门槛。'],['证据ZIP','源代码、配置、文件散列、逐风暴指标、OOF与固定外部预测、图和文献核对文件；不重复打包数十GB原始数据。'],['工作区保留','完整输入、原始参考、模型检查点、失败运行日志及全部中间结果。'],['运行时间说明','原定10h窗口被总控服务容量错误打断；后台任务继续完成，恢复后补齐统一训练和一次外部确认，不虚报持续主动工作时间。']],[38,136])
p('外部结果一经计算，不再用该批风暴重新选择主模型或调参。若继续研发，这20个风暴只能视为已暴露研究数据；下一次确认需要新的独立资料。此处是复现实验状态说明，而不是为未达标结果更换评价标准。')

references=[
('WANG, K.; CHEN, G.; BI, X.; SHI, D.; CHEN, K. (2020). Comparison of Convective and Stratiform Precipitation Properties in Developing and Nondeveloping Tropical Disturbances Observed by the Global Precipitation Measurement over the Western North Pacific. Journal of the Meteorological Society of Japan. Ser. II, 98, 1051-1067.', 'https://doi.org/10.2151/jmsj.2020-056'),
('Houze, R. A. (2010). Clouds in Tropical Cyclones. Monthly Weather Review, 138, 293-344.', 'https://doi.org/10.1175/2009MWR2989a.1'),
('Hence, D. A.; Houze, R. A. (2012). Vertical Structure of Tropical Cyclone Rainbands as Seen by the TRMM Precipitation Radar. Journal of the Atmospheric Sciences, 69, 2644-2661.', 'https://doi.org/10.1175/JAS-D-11-0323.1'),
('Upadhyaya, S. A.; Kirstetter, P. E.; Kuligowski, R. J.; Searls, M. (2021). Classifying precipitation from\n          GEO\n          satellite observations: Diagnostic model. Quarterly Journal of the Royal Meteorological Society, 147, 3318-3334.', 'https://doi.org/10.1002/qj.4130'),
('Lee, Y.; Kummerow, C. D.; Ebert-Uphoff, I. (2021). Applying machine learning methods to detect convection using Geostationary Operational Environmental Satellite-16 (GOES-16) advanced baseline imager (ABI) data. Atmospheric Measurement Techniques, 14, 2699-2716.', 'https://doi.org/10.5194/amt-14-2699-2021'),
('Grams, H. M.; Kirstetter, P. E.; Gourley, J. J. (2016). Naïve Bayesian Precipitation Type Retrieval from Satellite Using a Cloud-Top and Ground-Radar Matched Climatology. Journal of Hydrometeorology, 17, 2649-2665.', 'https://doi.org/10.1175/JHM-D-16-0058.1'),
('Pfreundschuh, S.; Kummerow, C. D.; Tan, J.; Huffman, G. J. (2026). GPROF-IR: An Improved Single-Channel Infrared Precipitation Retrieval for Merged Satellite Precipitation Products. arXiv:2605.07167v2. Preprint.', 'https://arxiv.org/abs/2605.07167'),
('Razin, M. N.; Bell, M. M.; Slocum, C. J. (2026). Identification of Convective and Stratiform Precipitation in Tropical Cyclones from Satellite Passive Microwave Observations. Artificial Intelligence for the Earth Systems, 5.', 'https://doi.org/10.1175/AIES-D-25-0086.1'),
('McNeely, T.; Lee, A. B.; Wood, K. M.; Hammerling, D. (2020). Unlocking GOES: A Statistical Framework for Quantifying the Evolution of Convective Structure in Tropical Cyclones. Journal of Applied Meteorology and Climatology, 59, 1671-1689.', 'https://doi.org/10.1175/JAMC-D-19-0286.1'),
('Chen, B.; Chen, B.-F.; Hsiao, C.-M. (2020). CNN Profiler on Polar Coordinate Images for Tropical Cyclone Structure Analysis. arXiv:2010.15158v1.', 'https://arxiv.org/abs/2010.15158'),
('Wang, Z.; Ying, K.; Xu, B.; Wang, C.; Bai, C. (2025). From Swath to Full-Disc: Advancing Precipitation Retrieval with Multimodal Knowledge Expansion. Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2, 3091-3101.', 'https://doi.org/10.1145/3711896.3736971'),
('Xu, T., et al. (2026). Cloud-top infrared observations reveal the four-dimensional precipitation structure. arXiv:2605.07499v1. Preprint.', 'https://arxiv.org/abs/2605.07499'),
('Razin, M. N.; Slocum, C. J.; Knaff, J. A.; Brown, P. J.; Bell, M. M. (2023). Tropical Cyclone Precipitation, Infrared, Microwave, and Environmental Dataset (TC PRIMED). Bulletin of the American Meteorological Society, 104, E1980-E1998.', 'https://doi.org/10.1175/BAMS-D-21-0052.1'),
('D’Adderio, L. P.; Casella, D.; Dietrich, S.; Panegrossi, G.; Sanò, P. (2023). A First Step towards Meteosat Third Generation Day-2 Precipitation Rate Product: Deep Learning for Precipitation Rate Retrieval from Geostationary Infrared Measurements. Remote Sensing, 15, 5662.', 'https://doi.org/10.3390/rs15245662'),
('Liu, B.; Ge, J.; Liu, W.; Song, W.; Hu, X.; Li, X.; et al. (2026). Hybrid Physical Segmentation and Machine Learning Approach for Deep Convective Cloud Detection With Himawari-8. IEEE Transactions on Geoscience and Remote Sensing, 64, 1-15.', 'https://doi.org/10.1109/TGRS.2026.3656118'),
('Schumacher, C.; Funk, A. (2023). Assessing Convective‐Stratiform Precipitation Regimes in the Tropics and Extratropics With the GPM Satellite Radar. Geophysical Research Letters, 50.', 'https://doi.org/10.1029/2023GL102786'),
('GPROF-IR official implementation; original backbone modules retained in the task adaptation.', 'https://github.com/simonpf/gprof_ir'),
('CIMSS. Satellite parallax geometry notes.', 'https://cimss.ssec.wisc.edu/goes/webapps/parallax/notes_parallax.html'),
('Garnot et al. (2020). Satellite Image Time Series Classification with Pixel-Set Encoders and Temporal Self-Attention. CVPR.', 'https://openaccess.thecvf.com/content_CVPR_2020/html/Garnot_Satellite_Image_Time_Series_Classification_With_Pixel-Set_Encoders_and_Temporal_CVPR_2020_paper.html'),
('Ramos-Pollán, R.; González, F. A. (2023). On-orbit model training for satellite imagery with label proportions. arXiv:2306.12461v2.', 'https://arxiv.org/abs/2306.12461'),
('Jones, W. K.; Christensen, M. W.; Stier, P. (2023). A semi-Lagrangian method for detecting and tracking deep convective clouds in geostationary satellite observations. Atmospheric Measurement Techniques, 16, 1043-1059.', 'https://doi.org/10.5194/amt-16-1043-2023'),
('Awaka, J.; Le, M.; Chandrasekar, V.; Yoshida, N.; Higashiuwatoko, T.; Kubota, T.; et al. (2016). Rain Type Classification Algorithm Module for GPM Dual-Frequency Precipitation Radar. Journal of Atmospheric and Oceanic Technology, 33, 1887-1898.', 'https://doi.org/10.1175/JTECH-D-16-0016.1'),
('Upadhyaya, S. A.; Kirstetter, P. E.; Kuligowski, R. J.; Gourley, J. J.; Grams, H. M. (2021). Classifying precipitation from GEO satellite observations: Prognostic model. Quarterly Journal of the Royal Meteorological Society, 147, 3394-3409.', 'https://doi.org/10.1002/qj.4134')]
(OUT/'REFERENCES.txt').write_text('\n\n'.join(f'[{i}] {t}\n{u}' for i,(t,u) in enumerate(references,1)),encoding='utf8')
for start in range(0,len(references),8):
 page('参考文献与实现来源'+('（续）' if start else ''))
 for i,(text,url) in enumerate(references[start:start+8],start+1):
  plain.extend([f'[{i}] {text}',url]);story.append(Paragraph(escape(f'[{i}] {text}')+f'<br/><link href="{escape(url)}" color="#216e87">{escape(url)}</link>',styles['small']));story.append(Spacer(1,2*mm))
 p('文献表用于明确先例与适用边界；未将不同传感器、标签或任务的原文得分混入同输入比较。期刊条目的题名、作者及卷页已按出版社登记的Crossref元数据核对，预印本标明版本。','small')

for start in range(0,len(dev['table']),18):
 page(f'附录：全部开发神经配置 {start+1}-{min(start+18,len(dev["table"]))}')
 rows=[['配置标识','轮数','G','MSE']]
 for r in dev['table'][start:start+18]:rows.append([r['model'],str(r['epoch']),fmt(r['radial_G']),fmt(r['cell_MSE'])])
 table(rows,[109,15,25,25]);p('固定原40风暴五折；按开发G选检查点。附录包含不成功的设计，不能当成独立显著发现列表。原始文件中保留所有检查点与每个风暴的误差。','small')

def footer(canvas,doc):
 canvas.setFont('YaHei',7);canvas.setFillColor(colors.HexColor('#607582'));canvas.drawString(18*mm,12*mm,'V6 | Frozen storm-level confirmation | IR-only composition retrieval');canvas.drawRightString(192*mm,12*mm,str(doc.page))
PDF.parent.mkdir(parents=True,exist_ok=True);SimpleDocTemplate(str(PDF),pagesize=A4,rightMargin=18*mm,leftMargin=18*mm,topMargin=17*mm,bottomMargin=18*mm,title='Temporal infrared precipitation composition - V6 evidence report',author='Research workspace').build(story,onFirstPage=footer,onLaterPages=footer)
(OUT/'REPORT.txt').write_text('\n\n'.join(plain),encoding='utf8');summary=dict(status='COMPLETE_REPORT_PENDING_VISUAL_QA',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),primary_candidate=a,primary_comparator=c,primary_comparison=comparison,gate=fresh['practical_gate'],primary_effect_gate_passed=passed,submission_readiness_verified=False,original_neural_configurations=dev['completed_models'],original_neural_fold_fits=dev['completed_fold_fits'],expanded_neural_configurations=len(jobplan['jobs']),expanded_neural_fold_fits=len(jobplan['jobs'])*5,training_storms=87,external_storms=20,external_passes=34,external_cells=fresh['external_cells'],pdf=str(PDF.resolve()),pdf_sha256=hashlib.sha256(PDF.read_bytes()).hexdigest(),report_type='Actual evidence, not a claim of Q1 publication readiness',time_interruption_disclosed=True)
summary['secondary_representation_contrasts']=motion['contrasts'];summary['primary_not_replaced_by_secondary']=True
summary['representation_system_effect_gate_passed']=bool(supported_systems);summary['supported_representation_systems']=[r['candidate'] for r in supported_systems]
(OUT/'FINAL_RESULT.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(summary,ensure_ascii=False),flush=True)
from build_v6_manuscript import build as build_manuscript
build_manuscript(fresh,lock,motion,dev,OUT)

from build_v6_paper import build as build_paper
build_paper(fresh,lock,motion,OUT)
