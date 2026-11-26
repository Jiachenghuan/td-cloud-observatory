from pathlib import Path
import json,hashlib,shutil
from evidence_paths import ROOT as R,resolve
import os
O=R;T=Path(os.environ.get('PAPER_TABLE_OUTPUT',str(R/'tables')));T.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(resolve(R/p).read_text(encoding='utf8'))
def table(name,caption,label,head,rows,width='lrrrr'):
    text='\\begin{table}[t]\n\\caption{'+caption+'}\n\\label{'+label+'}\\centering\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{'+width+'}\n\\toprule\n'+' & '.join(head)+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(str(v) for v in r)+' \\\\' for r in rows)+'\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    (T/(name+'.tex')).write_text(text,encoding='utf8')
F=read('runs/teacher_comparison/comparison.json');D=read('runs/top5_detection/comparison.json');A=read('runs/detection_improvement/evaluated_methods.json');S=read('research/research_sprint_20261125_20h/design/FINAL_STATISTICS.json')
rows=[]
for key,name in [('yolo26n','YOLO26n'),('current_yoloe','YOLOE-26s'),('fusion_v1','DINO fusion'),('aux_yoloe','Extra-track YOLOE'),('fusion_v3','Auxiliary DINO')]:
    z=F['methods'][key]['splits'];v=z['val']['scores']['0.5']['full_output'];t=z['test']['scores']['0.5'];rows.append([name,f'{100*v["recall"]:.2f}',f'{100*t["full_output"]["recall"]:.2f}',f'{t["full_output"]["fpi"]:.3f}',f'{t["ap101"]:.4f}'])
table('detection','Existing Detection Benchmark: Coverage and Cost','tab:detection',['Configuration','Val. $R_5$','Test $R_5$','FPI','AP101'],rows)
p=T/'detection.tex';text=p.read_text();text=text.replace('\\end{tabular}','\\end{tabular}\n\\par\\vspace{3pt}\\parbox{.97\\columnwidth}{\\scriptsize $R_5$ is reported in percent. FPI and AP101 use test predictions; AP101 uses IoU 0.5 and 101-point interpolation.}');p.write_text(text,encoding='utf8')
names={'B0':'Original IR (B0)','C':'CE continuation (C)','D':'Overlap PMW (D)','I':'IR self-teacher (I)','E':'Expanded PMW (E)'}
by={r['config']:r for r in S['policy_table']};rows=[]
for key in ['B0','C','D','I','E']:
    r=by[key];vals=[f'{r["G"]:.6f}',f'{r["MSE"]:.6f}']
    if key=='E':vals=['\\textbf{'+v+'}' for v in vals]
    rows.append([names[key]]+vals)
table('policies','All Fixed Methods on Confirmation Storms','tab:policies',['Method','Radial $G$','Cell MSE'],rows,width='lrr')
p=T/'policies.tex';text=p.read_text();text=text.replace('3.5pt','4pt').replace('\\end{tabular}','\\end{tabular}\n\\par\\vspace{3pt}\\parbox{.97\\columnwidth}{\\scriptsize B0 uses the original 160-epoch checkpoints. The other methods use 40 continuation epochs. All predictions average three seeds and eight geometric transforms. Lower is better.}');p.write_text(text,encoding='utf8')
table('mechanisms','Prespecified Common-40-Epoch Contrasts','tab:mechanisms',['Contrast','$\\Delta G$','95\\% interval','Holm $p$'],[[r['candidate']+'--'+r['comparator'],f'{r["mean_difference"]:+.6f}',f'[{r["CI95"][0]:+.6f}, {r["CI95"][1]:+.6f}]',f'{r["p_Holm"]:.6f}'] for r in S['mechanism_family']['results']],width='lrrr')
b=S['primary_evaluations']['baseline']['macro'];e=S['primary_evaluations']['candidate']['macro']
rows=[]
for i,n in enumerate(['No rain','Stratiform','Convective','Shallow']):rows.append([n,f'{b["class_MSE"][i]:.6f}',f'{e["class_MSE"][i]:.6f}',f'{b["class_MAE"][i]:.6f}',f'{e["class_MAE"][i]:.6f}'])
table('classes','Confirmation Class-Wise Cell Errors','tab:classes',['Class','D MSE','E MSE','D MAE','E MAE'],rows)
rows=[]
for i,n in enumerate(['No rain','Stratiform','Convective','Shallow']):rows.append([n,f'{b["radial_class_MAE"][i]:.6f}',f'{e["radial_class_MAE"][i]:.6f}'])
table('radial_classes','Confirmation Class-Wise Radial Errors','tab:radialclasses',['Class','D radial MAE','E radial MAE'],rows,width='lrr')
