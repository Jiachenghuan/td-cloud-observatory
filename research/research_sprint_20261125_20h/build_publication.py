"""Build an English research manuscript from completed, immutable numerical evidence.

--methods-preview creates an explicitly incomplete private layout proof only.
Final mode refuses to render without the real completed confirmation result.
"""
from pathlib import Path
import argparse, hashlib, html, json, sys
sys.dont_write_bytecode=True
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import BaseDocTemplate,PageTemplate,Frame,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,NextPageTemplate,KeepTogether
from PIL import Image as PILImage
from manuscript_text import TITLE,SHORT_TITLE,INTRODUCTION,METHODS,DISCUSSION,SUPPLEMENT,REFERENCES

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];EX=HERE/'execution';OUT=ROOT/'output/research_sprint_20261125_20h'
NAVY=colors.HexColor('#19364b');GRAY=colors.HexColor('#526375');TEAL=colors.HexColor('#287f77')

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def esc(value):return html.escape(str(value))
def number(value,digits=5):return f'{value:.{digits}f}'

def result_text(stats,selection):
    p=stats['primary_comparison'];b=selection['baseline'];c=selection['candidate'];chosen=stats['final_model_choice']
    cohort=read(HERE/'ROOT_CONFIRMATION_METADATA_AUDIT.json')
    geometry=read(EX/'teacher_geometry_probe/RESULT.json')
    assert geometry['status']=='COMPLETE_DESCRIPTIVE_GEOMETRY_INPUT_ABLATION'
    assert read(HERE/'ROOT_GEOMETRY_PROBE_AUDIT.json')['result_sha256']==sha(EX/'teacher_geometry_probe/RESULT.json')
    geometry_metrics=geometry['evaluations']['geometry_calibrated']['macro']
    assert cohort['source_manifest_sha256']==sha(HERE/'execution/source/FINAL_MANIFEST.json')
    lower,upper=p['CI95'];reduction=p['relative_G_reduction']*100
    evidence='The interval supports a lower radial error for E under the paired-storm analysis.' if upper<0 else 'The interval does not establish lower radial error for E under the paired-storm analysis.'
    decision='E met all three prospective project adoption conditions.' if chosen['candidate_adopted'] else 'E did not meet all three prospective project adoption conditions; the frozen development comparator was retained.'
    abstract=(f'We test whether wider-swath passive-microwave (PMW) supervision improves infrared-only estimates of precipitation-type composition during weak tropical-cyclone stages. '
      f'Four continuations of a fixed IR baseline control for extra optimization, radar-supported PMW distillation, expanded PMW distillation, and expanded IR self-distillation. '
      f'Training uses 107 storms, development selection uses 20 previously exposed storms, and confirmation uses {stats["new_storms"]} previously unused western North Pacific storms ({stats["new_passes"]} overpasses) sampled at {cohort["selected_overpass_wind_kt_min"]:g}–{cohort["selected_overpass_wind_kt_max"]:g} kt. '
      f'The target is radar-derived satellite class composition, evaluated on common eligible support at 16 km. A storm-cross-fitted PMW teacher has radial error G = 0.01418 versus 0.03589 for the IR self-teacher on training-cohort held-out support. '
      f'On fresh confirmation, expanded PMW supervision E has G = {number(p["candidate_G"])} versus {number(p["baseline_G"])} for the development-selected {b["config"]} comparator. '
      f'The paired difference is {p["mean_difference"]:+.5f} (95% storm-bootstrap interval [{lower:+.5f}, {upper:+.5f}]; one-sided sign-flip p = {p["signflip"]["p_value"]:.4g}), with {reduction:.2f}% relative G reduction and an MSE ratio of {p["MSE_ratio"]:.4f}. '
      f'{decision} Teacher advantage alone does not establish transferable gain or off-swath accuracy; the result is conditional on this support, population, and matched training design.')
    sections=[('Realized cohort and frozen selection',[
      f'The fixed acquisition rule yielded {stats["new_storms"]} fresh confirmation storms, {stats["new_passes"]} overpasses, and {stats["new_cells"]:,} eligible reference cells. The 40-storm target was {"met" if stats["target40_storms_met"] else "not met"}; the actual count, rather than the target, defines all uncertainty calculations. No previous development storm is added to increase confirmation sample size. The complete acquisition and exclusion accounting is retained in the cohort manifest.',
      f'Candidate accounting records {cohort["candidate_status_counts"].get("READY",0)} accepted storms, {cohort["candidate_status_counts"].get("NO_ELIGIBLE_SOURCE",0)} storms without an eligible source, and {cohort["candidate_status_counts"].get("NOT_REACHED",0)} candidates not reached. The retained stopping reason is {cohort["stop_reason"]}. Actual selected-overpass intensities range from {cohort["selected_overpass_wind_kt_min"]:g} to {cohort["selected_overpass_wind_kt_max"]:g} kt, with {cohort["selected_overpass_development_levels"].get("TD",0)} depression and {cohort["selected_overpass_development_levels"].get("TS",0)} tropical-storm overpasses. Confirmation overpass years span {min(cohort["selected_overpass_year_counts"])}–{max(cohort["selected_overpass_year_counts"])}. These counts come from source and membership receipts without model-score-based exclusions; the confirmation is storm-separated, not a future-year test.',
      f'The one-time development rule selected {b["config"]} at epoch {b["epoch"]} as B* and E at epoch {c["epoch"]} as the primary candidate, each with the equal three-seed, eight-transform probability ensemble. The development MSE guard for E was {"passed" if selection["development_guard_passed"] else "failed"}. These policies and all common 40-epoch mechanism predictions were fixed before evaluation-reference extraction.'
    ]),('Teacher quality and supervision support',[
      'The final PMW masks contain 124,091 radar-overlap cells and 227,145 strictly geometrically extended cells over all 177 passes. Their union is 2.83 times the overlap count, but still represents the same 107 independent training storms. Fourteen of the original 124,105 reference cells fail the additional joint teacher-support criteria. Recomputed intersection targets differ from original cell targets in 472 overlap cells, with mean absolute difference 0.0000110 over all overlap cells; original student reference targets remain unchanged. No pass uses a fallback loss.',
      'On held-out training storms and common overlap targets, calibrated PMW-teacher G is 0.014178 and cell MSE is 0.007940, versus 0.035894 and 0.027736 for the IR self-teacher. Uncalibrated PMW G is slightly lower, 0.014132, so calibration is not credited with a radial improvement. Extension mean entropy is 0.3274 versus 0.2735 on overlap; the fraction with at least one standardized TB feature exceeding |z| = 3 is 0.1878 versus 0.1569. These are distribution diagnostics, not measurements of extension error.',
      'The mapped S1-center land fraction is 8.10% on overlap and 8.61% on extension under nested storm/pass/cell weighting. Any-land overlap cells occur in 54 storms, whereas all-water-center overlap cells occur in all 107. The groups differ in membership and class/radius composition, and majority-land is nested within any-land. Their error summaries do not identify a causal land-surface bias. Water includes lakes, and a water center does not imply a wholly water-filled microwave footprint.',
      'The single 55-feature joint-teacher probe yields G = 0.014199, MSE = 0.008010, and soft cross-entropy = 0.273077, compared with 0.014178, 0.007940, and 0.272454 for PMW-only features. Its small unfavorable differences are retained descriptively. No student is trained from this 55-feature probe.',
      'A separate S1-only probe retains exactly the 13-channel-defined support, targets, storm splits, fitting schedule, and calibration rule, but uses only nine S1 channel means and standard deviations plus coordinates. It yields G = 0.014689, MSE = 0.008110, and soft cross-entropy = 0.273278. The 13-channel teacher is better on these aggregate summaries, while S1-only shallow-rain MSE is slightly lower (0.002516 versus 0.002561). This is a descriptive input ablation on fixed common support, not a test of wider S1 availability or a reproduction of the different classifier in [5]. It does not replace the frozen teacher or alter the student selection rule.'
    ]),('Primary confirmation contrast',[
      f'E has G = {number(p["candidate_G"],6)} and B* has G = {number(p["baseline_G"],6)}. The mean paired storm difference E−B* is {p["mean_difference"]:+.6f}, with 95% interval [{lower:+.6f}, {upper:+.6f}] and one-sided sign-flip p = {p["signflip"]["p_value"]:.6g}. The relative reduction is {reduction:.2f}%, and E has lower G in {p["storms_improved"]} of {p["n_storms"]} storms. {evidence}',
      f'Cell MSE is {number(p["candidate_MSE"],6)} for E and {number(p["baseline_MSE"],6)} for B*, a ratio of {p["MSE_ratio"]:.5f}. The three adoption conditions are: negative upper G interval, {p["practical_gate"]["CI"]}; ≥5% relative G improvement, {p["practical_gate"]["relative_G"]}; MSE ratio ≤1.02, {p["practical_gate"]["MSE"]}. {decision} The released default policy is {chosen["config"]}, epoch {chosen["epoch"]}; confirmation does not trigger a search over other models.'
    ])]
    mechanism=[]
    for row in stats['mechanism_family']['results']:
        mechanism.append(f'{row["candidate"]}−{row["comparator"]}: ΔG = {row["mean_difference"]:+.6f}, descriptive 95% interval [{row["CI95"][0]:+.6f}, {row["CI95"][1]:+.6f}], two-sided p = {row["p_value"]:.4g}, Holm-adjusted p = {row["p_Holm"]:.4g}.')
    mechanism.append('All five fixed contrasts are reported, including unfavorable and imprecise effects. D−C tests the teacher-supervision package, E−D its redistribution across support, I−C broad IR soft supervision, and E−I the advantage beyond that self-teacher. Their intervals do not adjust simultaneously for five comparisons; significance claims use the corrected p values.')
    sections[1][1].append(f'A single coordinate-only teacher probe uses x and y, the same two 64-unit hidden layers, the same 200-epoch fitting schedule, independent calibration, targets and five storm partitions. Its parameter count is 4,612 versus 6,276 for the 28-input PMW teacher. It yields G = {geometry_metrics["radial_G"]:.6f}, cell MSE = {geometry_metrics["cell_MSE"]:.6f}, and soft cross-entropy = {geometry_metrics["soft_CE"]:.6f}. Thus the low PMW-teacher error is not reproduced by this fixed coordinate baseline, supporting brightness-temperature information beyond this baseline. This is not a bound on stronger geometric priors or a pure causal modality comparison. These descriptive probes reuse the 107-storm training cohort and neither validate extension error nor change the primary candidate, teacher or conditional J rule.')
    sections.append(('Matched mechanisms and sensitivity checks',mechanism))
    observed=stats['observed_support_diagnostic']['G_difference']
    sensitivity=[f'Applying the strictly known-query operator yields a secondary E−B* radial difference of {observed["mean_difference"]:+.6f}, with descriptive interval [{observed["CI95"][0]:+.6f}, {observed["CI95"][1]:+.6f}]. This check cannot replace the primary whole-cell endpoint.']
    sensitivity.append('The three paired-seed primary differences are '+', '.join(f'{r["difference"]["mean_difference"]:+.6f}' for r in stats['seed_robustness'])+'. These describe training-seed sensitivity, not three independent replications of the storm population. Class-specific, shape/amplitude, and calibration estimates accompany the released policy tables.')
    diag=stats['external_PMW_diagnostic']
    if diag.get('status')=='COMPLETE_DESCRIPTIVE_PMW_DIAGNOSTIC':
        sensitivity.append(f'The frozen PMW diagnostic retains {diag["retained_cells"]:,} common cells, {diag["retained_passes"]} passes, and {diag["retained_storms"]} storms. On that common support, PMW G is {diag["PMW"]["metrics"]["macro"]["radial_G"]:.6f}, E G is {diag["candidate"]["metrics"]["macro"]["radial_G"]:.6f}, and B* G is {diag["baseline"]["metrics"]["macro"]["radial_G"]:.6f}. These descriptive estimates neither change the primary support nor enter model adoption or significance testing.')
    else:sensitivity.append('The prespecified PMW diagnostic status is '+diag.get('status','UNKNOWN')+'. Its unavailable status is retained explicitly; no alternative result is substituted.')
    sections.append(('Observation support and external-teacher diagnostics',sensitivity))
    from exploration_report import content as exploration_content
    sections.append(('Separate spatial-teacher exploration',exploration_content()['english']))
    resources=read(EX/'FINAL_RESOURCE_PHASES.json')
    assert resources['status']=='FINAL_SEPARATED_RESOURCE_ACCOUNT'
    core=resources['groups']['core'];extra=resources['groups']['conditional_J'];reproduction=read(EX/'REPRODUCTION_STUDENT_VALIDATION.json')
    reproduction_detail='Its 20- and 40-epoch parameter tensors were bitwise identical.'
    if not reproduction['all_parameters_bitwise_equal']:
        review=read(HERE/'REPRODUCTION_NUMERICAL_REVIEW.json')
        assert review['reproduction_receipt_sha256']==sha(EX/'REPRODUCTION_STUDENT_VALIDATION.json')
        comparisons=reproduction['comparisons'];r40=next(r for r in comparisons if r['epoch']==40)
        pd=r40['old_development_input_only_prediction_comparison']
        reproduction_detail=(f'It was not bitwise identical: maximum parameter differences at epochs 20 and 40 were {comparisons[0]["max_parameter_abs_difference"]:.6f} and {r40["max_parameter_abs_difference"]:.6f}. '
          f'For the 40-epoch models on three fixed old-development IR inputs, eight-transform 16 km probabilities differed by {pd["mean_abs"]:.7f} on average and {pd["max_abs"]:.7f} at maximum. '
          'Inputs, initial weights, scientific training code and the 40-epoch learning-rate sequence were verified unchanged. The check demonstrates executable retraining with quantified deviations, not bitwise or population-performance equivalence. No controlled attribution of their cause was performed, and the original models and confirmation predictions remain the formal evidence.')
    sections.append(('Computation and executable reproduction',[
      f'The 12 core student continuations used {core["fit_wall_seconds"]/3600:.3f} h of summed fit-process wall time on one RTX 5070 with 12 GiB VRAM. Core development and confirmation prediction processes used a further {core["prediction_wall_seconds"]/60:.1f} min. The optional J branch completed {extra["fit_count"]} student fits. Including separate spatial-teacher work, the delivery student rerun, prediction processes, and a conservative 60 s engineering reserve, accounted GPU-process wall time is {resources["accounted_GPU_process_hours_including_probe_reserve"]:.3f} h. This includes CPU/IO within recorded phases. Student-fit timers start after initialization and bank/checkpoint verification and exclude post-timer hashing; the sum is not exact end-to-end device occupancy, an integral of GPU utilization, or a measurement of energy use.',
      f'The successful five-PMW-teacher fit and calibration run used {resources["PMW_teacher_successful_CPU_wall_seconds"]:.1f} s on CPU. This excludes an earlier implementation failure after one fold, whose failure and repair receipt is retained. A separate actual teacher reproduction matched all nine saved pseudo-label arrays bit for bit. A full I-student reproduction from its original B0 seed was also completed. '+reproduction_detail,
      'These costs describe the present continuation and exploration round. They exclude the earlier 160-epoch B0 training and the 15 inherited IR out-of-fold teacher fits; reusing those artifacts is part of the stated experimental design. The separate release-verification receipt documents execution of the inference and independent numerical-replay entry points after extraction to a new directory, with reads of the original checkout’s source and data blocked. Installed Python libraries are shared for that portability check.'
    ]))
    return abstract,sections

def build(preview=False):
    for name,filename in [('Body','times.ttf'),('BodyBold','timesbd.ttf'),('BodyItalic','timesi.ttf'),('Sans','arial.ttf'),('SansBold','arialbd.ttf')]:pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+filename))
    pdfmetrics.registerFontFamily('Body',normal='Body',bold='BodyBold',italic='BodyItalic',boldItalic='BodyBold')
    styles={
      'title':ParagraphStyle('title',fontName='SansBold',fontSize=18,leading=23,textColor=NAVY,spaceAfter=16),
      'subtitle':ParagraphStyle('subtitle',fontName='Sans',fontSize=9,leading=13,textColor=GRAY,spaceAfter=12),
      'body':ParagraphStyle('body',fontName='Body',fontSize=10.5,leading=14.2,spaceAfter=8),
      'abstract':ParagraphStyle('abstract',fontName='Body',fontSize=10,leading=13.5,spaceAfter=12),
      'h1':ParagraphStyle('h1',fontName='SansBold',fontSize=13,leading=17,spaceBefore=13,spaceAfter=7,textColor=NAVY,keepWithNext=True),
      'h2':ParagraphStyle('h2',fontName='SansBold',fontSize=10.7,leading=14,spaceBefore=10,spaceAfter=6,textColor=NAVY,keepWithNext=True),
      'caption':ParagraphStyle('caption',fontName='Body',fontSize=9.5,leading=12.5,spaceAfter=8),
      'cell':ParagraphStyle('cell',fontName='Sans',fontSize=8.5,leading=11),
      'ref':ParagraphStyle('ref',fontName='Body',fontSize=9.2,leading=12,spaceAfter=7)
    }
    stats=selection=None
    if preview:
        destination=HERE/'artifact_qa/METHODS_LAYOUT_PREVIEW.pdf';destination.parent.mkdir(exist_ok=True)
        abstract='LAYOUT PREVIEW — The formal student experiment and fresh confirmation are still running. This proof contains no student-performance claim and is not a completed manuscript. It is retained only to inspect typography, equations, and figures before final numerical results are inserted.'
        results=[]
    else:
        stats=read(HERE/'design/FINAL_STATISTICS.json');selection=read(HERE/'design/DEVELOPMENT_SELECTION.json')
        assert stats['status']=='COMPLETE_FIXED_CONFIRMATION_STATISTICS'
        assert stats['selection_sha256']==sha(HERE/'design/DEVELOPMENT_SELECTION.json')
        abstract,results=result_text(stats,selection);destination=OUT/'Research_Manuscript.pdf';OUT.mkdir(parents=True,exist_ok=True)
    portrait=A4;wide=landscape(A4);margin=45
    doc=BaseDocTemplate(str(destination),pagesize=portrait,leftMargin=margin,rightMargin=margin,topMargin=51,bottomMargin=44,title=TITLE,author='Project research manuscript',pageCompression=1)
    def page(c,document):
        w,h=c._pagesize;c.saveState();c.setFillColor(GRAY);c.setFont('Sans',7.5)
        c.drawString(margin,h-28,SHORT_TITLE+(' | INCOMPLETE LAYOUT PROOF' if preview else ' | Research manuscript'))
        c.drawRightString(w-margin,23,str(document.page));c.setStrokeColor(colors.HexColor('#dae2e8'));c.line(margin,h-34,w-margin,h-34);c.restoreState()
    templates=[]
    for name,size in [('portrait',portrait),('wide',wide)]:
        w,h=size;frame=Frame(margin,44,w-2*margin,h-95,id=name,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        templates.append(PageTemplate(id=name,frames=[frame],onPage=page,pagesize=size))
    doc.addPageTemplates(templates);story=[]
    def p(text,style='body'):story.append(Paragraph(esc(text),styles[style]))
    def section(title,paragraphs):p(title,'h2');[p(t) for t in paragraphs]
    p(TITLE,'title');p('Controlled retrieval study · Western North Pacific · Satellite-reference validation','subtitle')
    p('Abstract','h1');p(abstract,'abstract')
    p('1. Introduction','h1');[p(t) for t in INTRODUCTION]
    p('2. Data and methods','h1')
    for title,paras in METHODS:section(title,paras)
    if not preview:
        p('3. Results','h1')
        for title,paras in results:section(title,paras)
        p('All fixed and selected confirmation policies','h2')
        rows=[['Policy','Epoch','Radial G','Cell MSE','Observed-query G']]
        rows += [[r['config'],r['epoch'],f'{r["G"]:.6f}',f'{r["MSE"]:.6f}',f'{r["observed_G"]:.6f}'] for r in stats['policy_table']]
        table=Table([[Paragraph(esc(v),styles['cell']) for v in row] for row in rows],colWidths=[66,53,102,102,182-2*margin],repeatRows=1,hAlign='LEFT')
        table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5eff2')),('GRID',(0,0),(-1,-1),.3,colors.HexColor('#cdd9df')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]));story.append(table)
        p('B0 retains its original 160-epoch checkpoint; C/D/E/I common policies have 40 continuation epochs. Additional 20-epoch entries, if any, were selected before confirmation. All rows use the same three-seed probability ensemble.','caption')
    p('4. Discussion' if not preview else 'Discussion text prepared before results','h1')
    if not preview:
        interpretation=read(HERE/'RESULT_INTERPRETATION.json')
        assert interpretation['status']=='REVIEWED_RESULT_INTERPRETATION'
        assert interpretation['statistics_sha256']==sha(HERE/'design/FINAL_STATISTICS.json')
        [p(t) for t in interpretation['english_discussion']]
    [p(t) for t in (DISCUSSION if preview else DISCUSSION[:-1])]
    p('Data and code availability','h1')
    p('The accompanying local project provides the frozen protocols, membership and source manifests, model checkpoints, reference-free sample inference, preprocessed training inputs, teacher banks, saved confirmation predictions, analysis code, and an independent numerical replay. The reproduction adapter writes new outputs and removes only expired run-time deadline checks from the immutable scientific trainer. Original observations are traceable to the public TC PRIMED and NOAA Himawari archives through acquisition records. This delivery is a local research package; no public repository or archival DOI is claimed. Upstream source attribution is retained, and no blanket license is asserted for third-party code or satellite data.')
    p('References','h1')
    for i,(citation,url) in enumerate(REFERENCES,1):story.append(Paragraph(f'[{i}] {esc(citation)} <link href="{esc(url)}" color="#236d91">{esc(url)}</link>',styles['ref']))
    p('Supplementary methodological notes','h1')
    for title,paras in SUPPLEMENT:section(title,paras)
    figures=[('F1_study_design','Study design and observation support. Swath geometry is schematic. Expanded labels are teacher estimates, whereas final agreement is measured only where a radar-derived reference is available.'),('F4_training_teacher','Training-cohort teacher diagnostics. (a) Storm-held-out radial error; (b) class-specific composition MSE; (c) teacher-estimated composition on overlap and extension; (d) reference composition retained under entropy selection. Lower entropy strongly changes the class mixture. These panels do not validate extension accuracy.')]
    if not preview:
        figures=[figures[0],('F2_confirmation','Primary confirmation effect and paired-storm variation. E and the comparator use the policies frozen on exposed development data. The interval is a paired-storm percentile bootstrap, conditional on the fitted models.'),('F3_mechanisms','All five fixed mechanism contrasts at the common 40-epoch checkpoint. Negative differences favor the first-listed method. Intervals are descriptive; significance uses the displayed Holm-adjusted p values.'),figures[1],('F5_fixed_cases','Fixed example scenes: lexicographically first, middle, and last confirmation storms, using the earliest eligible pass within each. Composition panels identify the verification support. The examples were not selected using model error.')]
    for index,(stem,caption) in enumerate(figures,1):
        path=OUT/'figures'/f'{stem}.png'
        if not path.exists():raise FileNotFoundError('Required scientific figure missing: '+str(path))
        story.extend([NextPageTemplate('wide'),PageBreak()]);p(f'Figure {index}. '+caption,'caption')
        with PILImage.open(path) as im:iw,ih=im.size
        scale=min((wide[0]-2*margin)/iw,(wide[1]-160)/ih)
        story.append(Image(str(path),width=iw*scale,height=ih*scale,hAlign='CENTER'))
    doc.build(story)
    receipt=dict(status='INCOMPLETE_METHODS_LAYOUT_PROOF' if preview else 'COMPLETE_MANUSCRIPT_FROM_FROZEN_RESULTS',file=str(destination),pdf_sha256=sha(destination),text_source_sha256=sha(HERE/'manuscript_text.py'),builder_sha256=sha(Path(__file__)),statistics_sha256=sha(HERE/'design/FINAL_STATISTICS.json') if stats else None,selection_sha256=sha(HERE/'design/DEVELOPMENT_SELECTION.json') if stats else None,figures=[stem for stem,_ in figures],fabricated_results=False)
    destination.with_suffix('.json').write_text(json.dumps(receipt,indent=2),encoding='utf8');print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--methods-preview',action='store_true');args=parser.parse_args();build(args.methods_preview)
