"""Typeset the actual-result English working manuscript and its core evidence."""
from pathlib import Path
import re, json, hashlib, subprocess
from xml.sax.saxutils import escape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image, PageBreak, KeepTogether
from PIL import Image as PILImage


def build(fresh, lock, secondary, out):
    out = Path(out)
    pdf = out / 'ENGLISH_MANUSCRIPT.pdf'
    for name, file in [('Paper', 'times.ttf'), ('PaperBold', 'timesbd.ttf'), ('PaperItalic', 'timesi.ttf')]:
        pdfmetrics.registerFont(TTFont(name, 'C:/Windows/Fonts/' + file))
    styles = {
        'body': ParagraphStyle('body', fontName='Paper', fontSize=10.5, leading=13.8, spaceAfter=7),
        'title': ParagraphStyle('title', fontName='PaperBold', fontSize=19, leading=23, spaceAfter=14),
        'head': ParagraphStyle('head', fontName='PaperBold', fontSize=12, leading=15, spaceBefore=12, spaceAfter=7, keepWithNext=True),
        'caption': ParagraphStyle('caption', fontName='PaperItalic', fontSize=9, leading=11.5, spaceAfter=10),
        'cell': ParagraphStyle('cell', fontName='Paper', fontSize=8.4, leading=10.5),
        'ref': ParagraphStyle('ref', fontName='Paper', fontSize=9, leading=11.5, spaceAfter=7),
    }
    story = []

    def para(text, style='body'):
        if style == 'ref':
            raw = text.splitlines()
            citation = re.sub(r'\s+', ' ', ' '.join(line for line in raw if not line.startswith('https://'))).strip()
            lines = [escape(citation)] + [f'<link href="{escape(line)}" color="#235b76">{escape(line)}</link>' for line in raw if line.startswith('https://')]
            markup = '<br/>'.join(lines)
        else:
            markup = escape(text).replace('\n', '<br/>')
        paragraph = Paragraph(markup, styles[style])
        story.append(KeepTogether([paragraph]) if style == 'ref' else paragraph)

    def figure(file, caption):
        with PILImage.open(out / file) as im:
            w, h = im.size
        story.append(KeepTogether([
            Image(str(out / file), width=168 * mm, height=168 * mm * h / w),
            Paragraph(escape(caption), styles['caption']),
        ]))

    def table(rows, widths, caption):
        para(caption, 'caption')
        t = Table([[Paragraph(escape(str(v)), styles['cell']) for v in row] for row in rows],
                  colWidths=[v * mm for v in widths], repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eaf0f3')),
            ('LINEABOVE', (0, 0), (-1, 0), .7, colors.HexColor('#344956')),
            ('LINEBELOW', (0, 0), (-1, 0), .5, colors.HexColor('#344956')),
            ('LINEBELOW', (0, -1), (-1, -1), .7, colors.HexColor('#344956')),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ]))
        story.extend([t, Spacer(1, 5 * mm)])

    names = {
        'aligned_coarse_motionraw': 'Motion-registered fine composition', 'local144': 'Capacity-matched local CNN', 'context64': 'Context CNN',
        'context_motion': 'Motion CNN (original augmentation)',
        'context_motion_vector': 'Motion CNN (vector-consistent)',
        'context_eulerian': 'Eulerian feature control', 'context_repeat_current': 'Motion current-repeat control',
        'profile7': 'Seven-layer profile supervision', 'gprof_ce': 'GPROF-IR adaptation',
        'aligned_coarse_none': 'Coarse probability aggregation',
        'aligned_coarse_learned': 'Coarse aggregation + alignment',
        'aligned_native_none': 'Native supervision', 'aligned_native_learned': 'Native supervision + alignment',
        'aligned_coarse_pointmatched': 'Matched pointwise aggregation',
        'distributional_noextra_wv': 'Selected backbone: no extra WV contrast',
        'distributional_current_repeat': 'Selected backbone: current-repeat',
    }

    def label(n):
        return ' + '.join(names.get(x, x) for x in n.split('__'))

    def results_evidence():
        story.append(PageBreak())
        para('Quantitative evidence for the frozen comparison', 'head')
        rows = [['Model', 'Dev. G', 'Confirm. G', 'Confirm. MSE']]
        for n, rec in sorted(lock['records'].items(), key=lambda item: item[1]['metrics']['macro']['radial_G']):
            q = fresh['evaluations'][n]['composition']['macro']
            rows.append([label(n), f"{rec['metrics']['macro']['radial_G']:.5f}", f"{q['radial_G']:.5f}", f"{q['cell_MSE']:.5f}"])
        table(rows, [89, 26, 26, 27],
              'Table 2. All formal single models, ordered by development G. Development uses 40 held-out storms across five folds; confirmation uses 20 disjoint storms. All models share source observations and training membership. Lower is better.')
        rows = [['Registered contrast', 'G reduction', 'Difference 95% CI (pp)', 'Holm p']]
        short = {
            'raw_motion_vs_eulerian_backbone': 'Raw motion registration vs same backbone',
            'raw_motion_vs_strong_standard': 'Raw motion composition vs standard',
            'motion_vs_eulerian': 'Aligned vs Eulerian history',
            'motion_vs_repeated_current': 'Motion history vs current-repeat',
            'motion_vs_strong_standard': 'Motion vs frozen standard comparator',
            'distributional_vs_strong_standard': 'Aggregation vs frozen standard comparator',
            'fine_neighborhood_vs_pointmatched': 'Fine neighborhood vs matched pointwise',
            'final_backbone_extra_WV_information': 'Added water-vapor contrast',
            'final_backbone_history_information': 'History on the selected backbone',
        }
        for r in secondary['contrasts']:
            q = r['comparison']['radial_G']; lo, hi = q['CI95']
            rows.append([short[r['name']], f"{100*q['relative_reduction']:.2f}%", f'[{100*lo:+.3f}, {100*hi:+.3f}]', f"{r['Holm_adjusted_p']:.5f}"])
        table(rows, [73, 27, 45, 23],
              'Table 3. Nine prespecified representation contrasts. Positive reduction and negative difference favor the candidate. Intervals use storm-paired resampling; exact sign-permutation p values are Holm-adjusted jointly across nine tests. Effect magnitude and statistical evidence are separate quantities.')
        story.append(PageBreak())
        figure('06b_representation_external.png',
               'Figure 2. The development-selected aggregation model and development-frozen GPROF-IR adaptation on all 20 confirmation storms, with class-specific composition errors. Every storm and all four classes are retained.')

        story.append(PageBreak())
        figure('10_representation_examples_convective.png',
               'Figure 3. Convective fractions for the same three scenes fixed before reference access by pass-identifier hashing. Columns show current infrared brightness temperature, reference fractions on observed support, the frozen standard comparator and the selected aggregation model. Blank locations are unvalidated. The companion evidence report also shows stratiform fractions and the original primary comparison on these identical scenes.')

        story.append(PageBreak())
        figure('06c_raw_motion_external.png',
               'Figure 4. The separately registered integration of raw motion alignment and fine-location probability aggregation. The architecture and channel count match the unwarped backbone. All confirmation storms and all four classes are displayed against the same development-frozen standard comparator; the two corresponding tests belong to the nine-contrast family.')

    text = (out / 'MANUSCRIPT_DRAFT.txt').read_text(encoding='utf8')
    blocks = text.split('\n\n')
    para(blocks[0], 'title')
    para('Working manuscript | frozen storm-separated experiment | November 2026', 'caption')
    in_refs = False
    for block in blocks[1:]:
        block = block.strip()
        if not block:
            continue
        if block.startswith('RESULT-GROUNDED WORKING MANUSCRIPT'):
            continue
        if block.startswith('Companion figures:'):
            continue
        if block.startswith('Preregistered representation contrasts'):
            para('All nine prespecified representation contrasts, including effect estimates, paired intervals and Holm-adjusted tests, are reported in Table 3.')
            continue
        if block.startswith('3. RETRIEVAL'):
            table([
                ['Cohort', 'Storms', 'Overpasses', 'Cells', 'Role'],
                ['Original development', 40, 66, '46,266', 'Five-fold validation'],
                ['Previously exposed', 35, 55, '36,513', 'Additional training'],
                ['New development', 12, 22, '16,366', 'Additional training'],
                ['New confirmation', 20, 34, '24,960', 'Frozen evaluation'],
            ], [44, 17, 24, 23, 60], 'Table 1. Storm-disjoint cohort membership and evaluation roles.')
        if block.startswith('4. STATISTICAL'):
            figure('00_method.png',
                   'Figure 1. Context-conditioned fine-location probability aggregation. A matched pointwise control retains fine-channel capacity, multiply-accumulates, global context and the same aggregation operator. Native-footprint and alignment terms are separately controlled.')
        if block.startswith('6. DISCUSSION'):
            results_evidence()
        if block.startswith('REFERENCES'):
            story.append(PageBreak()); in_refs = True
        lines = block.splitlines()
        heading = lines[0]
        is_heading = bool(re.match(r'^\d+\. [A-Z]', heading)) or heading in ['ABSTRACT', 'REPRODUCIBILITY', 'REFERENCES']
        if is_heading:
            para(heading, 'head')
            if len(lines) > 1:
                para('\n'.join(lines[1:]), 'ref' if in_refs else 'body')
        elif in_refs:
            para(block, 'ref')
        else:
            para(block)

    def footer(canvas, doc):
        canvas.setFont('Paper', 8)
        canvas.setFillColor(colors.HexColor('#5a6a73'))
        canvas.drawString(21 * mm, 12 * mm, 'Temporal infrared precipitation composition | Working manuscript')
        canvas.drawRightString(189 * mm, 12 * mm, str(doc.page))

    SimpleDocTemplate(str(pdf), pagesize=A4, leftMargin=21 * mm, rightMargin=21 * mm,
                      topMargin=18 * mm, bottomMargin=20 * mm,
                      title=blocks[0], author='Research workspace').build(story, onFirstPage=footer, onLaterPages=footer)
    render = out / 'english_rendered'; render.mkdir(exist_ok=True)
    for old_page in render.glob('page-*.png'):
        assert old_page.resolve().parent == render.resolve()
        old_page.unlink()
    poppler = Path('C:/Users/Chenghuan Jia/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe')
    subprocess.run([str(poppler), '-scale-to', '1400', '-png', str(pdf), str(render / 'page')], check=True)
    receipt = dict(status='RENDERED_REQUIRES_VISUAL_INSPECTION', pdf=str(pdf.resolve()),
                   pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(), pages=len(list(render.glob('page-*.png'))))
    (out / 'ENGLISH_PAPER_RECEIPT.json').write_text(json.dumps(receipt, indent=2), encoding='utf8')
    print(json.dumps(receipt), flush=True)
