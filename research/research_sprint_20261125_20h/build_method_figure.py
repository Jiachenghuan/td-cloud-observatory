"""Publication method diagram; data counts come from verified local receipts."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'research/problem_research_20261029/design/research_v6_10h/catboost_deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch, FancyArrowPatch


def main():
    support = json.loads((HERE / 'ROOT_TEACHER_SUPPORT_AUDIT.json').read_text())
    manifest = HERE / 'execution/source/FINAL_MANIFEST.json'
    n_confirm = len({row['storm'] for row in json.loads(manifest.read_text())['rows']}) if manifest.exists() else None
    out = ROOT / 'output/research_sprint_20261125_20h/figures'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    navy, blue, teal, orange, gray = '#19364b', '#376b9e', '#4c958b', '#ba6a32', '#607080'
    fig = plt.figure(figsize=(12.1, 6.2), facecolor='white')
    left = fig.add_axes([.045, .30, .30, .60])
    left.set_xlim(-1.25, 1.25); left.set_ylim(-1.3, 1.25); left.set_aspect('equal'); left.axis('off')
    disk = Circle((0, 0), 1, facecolor='#eef2f5', edgecolor=gray, linewidth=1)
    left.add_patch(disk)
    for radius in [.2, .4, .6, .8]:
        left.add_patch(Circle((0, 0), radius, fill=False, edgecolor='#d2dce3', linewidth=.6))
    wide = Rectangle((-.69, -1.1), 1.38, 2.2, facecolor='#c9e0dc', edgecolor='none', alpha=.9)
    wide.set_clip_path(disk); left.add_patch(wide)
    narrow = Rectangle((-.23, -1.1), .46, 2.2, facecolor=blue, edgecolor='none', alpha=.8)
    narrow.set_clip_path(disk); left.add_patch(narrow)
    left.plot(0, 0, marker='+', color='white', markersize=10, markeredgewidth=1.8)
    left.text(-1.2, 1.17, 'a  Observation support', fontsize=12, weight='bold', color=navy)
    left.text(0, -1.17, 'Storm-centered 500 km domain', ha='center', color=navy)
    left.text(0, -1.29, 'Schematic swaths; not sensor footprint geometry', ha='center', fontsize=7.5, color=gray)
    legend = fig.add_axes([.055, .095, .295, .175]); legend.axis('off')
    legends = [('#eef2f5', 'IR observations: model inputs at inference'),
               (blue, 'Radar-origin type: original reference support'),
               ('#c9e0dc', 'PMW extension: training pseudo-labels')]
    for index, (color, label) in enumerate(legends):
        y = .91 - index * .28
        legend.add_patch(Rectangle((0, y - .08), .055, .13, facecolor=color, edgecolor=gray, linewidth=.4))
        legend.text(.08, y, label, va='center', fontsize=8)
    right = fig.add_axes([.38, .08, .58, .84]); right.set_xlim(0, 1); right.set_ylim(0, 1); right.axis('off')
    right.text(0, .99, 'b  Separate optimization, teacher and coverage effects', fontsize=12, weight='bold', color=navy, va='top')

    def box(x, y, w, h, text, fill='#f1f4f6', fontsize=9, color=navy):
        right.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=.008,rounding_size=.013', facecolor=fill, edgecolor='#c6d0d8', linewidth=.7, clip_on=False))
        right.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fontsize, color=color, linespacing=1.45)

    box(0, .72, .29, .17, '107 training storms\n177 overpasses\nFixed IR baseline warm start')
    box(.35, .72, .29, .17, 'PMW teachers\nFive storm-held-out folds\nSeparate calibration storms', '#e3f0ed')
    box(.70, .72, .29, .17, 'IR self-teacher\nArchived storm-held-out\nThree-seed ensemble', '#e8eef5')
    right.text(.01, .654, 'Continuation: same 107 storms, IR inputs, steps and student architecture', fontsize=9, weight='bold', color=navy)
    rows = [
        ('C', 'Reference CE only', '#f1f4f6'),
        ('D', 'Reference CE + 0.50 PMW on overlap', '#e3f0ed'),
        ('E', 'Reference CE + 0.25 PMW overlap + 0.25 PMW extension', '#d5e8e3'),
        ('I', 'Reference CE + 0.25 IR overlap + 0.25 IR extension', '#e8eef5'),
    ]
    for index, (label, description, color) in enumerate(rows):
        y = .547 - index * .09
        box(.0, y, .075, .066, label, color, fontsize=11)
        box(.10, y, .89, .066, description, color, fontsize=8.5)
    right.text(.01, .222, 'All four: 3 paired seeds x 40 epochs; checkpoints 20 / 40; D4 inference', fontsize=8.4, color=gray)
    confirm = f'{n_confirm} fresh storms' if n_confirm is not None else 'Target: 40 fresh storms'
    box(0, .057, .43, .115, '20 exposed development storms\nOne checkpoint / comparator selection', '#f5eee5', fontsize=8.5)
    box(.55, .057, .44, .115, confirm + '\nLocked predictions, then one evaluation', '#f5eee5', fontsize=8.5)
    right.add_patch(FancyArrowPatch((.44, .113), (.535, .113), arrowstyle='-|>', mutation_scale=13, color=orange, linewidth=1.2))
    right.text(.5, .002, 'E is the fixed candidate; comparator chosen from B0 / C / D / I.', ha='center', fontsize=8.4, color=navy)
    fig.text(.055, .035, f"Measured training support: {support['D_cells']:,} overlap + {support['extension_cells']:,} extension cells; {support['supervision_over_D']:.2f}x coverage.", fontsize=8.7, color=navy)
    fig.text(.055, .011, 'Grid cells are correlated observations, not additional independent storms. Full-domain reference truth is unavailable.', fontsize=8, color=gray)
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(out / ('F1_study_design.' + suffix), dpi=240, facecolor='white')
    plt.close(fig)
    (out / 'F1_METADATA.json').write_text(json.dumps(dict(status='FINAL_COUNTS' if n_confirm is not None else 'AWAITING_CONFIRMATION_COUNTS', confirmed_storms=n_confirm, support=support, schematic=True), indent=2), encoding='utf-8')
    print(out / 'F1_study_design.png')


if __name__ == '__main__':
    main()
