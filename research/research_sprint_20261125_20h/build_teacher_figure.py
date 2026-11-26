"""Plot completed, storm-held-out training-cohort teacher diagnostics."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'research/problem_research_20261029/design/research_v6_10h/catboost_deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    source = HERE / 'design/TEACHER_DIAGNOSTICS.json'
    diagnostics = json.loads(source.read_text(encoding='utf-8'))
    assert diagnostics['status'] == 'COMPLETE_TRAINING_ONLY_TEACHER_QA'
    assert not diagnostics['development_data_used'] and not diagnostics['new_confirmation_labels_read']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    navy, blue, teal, pale, orange = '#19364b', '#376b9e', '#4c958b', '#9fc5bb', '#ba6a32'
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.0))
    fig.subplots_adjust(left=.075, right=.97, bottom=.20, top=.94, hspace=.58, wspace=.30)
    for axis in axes.flat:
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_axisbelow(True); axis.grid(axis='y', color='#e3e9ed', linewidth=.6)
    names = ['IR_OOF_ensemble_T1', 'PMW_uncalibrated', 'PMW_calibrated']
    labels = ['IR ensemble', 'PMW raw', 'PMW calibrated']
    colors = [blue, pale, teal]
    values = [diagnostics['OOF_D_evaluations'][name]['metrics']['macro']['radial_G'] * 100 for name in names]
    axes[0, 0].bar(labels, values, color=colors, width=.57)
    for index, value in enumerate(values):
        axes[0, 0].text(index, value + .09, f'{value:.3f}', ha='center', fontsize=9)
    axes[0, 0].set_ylim(0, max(values) * 1.22)
    axes[0, 0].set_ylabel('Radial G (percentage points)')
    axes[0, 0].set_title('a  Held-out-storm teacher performance', loc='left', weight='bold', color=navy)
    classes = ['No rain', 'Stratiform', 'Convective', 'Shallow']
    x = np.arange(4)
    for offset, name, label, color in [(-.18, names[0], 'IR ensemble', blue), (.18, names[2], 'PMW calibrated', teal)]:
        values = np.asarray(diagnostics['OOF_D_evaluations'][name]['metrics']['macro']['class_MSE']) * 1000
        axes[0, 1].bar(x + offset, values, width=.34, label=label, color=color)
    axes[0, 1].set_xticks(x, classes); axes[0, 1].set_ylabel('Class-composition MSE x 1,000')
    axes[0, 1].set_title('b  Class-specific composition error', loc='left', weight='bold', color=navy)
    axes[0, 1].legend(frameon=False, fontsize=8)
    class_colors = ['#b9c4cc', '#376b9e', '#ba6a32', '#6a9b78']
    composition = np.array([diagnostics['support_macro'][key]['predicted_composition'] for key in ['D', 'extension']]) * 100
    bottom = np.zeros(2)
    for index, (label, color) in enumerate(zip(classes, class_colors)):
        axes[1, 0].bar([0, 1], composition[:, index], bottom=bottom, width=.58, color=color, label=label)
        bottom += composition[:, index]
    axes[1, 0].set_xticks([0, 1], ['Radar overlap', 'PMW extension'])
    axes[1, 0].set_ylim(0, 105); axes[1, 0].set_ylabel('Teacher-estimated composition (%)')
    axes[1, 0].set_title('c  Expansion shifts the predicted composition', loc='left', weight='bold', color=navy, fontsize=10)
    handles, legend_labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, fontsize=8.5, ncol=4, loc='lower center', bbox_to_anchor=(.5, .074))
    risk = diagnostics['entropy_risk_coverage']
    composition = np.array([row['target_composition'] for row in risk]) * 100
    bottom = np.zeros(len(risk))
    for index, color in enumerate(class_colors):
        axes[1, 1].bar(np.arange(len(risk)), composition[:, index], bottom=bottom, width=.6, color=color)
        bottom += composition[:, index]
    axes[1, 1].set_xticks(np.arange(len(risk)), [f"{row['retained_fraction']:.0%}" for row in risk])
    axes[1, 1].set_ylim(0, 105); axes[1, 1].set_xlabel('Fraction retained, ranked by lowest teacher entropy')
    axes[1, 1].set_ylabel('Retained reference composition (%)')
    axes[1, 1].set_title('d  Low entropy mainly selects no rain', loc='left', weight='bold', color=navy, fontsize=10)
    fig.text(.075, .045, '107 training storms; every reported target storm is excluded from teacher fitting and calibration.', fontsize=8.5, color=navy)
    fig.text(.075, .022, 'Different teacher architectures and calibration; no claim of isolated sensor causality. Extension composition is estimated, not verified.', fontsize=8, color='#607080')
    output = ROOT / 'output/research_sprint_20261125_20h/figures'
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(output / ('F4_training_teacher.' + suffix), dpi=240, facecolor='white')
    plt.close(fig)
    (output / 'F4_METADATA.json').write_text(json.dumps(dict(status='COMPLETE_TRAINING_ONLY_DIAGNOSTIC_FIGURE', source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), calibrated_radial_G_exceeds_uncalibrated=True, fresh_confirmation_included=False), indent=2), encoding='utf-8')
    print(output / 'F4_training_teacher.png')


if __name__ == '__main__':
    main()
