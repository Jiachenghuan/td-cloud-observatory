from pathlib import Path
import os,shutil
from evidence_paths import ROOT,verify
verify()
import retained_plots as base
base.detection();base.tradeoffs();base.cohort();base.radial()
import method_plots as revised
revised.overview();revised.confirmation();revised.spatial_errors()
out=Path(os.environ.get('PAPER_FIGURE_OUTPUT',str(ROOT/'figures')))
out.mkdir(parents=True,exist_ok=True)
for ext in ['pdf','svg','png']:
    src=ROOT/'figures'/('figS02_teacher.'+ext);dst=out/src.name
    if src.resolve()!=dst.resolve():shutil.copyfile(src,dst)
print('SEVEN_FIGURES_REBUILT_ONE_FROZEN_TEACHER_ASSET_COPIED')
