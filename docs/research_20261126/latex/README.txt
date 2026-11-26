IEEE MANUSCRIPT SOURCE — REVISED 26 NOVEMBER 2026

main.tex / main.pdf: 8-page manuscript, five figures.
supplement.tex / supplement.pdf: 5-page supplement, three figures.
Format: unmodified IEEEtran journal class with IEEE bibliography style.

BUILD IN THIS DIRECTORY
  tectonic --keep-logs main.tex
  tectonic --keep-logs supplement.tex
Tested with Tectonic 0.17.0+20260731. The first build may fetch its public bundle.
Alternatively, run pdflatex, bibtex, then pdflatex twice for each main file in
TeX Live/MiKTeX. Required packages include amsmath, amssymb, graphicx, booktabs,
array, cite, url, hyperref, and balance. The conventional engine and Overleaf
were not executed; compilation needs no Python or original model files.

REGENERATE FIGURES AND TABLES
Install tools/requirements.txt in an isolated Python environment, then run:
  python tools/rebuild_figures.py
  python tools/rebuild_tables.py
Set PAPER_FIGURE_OUTPUT / PAPER_TABLE_OUTPUT to redirect outputs for comparison.
Evidence hashes are checked first. Seven figures are regenerated from packaged
evidence; figS02_teacher is a retained frozen asset with a provenance sidecar.
The new spatial maps use saved, fixed-case arrays and identical reference masks.
No fitting, selection, or significance testing occurs during figure rebuilding.
PDF/SVG are vector outputs; raster satellite/map panels preserve numerical cells.

CONTENTS
main.tex, supplement.tex, references.bib: editable manuscripts.
figures/: eight PDF/SVG/350-dpi-PNG figures and provenance records.
tables/: five numerical tables. evidence/: compact frozen source measurements.
tools/: portable table and figure reconstruction. PACKAGE_INVENTORY.json:
file sizes and SHA-256 hashes. TEMPLATE_PROVENANCE.json: class/style provenance.
The separately preserved full research project contains models and inference.

AUTHOR AND JOURNAL METADATA
Author names and affiliations remain blank because none have been supplied.
Add the real author list, affiliations, correspondence, contributions, funding,
data/code availability and declarations required by the chosen journal.
No journal has been selected and no submission has been made.
This source bundle does not assign a license to third-party data or software.
IEEEtran.cls and IEEEtran.bst retain their original license/copyright headers.

REVISION SCOPE
Rewritten scholarly narrative; baseline/method/control separation; a new vector
method overview; named result comparisons; paired spatial error maps.
Original scientific results, fixed cases, model selection, and trained models
remain unchanged. Prior manuscript and full-project archives are preserved.
