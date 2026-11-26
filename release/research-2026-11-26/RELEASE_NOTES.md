This release preserves the completed microwave-supervised infrared precipitation-composition study and the latest 13-page paper with supplementary material.

The 52 binary parts (at most 64 MiB each) reconstruct the original, hash-verified research archive. Together they include preprocessed training/development/confirmation inputs, labels, teachers, supplied initial weights, trained models, frozen predictions, independent numerical replay, training reproduction adapters, and scientific provenance. The repository contains the reviewable source, configuration, statistics, and latest paper/figure sources.

Use `python scripts/restore_research_release.py` from this tagged checkout. For private repository access, authenticate GitHub CLI and add `--use-gh`. Manual downloads can be passed via `--assets-dir`; do not rename the parts. Restore verifies part hashes, the whole archive, the frozen inventory, and every extracted member.

Follow README.md to install Python 3.12 dependencies and run `scripts/verify_research_release.py`. The current study is self-contained within the restored package. The retained legacy detection pipeline has separately documented course-data and licensed-model requirements.

The frozen research archive retains its original manuscript version; the latest merged paper and editable sources are in `docs/research_20261126/` and are copied into the restored project by the restoration tool. The release does not regenerate historical upstream pretraining or all original satellite-download caches. No credentials or machine-local environments are required in the package.

The publisher retries transient API and transfer failures, verifies remote hashes before retrying ambiguous uploads, and reuses completed parts on subsequent runs. Legacy large parts, if already uploaded, are left intact; the current manifest uses the small parts.
