"""Assemble the final adjudication into the retained historical research narrative.

The new chapter is authored only after the frozen confirmation and statistical
analysis complete. This builder refuses provisional outcomes.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, html, json, re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/final_round_20261112'

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--chapter', required=True)
    parser.add_argument('--result', required=True)
    args = parser.parse_args()
    result_path = Path(args.result).resolve()
    chapter_path = Path(args.chapter).resolve()
    result = json.loads(result_path.read_text(encoding='utf-8'))
    assert result['experiment_analysis_complete'] is True, 'Complete experiments and analysis first'
    assert result['confirmation_evaluated_once'] is True
    remaining = set(result.get('pending_required_work', []))
    assert remaining <= {'html_visual_QA', 'evidence_packaging', 'delivery_audit'}, 'Scientific work remains'
    if result.get('delivery_complete'):
        assert not remaining, 'Do not mark an unfinished delivery complete'
    assert result['final_model_choice'] and result['conclusion']
    original = OUT / '本轮前历史研究全景.html'
    receipt = json.loads((OUT/'PRE_ROUND_SNAPSHOT.json').read_text(encoding='utf-8'))
    assert sha(original) == receipt['sources'][0]['sha256']
    page = original.read_text(encoding='utf-8')
    page = page.replace('</style>', '#conclusion .table-wrap{max-width:100%;overflow-x:auto}#conclusion figure{margin:1.2em 0}#conclusion figcaption{font-size:13px;color:var(--muted)}@media print{#conclusion .table-wrap{overflow:visible}}\n</style>', 1)
    page = page.replace('整理：2026.11.12', '整理：2026.11.20')
    page = page.replace('实验截至：2026.11.06', '历史实验截至：2026.11.06；末轮截至：2026.11.20')
    # Preserve the original offline figures and interactions. Historical sections
    # are labelled so their once-fresh 20 storms cannot be mistaken for this round.
    page = page.replace('<title>', '<title>最后一轮完成裁决 · ', 1)
    page = page.replace('<section class="chapter"',
                        '<section data-evidence-era="historical-through-V6" class="chapter"')
    page = re.sub(r'(<section[^>]*data-evidence-era="historical-through-V6"[^>]*>)',
                  r'\1<p class="note">历史证据：截至V6；其中20风暴在本轮开始前已暴露。</p>', page)
    chapter = chapter_path.read_text(encoding='utf-8')
    assert 'id="conclusion"' in chapter
    page, count = re.subn(r'<section[^>]*id="conclusion"[^>]*>.*?</section>',
                          lambda _: chapter, page, count=1, flags=re.S)
    assert count == 1, 'Historical conclusion block not found'
    banner = ('<div class="callout warm" role="note"><strong>最后一轮已完成：</strong>'
              + html.escape(result['conclusion'])
              + ' <a href="#conclusion">查看本轮实验、独立确认与唯一最终裁决 →</a></div>')
    page = page.replace('<main>', '<main>'+banner, 1)
    page = page.replace('最终保留一个问题、一套完整方案和清晰的下一步', '最后一轮：实验结果与最终裁决')
    page = page.replace('最后4分钟讲消融和下一步集中假设', '最后4分钟讲本轮完整对照与最终裁决')
    page = re.sub(r'<div class="footer">.*?</div>',
        '<div class="footer">最后一轮已完成；前文保留截至V6的历史证据，新实验以第10节为准。'
        '<br>本轮结果与文件散列：FINAL_RESULT.json / FINAL_EVIDENCE_INDEX.json。</div>',
        page, count=1, flags=re.S)
    assert '测量算子约束下的跨尺度组织学习（尚未运行）' not in page
    destination = OUT/'研究全景与最后一轮裁决.html'
    destination.write_text(page, encoding='utf-8')
    (OUT/'FINAL_RESULT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    sources = [original, result_path, chapter_path, Path(__file__).resolve()]
    index = {'status': 'COMPLETE_ADJUDICATION_REPORT',
             'built_utc': datetime.now(timezone.utc).isoformat(),
             'html_sha256': sha(destination),
             'sources': [{'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sources],
             'historical_files_overwritten': False}
    (OUT/'FINAL_EVIDENCE_INDEX.json').write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'html': str(destination), 'bytes': destination.stat().st_size}, ensure_ascii=False))

if __name__ == '__main__':
    main()
