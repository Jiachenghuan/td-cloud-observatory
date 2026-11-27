"""Build the public project page from the frozen Chinese report."""
from pathlib import Path
import hashlib
import json
import re
import shutil
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs/research_20261126'
DEST = ROOT / 'site'


def build():
    DEST.mkdir(exist_ok=True)
    html = (SOURCE / '统一项目研究报告.html').read_text(encoding='utf-8')
    html = html.replace('<title>从候选定位到降水组织 · 项目研究报告</title>',
                        '<title>从候选定位到降水组织 · 项目主页</title>\n'
                        '<meta name="description" content="弱热带气旋监测研究：微波监督改善红外降水组成估计。在线查看实验结果、38个风暴的交互曲线和正式提交报告。">')
    html = re.sub(r'<a\b[^>]*href="(?:IEEE_LaTeX_Source.zip|latex/README.txt)"[^>]*>.*?</a>', '', html, flags=re.S)
    primary = '<a class="button" href="IEEE_Research_Paper_Combined.pdf" target="_blank" rel="noopener">正式提交报告（合并 PDF · 13 页）</a>'
    html = html.replace('<div class="files">', '<div class="files">' + primary)
    html = html.replace('<a class="button" href="IEEE_Research_Paper.pdf">', '<a class="button secondary" href="IEEE_Research_Paper.pdf" target="_blank" rel="noopener">')
    html = html.replace('href="IEEE_Supplement.pdf"', 'href="IEEE_Supplement.pdf" target="_blank" rel="noopener"')
    old = '<p><a href="../research_sprint_20261125_20h/完整研究Project.zip">完整可运行研究项目</a>继续保留模型、数据和推理入口。当前修订调整论文表达与可视化，实验结果和模型选择保持原冻结版本。作者信息与目标期刊尚待确定。</p>'
    new = '<p>正式提交报告将 8 页正文与 5 页补充材料合并，点击上方按钮可直接在线阅读。也可<a href="IEEE_Research_Paper_Combined.pdf" download>下载合并 PDF</a>，或分别阅读正文和补充材料。</p><p>本页保留冻结实验结果与全部风暴交互曲线。作者信息与目标期刊尚待确定。</p>'
    assert old in html
    html = html.replace(old, new)
    html = html.replace('统计及图表来源见源码包 evidence/SOURCES.json。', '统计及图表依据 2026-11-26 冻结研究结果。')
    assert 'LaTeX' not in html and 'latex/' not in html
    (DEST / 'index.html').write_text(html, encoding='utf-8')
    files = ['IEEE_Research_Paper_Combined.pdf', 'IEEE_Research_Paper.pdf', 'IEEE_Supplement.pdf']
    for filename in files:
        shutil.copyfile(SOURCE / filename, DEST / filename)
    (DEST / '.nojekyll').write_text('', encoding='utf-8')
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []
        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in ('src', 'href'):
                    self.links.append(value)
    parser = Links()
    parser.feed(html)
    local_links = [p for p in parser.links if not p.startswith(('data:', '#', 'https://', 'http://'))]
    for link in local_links:
        assert (DEST / link).is_file(), link
    profiles = json.loads(re.search(r'<script id="radial-data" type="application/json">(.*?)</script>', html, re.S).group(1))
    assert len(profiles['storms']) == 38
    manifest = {'html': 'index.html', 'storms': 38, 'local_links_verified': local_links,
                'files': {f: {'bytes': (DEST/f).stat().st_size, 'sha256': hashlib.sha256((DEST/f).read_bytes()).hexdigest()} for f in ['index.html', *files]},
                'publication_scope': 'Only the public HTML page and three PDF reports. No LaTeX sources, model weights, data archives or credentials.'}
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    build()
