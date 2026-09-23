"""Verify a single-file export without running a browser or a server."""
import base64
import hashlib
import io
import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
import subprocess
import tempfile

from PIL import Image
from .common import ROOT, save_json


class Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.external = []
        self.scripts = []
        self.in_script = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        if tag == 'a' and attrs.get('href', '').startswith('#'):
            self.links.append(attrs['href'][1:])
        if tag == 'script':
            if attrs.get('src'):
                self.external.append(attrs['src'])
            self.in_script = True
            self.scripts.append('')
        if tag == 'link' and attrs.get('rel') == 'stylesheet':
            self.external.append(attrs.get('href'))

    def handle_endtag(self, tag):
        if tag == 'script':
            self.in_script = False

    def handle_data(self, data):
        if self.in_script:
            self.scripts[-1] += data


def main():
    output = ROOT / 'exports/云迹_完整离线版_v2.html'
    source = ROOT / 'runs/pre_reconstruction/dashboard'
    doc = Document()
    doc.feed(output.read_text(encoding='utf-8'))
    assert not doc.external, doc.external
    assert not [key for key, count in Counter(doc.ids).items() if count > 1]
    assert not set(doc.links) - set(doc.ids)
    assert len(doc.scripts) == 3
    decoder = json.JSONDecoder()
    data = decoder.raw_decode(doc.scripts[0].split('window.RESEARCH_DATA=', 1)[1])[0]
    frames = decoder.raw_decode(doc.scripts[0].split('const embeddedFrames=', 1)[1])[0]
    raw = (source / 'data.js').read_text(encoding='utf-8')
    original = json.loads(raw[len('window.RESEARCH_DATA='):-1])
    for key, encoded in frames.items():
        contents = base64.b64decode(encoded.split(',', 1)[1], validate=True)
        assert hashlib.sha256(contents).hexdigest() == key
        with Image.open(io.BytesIO(contents)) as image:
            image.load()
            assert image.size == (640, 640) and image.format == 'JPEG'
    frame_count = 0
    for case, old in zip(data['cases'], original['cases'], strict=True):
        assert len(case['frames']) == len(old['frames']) == 7
        for key, path in zip(case['frames'], old['frames'], strict=True):
            assert key == hashlib.sha256((source / path).read_bytes()).hexdigest()
            assert key in frames
            frame_count += 1
        case['frames'] = old['frames']
    assert data == original, 'Export changed research data'
    with tempfile.TemporaryDirectory(prefix='cloud-static-audit-') as directory:
        for i, script in enumerate(doc.scripts):
            path = Path(directory) / f'script{i}.js'
            path.write_text(script, encoding='utf-8')
            subprocess.run(['node', '--check', str(path)], check=True, capture_output=True)
    regression = subprocess.run(['node', str(ROOT / 'baseline/dashboard/test-frames.cjs')], check=True, capture_output=True, text=True)
    report = dict(passed=True, html_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                  samples=len(data['cases']), verified_frame_references=frame_count,
                  decoded_unique_jpegs=len(frames), all_dimensions='640x640',
                  research_payload_unchanged=True, external_runtime_dependencies=[],
                  duplicate_ids=[], broken_internal_links=[], script_syntax_checks=3,
                  loader_regressions=json.loads(regression.stdout),
                  direct_file_browser_test=False,
                  limitation='Browser tool disallows file URLs; structural and byte verification only for the single-file export.')
    save_json(ROOT / 'exports/offline_v2_verification.json', report)
    print(json.dumps(report, ensure_ascii=True))


if __name__ == '__main__':
    main()
