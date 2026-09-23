"""Export the verified dashboard, frames and notes as one offline HTML file."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
from html import escape
from html.parser import HTMLParser
import json
import mimetypes
from pathlib import Path
import re

from .common import ROOT, save_json


def safe_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')


def markdown_document(path, document_ids, attachments):
    """Render the small Markdown subset used by our local research notes."""
    def inline(value):
        parts=[];start=0
        for match in re.finditer(r'\[([^\]]+)\]\(([^)]+)\)|`([^`]+)`|\*\*([^*]+)\*\*', value):
            parts.append(escape(value[start:match.start()]))
            label,href,code,bold=match.groups()
            if code is not None:parts.append('<code>'+escape(code)+'</code>')
            elif bold is not None:parts.append('<strong>'+escape(bold)+'</strong>')
            elif href.startswith(('https://','http://')):
                parts.append(f'<a href="{escape(href,quote=True)}" target="_blank" rel="noopener">{escape(label)}</a>')
            else:
                dest=(path.parent/href).resolve()
                if dest in document_ids:
                    parts.append(f'<a href="#{document_ids[dest]}">{escape(label)}</a>')
                elif dest.name=='index.html':parts.append(f'<a href="#top">{escape(label)}</a>')
                elif dest.is_file() and dest.is_relative_to(ROOT):
                    mime=mimetypes.guess_type(dest.name)[0] or 'application/octet-stream'
                    data=dest.read_bytes();encoded=base64.b64encode(data).decode('ascii')
                    attachments[str(dest.relative_to(ROOT))]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
                    parts.append(f'<a download="{escape(dest.name,quote=True)}" href="data:{mime};base64,{encoded}">{escape(label)} ↓</a>')
                else:parts.append(escape(label)+f' <small>（项目内文件：{escape(href)}）</small>')
            start=match.end()
        parts.append(escape(value[start:]));return ''.join(parts)

    lines=path.read_text(encoding='utf-8').splitlines();output=[];i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line:i+=1;continue
        if line.startswith('```'):
            block=[];i+=1
            while i<len(lines) and not lines[i].strip().startswith('```'):block.append(lines[i]);i+=1
            output.append('<pre><code>'+escape('\n'.join(block))+'</code></pre>');i+=1;continue
        heading=re.match(r'^(#{1,6})\s+(.+)',line)
        if heading:
            level=min(6,len(heading[1])+1)
            output.append(f'<h{level}>{inline(heading[2])}</h{level}>');i+=1;continue
        if line.startswith('|') and i+1<len(lines) and re.match(r'^\|[\s:|\-]+\|$',lines[i+1].strip()):
            header=[x.strip() for x in line.strip('|').split('|')];i+=2;rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                rows.append([x.strip() for x in lines[i].strip().strip('|').split('|')]);i+=1
            output.append('<div class="offline-table"><table><thead><tr>'+''.join('<th>'+inline(x)+'</th>' for x in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+inline(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>');continue
        bullet=re.match(r'^(?:[-*]|\d+\.)\s+(.+)',line)
        if bullet:
            ordered=bool(re.match(r'^\d+\.',line));tag='ol' if ordered else 'ul';items=[]
            while i<len(lines):
                item=re.match(r'^(?:[-*]|\d+\.)\s+(.+)',lines[i].strip())
                if not item:break
                items.append('<li>'+inline(item[1])+'</li>');i+=1
            output.append(f'<{tag}>'+''.join(items)+f'</{tag}>');continue
        paragraph=[line];i+=1
        while i<len(lines) and lines[i].strip() and not re.match(r'^(#|\||```|[-*]\s|\d+\.\s)',lines[i].strip()):
            paragraph.append(lines[i].strip());i+=1
        output.append('<p>'+inline(' '.join(paragraph))+'</p>')
    return '\n'.join(output)


class Dependencies(HTMLParser):
    def __init__(self):super().__init__();self.external=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag in ('script','img','iframe','source') and attrs.get('src','').startswith(('http','/','assets')):
            self.external.append((tag,attrs['src']))
        if tag=='link' and attrs.get('rel')=='stylesheet':self.external.append((tag,attrs.get('href')))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='exports/云迹_完整离线版.html')
    args=parser.parse_args()
    source=ROOT/'runs/pre_reconstruction/dashboard';research=source.parent
    raw=(source/'data.js').read_text(encoding='utf-8')
    assert raw.startswith('window.RESEARCH_DATA=') and raw.endswith(';')
    data=json.loads(raw[len('window.RESEARCH_DATA='):-1])
    frames={};frame_count=0;original_bytes=0
    for case in data['cases']:
        ids=[]
        for relative in case['frames']:
            path=(source/relative).resolve()
            if not path.is_relative_to(source):raise ValueError('Frame path escaped dashboard')
            contents=path.read_bytes();key=hashlib.sha256(contents).hexdigest()
            if key not in frames:
                frames[key]='data:image/jpeg;base64,'+base64.b64encode(contents).decode('ascii')
                original_bytes+=len(contents)
            ids.append(key);frame_count+=1
        case['frames']=ids
    documents=[('project-guide',research/'PROJECT_GUIDE.md'),('offline-plan',research/'PLAN.md'),
               ('offline-report',research/'README.md'),('offline-interface',research/'ARTIFACTS.md'),
               ('offline-setup',ROOT/'SAM31_SETUP.md'),('offline-teacher',ROOT/'runs/teacher_comparison/README.md')]
    ids={path.resolve():name for name,path in documents};attachments={};notes=[]
    for name,path in documents:
        content=markdown_document(path,ids,attachments)
        if name=='project-guide':notes.append(f'<details id="{name}" class="offline-document card"><summary>完整项目方案讲解（展开阅读）</summary>{content}</details>')
        else:
            label=path.read_text(encoding='utf-8').splitlines()[0].lstrip('# ')
            notes.append(f'<details id="{name}" class="offline-document card"><summary>{escape(label)}</summary>{content}</details>')
    html=(source/'index.html').read_text(encoding='utf-8')
    css=(source/'style.css').read_text(encoding='utf-8')+'''
.offline-document{margin:28px 0;padding:32px 40px;line-height:1.95}
.offline-document p,.offline-document li{font-size:14px;color:#40565c;max-width:1050px}
.offline-document h2{margin-bottom:22px}.offline-document h3{font-size:20px;margin:32px 0 12px}
.offline-document a{color:#287b80;text-decoration:underline;text-underline-offset:3px}
.offline-document code{overflow-wrap:anywhere;font-family:Consolas,monospace;font-size:12px}
.offline-document pre{padding:18px;background:#eaf0eb;white-space:pre-wrap;overflow-wrap:anywhere;border-radius:8px}
.offline-document summary{cursor:pointer;font-size:17px;font-weight:600}.offline-table{overflow-x:auto}
.offline-document td,.offline-document th{text-align:left;font-size:12px;vertical-align:top}
@media(max-width:760px){.offline-document{padding:20px}.offline-document p{font-size:13px}nav{gap:9px}}
'''
    html=re.sub(r'<link rel="stylesheet" href="style\.css(?:\?[^\"]*)?">',lambda _: '<style>'+css+'</style>',html)
    html=html.replace('本地实验档案','单文件离线档案')
    html=html.replace('</nav>','<a href="#project-guide">方案讲解</a></nav>')
    html=html.replace('href="PLAN.md"','href="#offline-plan"').replace('href="README.md"','href="#offline-report"')
    html=html.replace('<footer>',''.join(notes)+'<footer>',1)
    data_script='window.RESEARCH_DATA='+safe_json(data)+';\nconst embeddedFrames='+safe_json(frames)+';\n'
    data_script+=(ROOT/'baseline/dashboard/offline-assets.js').read_text(encoding='utf-8')
    data_script+='\nconst offlineFrameStore=new EmbeddedFrameStore(embeddedFrames);window.resolveResearchFrame=key=>offlineFrameStore.resolve(key);window.addEventListener("pagehide",()=>offlineFrameStore.clear());'
    html=re.sub(r'<script src="data\.js(?:\?[^\"]*)?"></script>',lambda _: '<script>'+data_script+'</script>',html)
    frame_script=(source/'frames.js').read_text(encoding='utf-8')
    html=re.sub(r'<script src="frames\.js(?:\?[^\"]*)?"></script>',lambda _: '<script>'+frame_script+'</script>',html)
    app=(source/'app.js').read_text(encoding='utf-8')
    assert '</script' not in app.lower()
    app+='''
function revealOfflineDocument(){const id=decodeURIComponent(location.hash.slice(1));const el=document.getElementById(id);if(el?.tagName==='DETAILS')el.open=true;}
window.addEventListener('hashchange',revealOfflineDocument);revealOfflineDocument();
'''
    html=re.sub(r'<script src="app\.js(?:\?[^\"]*)?"></script>',lambda _: '<script>'+app+'</script>',html)
    check=Dependencies();check.feed(html)
    if check.external:raise AssertionError(check.external)
    assert 'src="data.js"' not in html and 'src="app.js"' not in html
    out=ROOT/args.output;out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(html,encoding='utf-8')
    result=dict(exported_at_utc=datetime.now(timezone.utc).isoformat(),output=str(out.relative_to(ROOT)),
                html_bytes=out.stat().st_size,html_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                samples=len(data['cases']),frame_references=frame_count,unique_embedded_jpegs=len(frames),
                unique_jpeg_bytes=original_bytes,images_reencoded=False,external_runtime_dependencies=[],
                source_build=json.loads((source/'build_manifest.json').read_text(encoding='utf-8')),
                embedded_documents=[str(p.relative_to(ROOT)) for _,p in documents],embedded_evidence=attachments)
    save_json(out.with_suffix('.manifest.json'),result)
    print({k:v for k,v in result.items() if k not in ('embedded_evidence','source_build')},flush=True)


if __name__=='__main__':main()
