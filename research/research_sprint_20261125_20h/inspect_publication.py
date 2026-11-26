"""Render and inspect the final manuscript; visual page review remains explicit."""
from pathlib import Path
import hashlib,json
import pypdfium2 as pdfium
import pdfplumber
from pypdf import PdfReader
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'output/research_sprint_20261125_20h'
def main():
    path=OUT/'Research_Manuscript.pdf';reader=PdfReader(path);text='\n'.join(p.extract_text() or '' for p in reader.pages)
    assert 'LAYOUT PREVIEW' not in text and 'INCOMPLETE LAYOUT PROOF' not in text
    assert '\ufffd' not in text,'Replacement character in extracted text'
    render=HERE/'artifact_qa/final_manuscript';render.mkdir(parents=True,exist_ok=True);pdf=pdfium.PdfDocument(str(path))
    pages=[]
    with pdfplumber.open(path) as parsed:
        for i,page in enumerate(parsed.pages):
            bad=[c for c in page.chars if c['x0'] < -1 or c['x1']>page.width+1 or c['top'] < -1 or c['bottom']>page.height+1]
            if bad:raise ValueError('Text outside page '+str(i+1))
            fonts=sorted({c['fontname'] for c in page.chars});image=render/f'page_{i+1:02d}.png';pdf[i].render(scale=1.45).to_pil().save(image)
            pages.append(dict(page=i+1,width=page.width,height=page.height,characters=len(page.chars),fonts=fonts,rendered_file=str(image.relative_to(ROOT))))
    result=dict(status='PASS_PROGRAMMATIC_PDF_CHECKS_AWAITING_VISUAL_REVIEW',pages=len(pages),words=len(text.split()),pdf_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),text_outside_page=False,replacement_characters=False,preview_labels_in_final=False,page_records=pages)
    (OUT/'PDF_QA.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps({k:v for k,v in result.items() if k!='page_records'},indent=2))
if __name__=='__main__':main()
