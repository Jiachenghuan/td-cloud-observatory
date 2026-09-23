"""Audit whether available training tracks supply omitted cyclone-center supervision."""
from collections import Counter,defaultdict
from .common import ROOT,ART,manifest,save_json,read_json


def label_review():
    from PIL import Image,ImageDraw
    p=read_json(ART/'yolo_multitrack/provenance.json');m=manifest();sm={s['id']:s for s in m['samples']}
    selected=list(dict.fromkeys(r['sample_id'] for r in p['added'] if r['label']==0))[:4]
    sheet=Image.new('RGB',(800,860),'white');draw=ImageDraw.Draw(sheet)
    for i,sid in enumerate(selected):
        im=Image.open(ROOT/sm[sid]['image']).convert('RGB');d=ImageDraw.Draw(im)
        for t in m['targets']:
            if t['sample_id']==sid:d.rectangle(t['box'],outline='lime',width=3)
        for r in p['added']:
            if r['sample_id']==sid:d.rectangle(r['box'],outline='magenta' if r['label']==0 else 'orange',width=3)
        x=(i%2)*400;y=(i//2)*430;sheet.paste(im.resize((400,400)),(x,y+30))
        draw.text((x+5,y+5),sid.split('/')[1][:35],fill='black')
    sheet.save(ART/'yolo_multitrack/label_review.png')


def tracks_by_time():
    tracks=defaultdict(list);storm=None
    for line in (ROOT/'data/RSMC_Best_Track_Data/bst_all.txt').read_text().splitlines():
        f=line.split()
        if not f:continue
        if f[0]=='66666':storm=f[1].zfill(4);continue
        if storm and len(f)>=6:
            yy=int(f[0][:2]);date=str(2000+yy if yy<50 else 1900+yy)+f[0][2:]
            tracks[date].append(dict(storm='NWP'+storm,grade=int(f[2]),lat=int(f[3])/10,lon=int(f[4])/10))
    return tracks


def main():
    m=manifest();tracks=tracks_by_time();gt=defaultdict(list);grades=Counter();extra=Counter();records=[]
    for t in m['targets']:
        if t['split']=='train':gt[t['sample_id']].append(t)
    for sid,ts in gt.items():
        current=tracks[ts[0]['time']];known={t['storm_id'] for t in ts}
        for r in current:
            if r['storm'] in known:grades[r['grade']]+=1
            elif r['grade'] in [2,3,4,5] and 108.5<=r['lon']<=178.5 and -14.5<=r['lat']<=55.5:
                extra[r['grade']]+=1;records.append(dict(sample_id=sid,**r))
    result=dict(target_grades=dict(grades),extra_train_track_centers_by_grade=dict(extra),records=records,
        note='Training-only audit. Additional centers are not added to val/test annotations or used at inference.')
    save_json(ART/'detection_research/track_supervision_audit.json',result)
    print({k:v for k,v in result.items() if k!='records'})


if __name__=='__main__':main()
