"""Independent geometry/track/history audit; never alter source annotations or remove difficult cases."""
import hashlib
import re
from collections import defaultdict
from datetime import datetime,timedelta
import numpy as np
from .common import ROOT, ART, manifest, save_json


def main():
    m=manifest();by_sample=defaultdict(list)
    for t in m['targets']:by_sample[t['sample_id']].append(t)
    pat=re.compile(r'(NWP\d{4})_(.*?)_(\d+)_(\d{10})_13_(-?\d+\.\d+)_(-?\d+\.\d+)')
    tracks={};storm=None
    for line in (ROOT/'data/RSMC_Best_Track_Data/bst_all.txt').read_text().splitlines():
        fields=line.split()
        if not fields:continue
        if fields[0]=='66666':storm=fields[1].zfill(4);continue
        if storm and len(fields)>=6:
            yy=int(fields[0][:2]);date=str(2000+yy if yy<50 else 1900+yy)+fields[0][2:]
            tracks[(storm,date)]=dict(grade=int(fields[2]),lat=int(fields[3])/10,lon=int(fields[4])/10)
    coordinate_issues=[];track_issues=[];timestamps={s:set() for s in ('train','val','test')}
    history_hashes={};cross_split_exact=[];within_split_repeats=0;missing=0
    for i,s in enumerate(m['samples']):
        parts={p[0]:p for p in pat.findall(s['id'])};times={p[3] for p in parts.values()}
        assert len(times)==1
        time=next(iter(times));base=datetime.strptime(time,'%Y%m%d%H')
        for h in range(7):timestamps[s['split']].add((base-timedelta(hours=h)).isoformat())
        for t in by_sample[s['id']]:
            p=parts[t['storm_id']];lat,lon=map(float,p[-2:]);b=t['raw_box']
            expected=np.array([(lon-108.5)*640/70,(55.5-lat)*640/70]);actual=(np.array(b[:2])+b[2:])/2
            err=float(np.max(np.abs(expected-actual)))
            if err>.001:coordinate_issues.append(dict(target=t['id'],error_pixels=err,expected_center=expected.tolist(),raw_box=b,
                explanation='Original x0 clamped to zero while preserving fixed width at western border' if b[0]==0 else 'needs review'))
            track=tracks.get((t['storm_id'][3:],t['time']))
            if track is None:missing+=1
            elif max(abs(track['lat']-lat),abs(track['lon']-lon))>.001:
                track_issues.append(dict(target=t['id'],filename_latlon=[lat,lon],best_track=track))
        a=np.load(ROOT/s['sequence'],mmap_mode='r',allow_pickle=False)
        for h in range(7):
            digest=hashlib.sha256(a[h].tobytes()).hexdigest()
            previous=history_hashes.get(digest)
            if previous:
                if previous['split']!=s['split']:cross_split_exact.append([previous,dict(sample=s['id'],split=s['split'],frame=h)])
                else:within_split_repeats+=1
            else:history_hashes[digest]=dict(sample=s['id'],split=s['split'],frame=h)
        if (i+1)%100==0:print('Audit',i+1,'/',len(m['samples']),flush=True)
    overlap={f'{a}-{b}':len(timestamps[a]&timestamps[b]) for a,b in [('train','val'),('train','test'),('val','test')]}
    shapes=np.array([np.array(t['raw_box'][2:])-t['raw_box'][:2] for t in m['targets']])
    report=dict(manifest=m['fingerprint'],targets=len(m['targets']),coordinate_map='x=(lon-108.5)*640/70; y=(55.5-lat)*640/70',
        bbox_size_median=np.median(shapes,axis=0).tolist(),bbox_size_min=shapes.min(0).tolist(),bbox_size_max=shapes.max(0).tolist(),
        border_coordinate_issues=coordinate_issues,best_track_missing=missing,best_track_coordinate_mismatches=track_issues,
        history_timestamp_overlap=overlap,cross_split_exact_history_duplicates=cross_split_exact,
        within_split_repeated_history_frames=within_split_repeats,
        time_ranges={s:[min(timestamps[s]),max(timestamps[s])] for s in timestamps},
        changes='No raw files changed. No difficult samples removed. Border issues documented; test labels unchanged.',
        limitations='Temporal windows are disjoint across years; exact history hashes checked. This is not a perceptual near-duplicate proof. Metadata/coordinates are used only for label auditing, never inference.')
    save_json(ART/'detection_research/data_reaudit.json',report)
    print({k:v for k,v in report.items() if k not in ['border_coordinate_issues','best_track_coordinate_mismatches','cross_split_exact_history_duplicates']},flush=True)


if __name__=='__main__':main()
