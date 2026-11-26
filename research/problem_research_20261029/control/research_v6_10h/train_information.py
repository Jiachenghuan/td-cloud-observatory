"""Information controls with identical input dimensionality and model capacity."""
import argparse,sys
import train_profile as p
base=p.base;original=base.data

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--ablation',choices=['spectral_duplicate','current_repeat'],required=True);a,rest=ap.parse_known_args()
 def controlled(mode,test=False):
  assert not test
  s,d=original('wv_time',False);x=s['X'].copy()
  for stat in range(4):
   offset=stat*20
   if a.ablation=='spectral_duplicate':
    # Substitute the already available B08-B13 difference for B08-B10.
    # Keep all validity masks fixed, and preserve width/parameter count.
    x[:,offset+12:offset+15]=x[:,[offset+1,offset+5,offset+9]]
   else:
    current=[offset+j for j in [8,9,10,11,14,17]]
    for past in [[0,1,2,3,12,15],[4,5,6,7,13,16]]:x[:,[offset+j for j in past]]=x[:,current]
  s['X']=x;return s,d
 base.data=controlled;sys.argv=[sys.argv[0],'--mode','wv_time_'+a.ablation,'--naux','7',*rest];p.main()

if __name__=='__main__':main()
