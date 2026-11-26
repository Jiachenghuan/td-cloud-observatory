"""Exercise the N>24 Monte Carlo branch using synthetic paired differences."""
from pathlib import Path
import argparse,json,sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
import numpy as np
import replay_project as independent
sys.path.insert(0,str(HERE/'design'))
import evaluation_core as frozen
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    rows=[]
    for n in [31,40]:
        delta=((np.arange(n,dtype=np.int64)*13)%17-8).astype(float)/1000-.00025
        ci=independent.interval(delta);np.testing.assert_allclose(ci,frozen.bootstrap_difference(delta)['CI95'],rtol=0,atol=2e-14)
        values=[]
        for two in [False,True]:
            p=independent.signflip(delta,two);expected=frozen.signflip_p(delta,'two-sided' if two else 'lower')
            assert expected['draws']==1000000;np.testing.assert_allclose(p,expected['p_value'],rtol=0,atol=0);values.append(p)
        rows.append(dict(n=n,CI95=ci.tolist(),one_sided_p=values[0],two_sided_p=values[1]))
    result=dict(status='PASS_SYNTHETIC_MONTE_CARLO_AND_BOOTSTRAP',numpy_version=np.__version__,rows=rows,new_reference_read=False,replay_code_sha256=independent.sha(HERE/'replay_project.py'),frozen_evaluator_sha256=independent.sha(HERE/'design/evaluation_core.py'))
    args.output.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result))
if __name__=='__main__':main()
