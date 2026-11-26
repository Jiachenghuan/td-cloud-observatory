"""Exact orthogonal separation of rain-area and rain-type-contrast squared error."""
import numpy as np

def evaluate(d,p):
 y=d['Yclasses'];error=p-y;rain_difference=error[:,1:].sum(1);occurrence=rain_difference**2/3;contrast=((error[:,1:]-rain_difference[:,None]/3)**2).sum(1)/4;total=((p-y)**2).mean(1)
 np.testing.assert_allclose(occurrence+contrast,total,atol=2e-8,rtol=2e-6)
 passes=[]
 for pid in np.unique(d['pass_id']):
  take=d['pass_id']==pid;passes.append(dict(pass_id=str(pid),storm=str(d['storm'][take][0]),cell_MSE=float(total[take].mean()),rain_area_component=float(occurrence[take].mean()),rain_type_contrast_component=float(contrast[take].mean())))
 keys=['cell_MSE','rain_area_component','rain_type_contrast_component'];storms=[]
 for st in np.unique(d['storm']):
  rows=[r for r in passes if r['storm']==st];storms.append(dict(storm=str(st),**{k:float(np.mean([r[k] for r in rows])) for k in keys}))
 return dict(macro={k:float(np.mean([r[k] for r in storms])) for k in keys},perstorm=storms,perpass=passes)

def main():
 from pathlib import Path
 import json
 import train_multiscale as b
 HERE=Path(__file__).resolve().parent;result=json.loads((HERE/'fresh_confirmation_v1/RESULT.json').read_text());models={}
 with np.load(HERE/'fresh_confirmation_v1/PREDICTIONS_AND_REFERENCE.npz') as z:
  d={k:z[k].copy() for k in ['Yclasses','storm','pass_id']}
  for name in result['evaluations']:
   models[name]=evaluate(d,z[name]);np.testing.assert_allclose(models[name]['macro']['cell_MSE'],result['evaluations'][name]['composition']['macro']['cell_MSE'],rtol=1e-7)
 b.save(HERE/'fresh_confirmation_v1/ERROR_DECOMPOSITION.json',dict(status='COMPLETE_EXACT_DESCRIPTIVE_DECOMPOSITION',identity='MSE4=(sum_rain_class_errors)^2/3 + sum_c_rain(error_c-sum_rain_class_errors/3)^2/4',interpretation='First component is error along no-rain versus totalrain-area contrast. Second is within-rain-class centeredcontrast error; it stilldepends on totalrain fraction and is not pureconditionaltype accuracy. Report alongside separatelycomputed rain-conditionalMSE.',models=models));print('ERROR_DECOMPOSITION_COMPLETE',flush=True)

if __name__=='__main__':main()
