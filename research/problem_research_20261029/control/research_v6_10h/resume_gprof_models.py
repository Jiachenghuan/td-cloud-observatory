from pathlib import Path
import sys,json,time,subprocess
HERE=Path(__file__).resolve().parent;logs=HERE/'gprof_logs'
record=dict(status='EARLY_STOPPED_OPTIMIZATION_COLLAPSE_NOT_A_COMPLETED_COMPARISON',reason='MSE fold0 training loss rose from0.152 at epoch20 to1.593616 at epoch30 and remained essentially constant through repeated subsequent epochs. Stop this failed optimization, preserve all partial checkpoints/logs, rerun same protocol with learning rate0.0003 instead0.001.',criterion='Training loss failure, not held-out test performance',original_log='run1.log',original_output='gprof_v1/wv_time_mse_s2026110601',repair=['--loss','mse','--lr','0.0003'],created_unix=time.time(),fresh_external_labels_read=False)
if not (logs/'OPTIMIZATION_REPAIR.json').exists():(logs/'OPTIMIZATION_REPAIR.json').write_text(json.dumps(record,indent=2))
assert (logs/'COMPLETE_0.json').exists();marker=logs/'COMPLETE_1.json'
if not marker.exists():
 with (logs/'run1_repair.log').open('w',encoding='utf8') as f:r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'train_gprof.py'),'--loss','mse','--lr','0.0003'],stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError('Repaired GPROF MSE training failed')
 marker.write_text(json.dumps(dict(job=record['repair'],status='COMPLETE_AFTER_DOCUMENTED_LR_REPAIR',finished_unix=time.time())));print('GPROF_REPAIR_COMPLETE',flush=True)
