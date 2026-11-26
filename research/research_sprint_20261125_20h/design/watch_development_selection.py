"""Wait for complete exposed-development predictions, then select exactly once.

CPU-only event watcher; no reference unseal, inference or training.
"""
from pathlib import Path
from datetime import datetime, timezone
import json, os, time, traceback
from select_development import POLICIES, SEEDS, run
from evaluation_core import sha

HERE=Path(__file__).resolve().parent;EX=HERE.parent/'execution'
STATE=HERE/'DEVELOPMENT_SELECTION_WATCH.json';OWNERSHIP=HERE/'DEVELOPMENT_SELECTION_WATCH.owner'
DEADLINE=datetime.fromisoformat('2026-11-26T03:03:35+00:00')

def state(status,**kwargs):
    value=dict(status=status,UTC=datetime.now(timezone.utc).isoformat(),process_id=os.getpid(),expected_predictions=27,
               selection_script_sha256=sha(HERE/'select_development.py'),watcher_sha256=sha(Path(__file__)),new_confirmation_labels_read=False,**kwargs)
    temporary=STATE.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2),encoding='utf8');os.replace(temporary,STATE)
    print(json.dumps(value),flush=True)

def main():
    fd=os.open(OWNERSHIP,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as stream:stream.write(str(os.getpid()))
    previous=-1
    try:
        while datetime.now(timezone.utc)<DEADLINE:
            ready=0
            for config,epoch in POLICIES:
                for seed in SEEDS:
                    path=EX/'development_predictions'/config/f'seed{seed}'/f'PRED_epoch{epoch}.npz'
                    receipt=path.with_suffix('.json')
                    if not path.exists() or not receipt.exists():continue
                    try:record=json.loads(receipt.read_text(encoding='utf8'))
                    except json.JSONDecodeError:continue
                    if record.get('status')=='COMPLETE' and (record.get('config'),record.get('seed'),record.get('epoch'))==(config,seed,epoch):ready+=1
            if ready!=previous:state('WAITING_FOR_COMPLETE_27',complete_predictions=ready);previous=ready
            if ready==27:
                state('VERIFYING_COMPLETE_MATRIX',complete_predictions=27)
                result=run(EX,HERE/'DEVELOPMENT_SELECTION.json')
                state('COMPLETE_SELECTION_FROZEN',complete_predictions=27,selection_sha256=sha(HERE/'DEVELOPMENT_SELECTION.json'),baseline=result['baseline'],candidate=result['candidate'],development_guard_passed=result['development_guard_passed'])
                return
            time.sleep(20)
        state('STOPPED_AT_SCIENCE_DEADLINE',complete_predictions=previous)
    except Exception as exc:
        state('FAILED_REQUIRES_AUDIT_NO_RESELECTION',error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        OWNERSHIP.unlink(missing_ok=True)

if __name__=='__main__':main()
