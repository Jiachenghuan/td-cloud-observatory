"""CPU-only single owner for the predeclared spatial/J trigger decision."""
from pathlib import Path
from datetime import datetime, timezone
import json, os, time, traceback
from analyze_spatial_exploration import decide
from evaluation_core import sha

HERE=Path(__file__).resolve().parent;EX=HERE.parent/'execution';TEACHER=EX/'teacher_spatial_probe'
STATE=HERE/'SPATIAL_DECISION_WATCH.json';OWNERSHIP=HERE/'SPATIAL_DECISION_WATCH.owner'
DEADLINE=datetime.fromisoformat('2026-11-26T03:03:35+00:00')

def read_if_complete(path):
    if not path.exists():return None
    try:return json.loads(path.read_text(encoding='utf8'))
    except json.JSONDecodeError:return None

def state(status,**kwargs):
    out=dict(status=status,UTC=datetime.now(timezone.utc).isoformat(),process_id=os.getpid(),watcher_sha256=sha(Path(__file__)),
             decision_code_sha256=sha(HERE/'analyze_spatial_exploration.py'),new_confirmation_labels_read=False,**kwargs)
    tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2),encoding='utf8');os.replace(tmp,STATE);print(json.dumps(out),flush=True)

def main():
    fd=os.open(OWNERSHIP,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as stream:stream.write(str(os.getpid()))
    previous=None
    try:
        while datetime.now(timezone.utc)<DEADLINE:
            selection=read_if_complete(HERE/'DEVELOPMENT_SELECTION.json');lock=read_if_complete(TEACHER/'PSEUDO_LOCK.json');result=read_if_complete(TEACHER/'RESULT.json')
            core_ready=selection is not None and selection.get('status')=='FROZEN_ONCE_EXPOSED20_DEVELOPMENT_SELECTION'
            teacher_ready=lock is not None and lock.get('status')=='READY_CROSSFITTED_SPATIAL_RESIDUAL'
            teacher_failed=result is not None and result.get('status') in ['INCOMPLETE_BUDGET_FAILURE','INCOMPLETE_INTEGRITY_FAILURE']
            current=(core_ready,teacher_ready,teacher_failed)
            if current!=previous:
                state('WAITING_FOR_FROZEN_CORE_AND_TERMINAL_TEACHER',core_selection_ready=core_ready,teacher_complete=teacher_ready,teacher_operational_failure=teacher_failed);previous=current
            if core_ready and (teacher_ready or teacher_failed):
                state('VERIFYING_AND_COMPUTING_FIXED_TRIGGER')
                decision=decide(EX,HERE/'SPATIAL_EXPLORATION_DECISION.json')
                state('COMPLETE_DECISION_FROZEN',decision_status=decision['status'],decision_sha256=sha(HERE/'SPATIAL_EXPLORATION_DECISION.json'),trigger_J=decision['trigger_J'],scientific_trigger_evaluated=decision['scientific_trigger_evaluated'])
                return
            time.sleep(20)
        state('STOPPED_AT_SCIENCE_DEADLINE')
    except Exception as exc:
        state('FAILED_REQUIRES_AUDIT_NO_RULE_CHANGE',error=repr(exc),traceback=traceback.format_exc());raise
    finally:OWNERSHIP.unlink(missing_ok=True)

if __name__=='__main__':main()
