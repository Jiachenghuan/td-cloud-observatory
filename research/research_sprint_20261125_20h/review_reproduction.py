"""Review actual functional training replay without asserting numerical equivalence."""
from pathlib import Path
import hashlib,json,sys
sys.dont_write_bytecode=True
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];EX=HERE/'execution';REPRO=ROOT/'reproductions/sprint_student_validation'
torch.set_num_threads(2)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    receipt=read(EX/'REPRODUCTION_STUDENT_VALIDATION.json');plan=read(REPRO/'REPRODUCTION_PLAN.json')
    assert receipt['status']=='COMPLETE_DELIVERY_REPRODUCTION_VALIDATION' and not receipt['all_parameters_bitwise_equal']
    assert receipt['adapter_sha256']==plan['adapter_sha256']==sha(HERE/'reproduce_training.py')
    assert plan['models']==[dict(config='I',seed=2026111201,epochs=40)] and not plan['scientific_changes']
    assert sha(REPRO/'REPRODUCTION_COMPLETE.json')==receipt['reproduction_complete_sha256']
    for entry in plan['input_files']:
        path=ROOT/entry['path'];assert path.stat().st_size==entry['bytes'] and sha(path)==entry['sha256']
    for relative in ['STUDENT_LOCK.json','STUDENT_LOCK_v2.json','checkpoints/B0_seed2026111201_epoch160.pt','teacher/PSEUDO.npz','teacher/PSEUDO_LOCK.json','teacher_ir/OOF_PROB.npz']:
        assert sha(EX/relative)==sha(REPRO/'execution'/relative)
    original=EX/'models/I/seed2026111201';reproduced=REPRO/'execution/models/I/seed2026111201'
    assert read(original/'PLAN.json')==read(reproduced/'PLAN.json')
    a=read(original/'TRAJECTORY.json');b=read(reproduced/'TRAJECTORY.json')
    assert [r['epoch'] for r in a]==[r['epoch'] for r in b]==list(range(1,41))
    assert [r['lr'] for r in a]==[r['lr'] for r in b]
    comparisons=[]
    for item in receipt['comparisons']:
        epoch=item['epoch'];first=original/f'MODEL_epoch{epoch}.pt';second=reproduced/f'MODEL_epoch{epoch}.pt'
        assert sha(first)==item['original_checkpoint_sha256'] and sha(second)==item['reproduced_checkpoint_sha256']
        left=torch.load(first,map_location='cpu',weights_only=True)['model'];right=torch.load(second,map_location='cpu',weights_only=True)['model']
        assert set(left)==set(right)
        delta=max(float((left[k].double()-right[k].double()).abs().max()) for k in left)
        assert delta==item['max_parameter_abs_difference']
        check=item['old_development_input_only_prediction_comparison']
        assert check['indices']==[0,17,34] and check['D4_transforms']==8 and not check['labels_read'] and not check['new_confirmation_used']
        assert check['bank_ready_sha256']==sha(EX/'development_bank/READY.json')
        comparisons.append(dict(epoch=epoch,max_parameter_abs_difference=delta,prediction_comparison=check))
    del left,right
    trainer=EX/'train_student_v2.py';source=trainer.read_text(encoding='utf8')
    assert 'torch.use_deterministic_algorithms' not in source and 'cudnn.deterministic' not in source
    result=dict(status='PASS_REVIEWED_NON_BITWISE_REPRODUCTION',reproduction_receipt_sha256=sha(EX/'REPRODUCTION_STUDENT_VALIDATION.json'),review_code_sha256=sha(Path(__file__)),adapter_sha256=sha(HERE/'reproduce_training.py'),trainer_sha256=sha(trainer),same_frozen_inputs_and_initial_checkpoint=True,same_scientific_training_plan=True,all40_epochs_and_learning_rates_match=True,comparisons=comparisons,first_epoch_loss_difference=b[0]['loss']-a[0]['loss'],maximum_epoch_mean_loss_difference=max(abs(y['loss']-x['loss']) for x,y in zip(a,b)),deterministic_algorithms_explicitly_requested_in_locked_trainer=False,bitwise_reproducibility_claimed=False,numerical_or_performance_equivalence_claimed=False,posthoc_tolerance_pass_claimed=False,new_confirmation_used=False,original_models_predictions_selection_unchanged=True,scope='PASS denotes completed functional replay and verified provenance with documented numerical differences, not exact or statistically equivalent retraining. The three old-input probability comparisons do not establish population-level performance equivalence.',cause_assessment='Fixed seeds alone do not ensure deterministic CUDA operations. The retained trainer does not request deterministic algorithms; this is a plausible source, not an experimentally isolated cause of the observed difference.',primary_documentation='https://docs.pytorch.org/docs/2.10/notes/randomness.html')
    output=HERE/'REPRODUCTION_NUMERICAL_REVIEW.json';assert not output.exists();output.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
