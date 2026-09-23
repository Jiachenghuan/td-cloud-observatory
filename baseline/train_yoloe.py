"""Box-only YOLOE-26s fine-tuning with the official prompt-embedding trainer."""
import argparse
from contextlib import chdir
import os
import time
import torch
from .common import ROOT, ART, read_json, save_json, seed_all

os.environ['YOLO_CONFIG_DIR']=str(ROOT/'.cache/ultralytics')
os.environ['YOLO_OFFLINE']='true'
from ultralytics import YOLOE, settings
from ultralytics.models.yolo.yoloe import YOLOEPETrainer
settings.update({'sync':False})


class LocalYOLOEPETrainer(YOLOEPETrainer):
    def get_model(self,*args,**kwargs):
        # MobileCLIP's official loader looks for its TorchScript file in the current directory.
        with chdir(ROOT/'weights/yoloe'):
            return super().get_model(*args,**kwargs)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--name',default='yoloe26s_baseline')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--fraction',type=float,default=1.)
    args=ap.parse_args();seed_all(args.seed)
    assert not (ROOT/'runs/detection'/args.name).exists(),'Refusing to overwrite existing experiment'
    data=read_json(ART/'yolo/dataset.yaml');data['names']={'0':'tropical depression'}
    yaml=ART/'yoloe/dataset.yaml';save_json(yaml,data)
    model=YOLOE('yoloe-26s.yaml',task='detect').load(str(ROOT/'weights/yoloe/yoloe-26s-seg.pt'))
    def audit(trainer):
        m=trainer.model;head=m.model[-1]
        assert head.nc==1 and head.is_fused and not hasattr(head,'savpe')
        save_json(trainer.save_dir/'model_audit.json',dict(task=trainer.args.task,
            parameters=sum(p.numel() for p in m.parameters()),
            trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),
            classes=m.names,text_prompt='tropical depression',prompt_fused=True,
            trainer='official YOLOEPETrainer; local asset directory override only',
            supervision='original detection bounding boxes; no segmentation masks or synthetic masks'))
    model.add_callback('on_train_start',audit)
    start=time.time();torch.cuda.reset_peak_memory_stats()
    result=model.train(trainer=LocalYOLOEPETrainer,data=str(yaml),epochs=args.epochs,imgsz=640,batch=args.batch,
        device=0,workers=0,amp=True,optimizer='AdamW',lr0=.0003,lrf=.1,weight_decay=.0005,
        nbs=16,warmup_epochs=2,patience=10,seed=args.seed,deterministic=True,
        hsv_h=0.,hsv_s=0.,hsv_v=.05,degrees=0.,translate=.05,scale=.15,
        fliplr=0.,flipud=0.,mosaic=0.,mixup=0.,copy_paste=0.,erasing=0.,fraction=args.fraction,
        project=str(ROOT/'runs/detection'),name=args.name,exist_ok=False,plots=True,save=True,save_period=5)
    save_json(model.trainer.save_dir/'resource_usage.json',dict(seconds=time.time()-start,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
        metrics=result.results_dict if result else {}))


if __name__=='__main__':main()
