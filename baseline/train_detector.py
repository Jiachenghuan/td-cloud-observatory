import argparse
import os
import time
import torch
from .common import ROOT, ART, save_json, seed_all
os.environ['YOLO_CONFIG_DIR'] = str(ROOT/'.cache/ultralytics')
os.environ['YOLO_OFFLINE'] = 'true'
from ultralytics import YOLO, settings
settings.update({'sync': False})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--name', default='yolo26n_baseline')
    ap.add_argument('--model', default='weights/yolo26n.pt')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume', default=None)
    args = ap.parse_args()
    seed_all(args.seed)
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    model = YOLO(args.resume or args.model)
    start = time.time()
    result = model.train(data=str(ART/'yolo/dataset.yaml'), epochs=args.epochs, imgsz=640, batch=args.batch,
        device=0, workers=0, amp=True, optimizer='AdamW', lr0=.0003, lrf=.1, weight_decay=.0005,
        nbs=16, warmup_epochs=2, patience=10, seed=args.seed, deterministic=True,
        hsv_h=0., hsv_s=0., hsv_v=.05, degrees=0., translate=.05, scale=.15,
        fliplr=0., flipud=0., mosaic=0., mixup=0., copy_paste=0., erasing=0.,
        project=str(ROOT/'runs/detection'), name=args.name, exist_ok=False, plots=True,
        save=True, save_period=5, resume=bool(args.resume))
    save_json(model.trainer.save_dir/'resource_usage.json', dict(seconds=time.time()-start,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda, metrics=result.results_dict if result else {}))


if __name__ == '__main__':
    main()
