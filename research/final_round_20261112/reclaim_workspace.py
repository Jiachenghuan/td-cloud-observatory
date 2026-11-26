"""Reclaim space in inactive project directories and record verified savings."""
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
receipt = here / 'SPACE_CLEANUP_20261118.json'
if receipt.exists():
    raise SystemExit('Cleanup already has a receipt')
get_size = ctypes.WinDLL('kernel32', use_last_error=True).GetCompressedFileSizeW
get_size.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
get_size.restype = wintypes.DWORD


def allocated(p):
    high = wintypes.DWORD()
    ctypes.set_last_error(0)
    low = get_size(str(p), ctypes.byref(high))
    if low == 0xffffffff and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32) + low


def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


report = dict(start=datetime.now(timezone.utc).isoformat(), before_C=shutil.disk_usage(root).free,
              compressed=[], removed_bytecode_count=0, removed_bytecode_bytes=0, errors=[])
directories = ['.venv/Lib/site-packages/torch/lib', 'research/auto_research/envs/gpu_v1/Lib/site-packages/torch/lib',
               'research/problem_research_20261029', 'research/development_clock']
for name in directories:
    base = root / name
    assert base.resolve() == base and base.is_relative_to(root)
    for directory, children, files in os.walk(base):
        folder = Path(directory)
        children[:] = [v for v in children if not (folder / v).is_junction() and not (folder / v).is_symlink()]
        for filename in files:
            p = folder / filename
            if p.resolve() != p or not p.is_file() or p.is_symlink():
                continue
            if (p.parent.name == '__pycache__' and p.suffix == '.pyc' and '.cpython-' in filename
                    and (folder.parent / (filename.split('.cpython-')[0] + '.py')).is_file()):
                n = p.stat().st_size
                p.unlink()
                report['removed_bytecode_count'] += 1
                report['removed_bytecode_bytes'] += n
            elif p.suffix.lower() in ({'.dll'} if name.endswith('/lib') else {'.npy'}) and p.stat().st_size >= 8 * 2**20:
                start_size = allocated(p)
                before = digest(p)
                proc = subprocess.run(['compact.exe', '/c', '/q', str(p)], capture_output=True)
                if digest(p) != before:
                    raise RuntimeError(f'Content changed: {p}')
                if proc.returncode:
                    report['errors'].append(str(p.relative_to(root)))
                report['compressed'].append(dict(path=str(p.relative_to(root)), sha256=before, before=start_size, after=allocated(p)))
report.update(finish=datetime.now(timezone.utc).isoformat(), after_C=shutil.disk_usage(root).free)
report['compression_bytes_saved'] = sum(x['before'] - x['after'] for x in report['compressed'])
receipt.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print({k: v for k,v in report.items() if k != 'compressed'})
