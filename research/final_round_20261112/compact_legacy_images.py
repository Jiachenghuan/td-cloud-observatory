"""Compact named historical image arrays in place with per-file content checks."""
import ctypes
import argparse
import hashlib
import json
import shutil
import subprocess
from ctypes import wintypes
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
get_size = ctypes.WinDLL('kernel32',use_last_error=True).GetCompressedFileSizeW
get_size.argtypes = [wintypes.LPCWSTR,ctypes.POINTER(wintypes.DWORD)]
get_size.restype = wintypes.DWORD


def disk_bytes(p):
    high = wintypes.DWORD()
    ctypes.set_last_error(0)
    low = get_size(str(p),ctypes.byref(high))
    if low == 0xffffffff and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32) + low


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method',choices=['ntfs','lzx'],default='ntfs')
    method = parser.parse_args().method
    prefix = 'LEGACY_IMAGE_COMPRESSION' if method == 'ntfs' else 'LEGACY_IMAGE_LZX_UNCOMPRESSED_INPUTS'
    summary = HERE/(prefix+'.json')
    receipt = HERE/(prefix+'.jsonl')
    if summary.exists():
        print(summary.read_text(encoding='utf-8'))
        return
    folders = [ROOT/'data'/('Multiple_frames_'+h)/split/'images' for h in ['6h','12h','18h'] for split in ['train','test','val']]
    files = []
    for folder in folders:
        if folder.is_dir():
            assert folder.resolve() == folder
            files.extend(sorted(folder.glob('*.npy')))
    assert files
    # Each batch contains only regular single-link files in the named image folders.
    completed = set()
    total_saved = 0
    if receipt.exists():
        for line in receipt.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            completed.add(row['path'])
            total_saved += row['before']-row['after']
    files = [p for p in files if str(p.relative_to(ROOT)) not in completed]
    if method == 'lzx':
        # Windows skips files already marked for conventional NTFS compression.
        # Limit this pass to ordinary uncompressed files; keep existing formats.
        files = [p for p in files if not p.stat().st_file_attributes & (0x800 | 0x400)]
    with receipt.open('a',encoding='utf-8') as log:
        for start in range(0,len(files),12):
            if shutil.disk_usage(ROOT).free < 50*2**30 or (ROOT/'research/auto_research/PAUSED_DISK_LATCH.json').exists():
                raise SystemExit('Disk guard active')
            batch=files[start:start+12]
            for p in batch:
                assert p.resolve(strict=True)==p and p.parent in folders and p.is_file() and p.stat().st_nlink==1
            before = [(disk_bytes(p),sha(p)) for p in batch]
            options = ['/exe:lzx'] if method == 'lzx' else []
            subprocess.run(['compact.exe','/c','/q',*options,*map(str,batch)],check=True,stdout=subprocess.DEVNULL)
            for p,(size,digest) in zip(batch,before):
                assert sha(p)==digest,p
                after=disk_bytes(p)
                log.write(json.dumps(dict(path=str(p.relative_to(ROOT)),sha256=digest,before=size,after=after))+'\n')
                total_saved += size-after
            log.flush()
            if start==0 and not completed:
                print('Sample batch bytes saved:',total_saved,flush=True)
                if total_saved < sum(n for n,_ in before)*.10:
                    print('Sample saved below ten percent; ending this optional pass.',flush=True)
                    break
            elif start%300==0:
                print('Checked',len(completed)+start+len(batch),'files; saved bytes',total_saved,flush=True)
    rows=[json.loads(line) for line in receipt.read_text(encoding='utf-8').splitlines()]
    report=dict(verified_files=len(rows),bytes_saved=sum(r['before']-r['after'] for r in rows),
                c_free=shutil.disk_usage(ROOT).free,f_free=shutil.disk_usage('F:/').free,records_sha256=sha(receipt))
    summary.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report)


if __name__=='__main__':
    main()
