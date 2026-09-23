"""Download only the official gated SAM 3.1 checkpoint after user authorization."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline.common import save_json
from baseline.sam31_adapter import checkpoint_hash


def main():
    from huggingface_hub import HfApi, hf_hub_download
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='weights/sam3.1')
    parser.add_argument('--revision', default='daa63191845a41281374e725f4c9e51c7a824460',
                        help='Pinned official revision; explicit override creates a different experiment')
    args = parser.parse_args()
    folder = ROOT / args.output
    # Existing HF authentication is used automatically. Never print or request token values.
    info = HfApi().model_info('facebook/sam3.1', revision=args.revision, files_metadata=True)
    try:
        path = hf_hub_download('facebook/sam3.1', 'sam3.1_multiplex.pt', revision=info.sha, local_dir=folder)
    except Exception as e:
        save_json(ROOT / 'runs/pre_reconstruction/sam31_download_status.json', dict(status='not_downloaded',
                  repository='facebook/sam3.1', revision=info.sha, error_type=type(e).__name__,
                  action='Request official repository access and authenticate locally with hf auth login. Never paste credentials into chat.'))
        raise SystemExit(f'Official SAM 3.1 download unavailable ({type(e).__name__}). Authorize the repository and authenticate locally.')
    metadata = next(s for s in info.siblings if s.rfilename == 'sam3.1_multiplex.pt')
    actual_hash = checkpoint_hash(path)
    expected_hash = metadata.lfs.sha256
    if actual_hash != expected_hash or Path(path).stat().st_size != metadata.size:
        raise RuntimeError('Official checkpoint checksum/size verification failed')
    save_json(folder / 'provenance.json', dict(repository='facebook/sam3.1', revision=info.sha,
              filename='sam3.1_multiplex.pt', sha256=actual_hash, official_sha256=expected_hash,
              size_bytes=metadata.size, integrity_verified=True, source='official Hugging Face repository'))
    print('Official SAM 3.1 checkpoint downloaded and hashed:', path)


if __name__ == '__main__':
    main()
