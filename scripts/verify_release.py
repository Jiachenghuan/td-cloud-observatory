"""Check the portable checkout, required model bytes and locked recipes."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 3_000_000_000


def digest(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def assert_hash(path, expected):
    file = ROOT / path
    if not file.is_file():
        raise FileNotFoundError(f'Missing required file: {path}. Run git lfs pull if it is an LFS weight.')
    if digest(file) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}. Run git lfs pull or restore the locked file.')


def main():
    files = read('RELEASE_FILES.json')
    assert files['package_bytes'] < LIMIT
    for item in files['files']:
        path = ROOT / item['path']
        if not path.is_file():
            raise ValueError(f'Package file missing: {item["path"]}')
        # Git may normalize line endings in readable code/docs on another OS.
        if path.suffix.lower() in {'.pt', '.npy', '.npz', '.safetensors', '.ts', '.jpg'} and path.stat().st_size != item['bytes']:
            raise ValueError(f'Binary file size changed: {item["path"]}')
    for name in ['runs/yoloe_top5/locked_recipe.json', 'runs/top5_detection/locked_recipe.json']:
        for source in read(name)['sources']:
            assert_hash(source['weights'], source['sha256'])
    for name in ['runs/pre_reconstruction/locked_pipeline.json',
                 'runs/pre_reconstruction/fusion_pipeline.json']:
        recipe = read(name)
        assert_hash(recipe['proposal_recipe'], recipe['proposal_recipe_sha256'])
        assert_hash(recipe['head'], recipe['head_sha256'])
    for folder, config in [
        ('weights/dinov3-vitb16-pretrain-lvd1689m',
         'runs/finetune_dinov3/transformer_seed42/config.json'),
        ('runs/finetune_dinov3/transformer_seed42/backbone', None),
    ]:
        if config:
            expected = read(config)['source_hashes']
        else:
            import torch
            state = torch.load(ROOT / 'runs/finetune_dinov3/transformer_seed42/best.pt', map_location='cpu', weights_only=False)
            expected = state['feature_signature']['model_files_sha256']
        for name, sha in expected.items():
            assert_hash(f'{folder}/{name}', sha)
    assert (ROOT / 'weights/dinov3-vitb16-pretrain-lvd1689m/LICENSE.md').is_file()
    print(f'PASS: {len(files["files"])} packaged files ({files["package_bytes"]/1e9:.3f} GB); selected detector, DINOv3 and forecast weights match locked SHA-256.')
    print('SAM 3.1 is a separate official gated download; follow SAM31_SETUP.md before requesting --with-sam.')


if __name__ == '__main__':
    main()
