"""Create a bounded, reproducible GitHub checkout without local caches or bulk data."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'github_release'
LIMIT = 3_000_000_000


def main():
    DEST.mkdir(exist_ok=True)
    copied = []

    def include(source, target=None):
        source = Path(source)
        if not source.is_absolute():
            source = ROOT / source
        target = Path(target) if target else source.relative_to(ROOT)
        if not source.is_file():
            raise FileNotFoundError(source)
        final = DEST / target
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, final)
        copied.append((str(target).replace('\\', '/'), final.stat().st_size))

    for directory in ['baseline', 'scripts', 'tests']:
        for source in (ROOT / directory).rglob('*'):
            if source.is_file() and (source.suffix in {'.py', '.js', '.cjs', '.css', '.html', '.json', '.yaml', '.yml', '.txt', '.ps1'}):
                include(source)
    for name in ['requirements.txt', 'requirements-lock.txt', 'requirements-yoloe.txt',
                 'requirements-sam31-lock.txt', 'SAM31_SETUP.md']:
        include(name)
    include('README.md', 'docs/WORKSPACE_README.md')
    for source in (ROOT / 'runs').rglob('*'):
        if not source.is_file():
            continue
        relative = source.relative_to(ROOT)
        if relative.suffix.lower() in {'.json', '.md', '.csv', '.yaml', '.yml', '.txt'}:
            include(source)
        elif source.name == 'best.pt':
            include(source)
        elif 'dashboard/assets' in str(relative).replace('\\', '/') and source.suffix.lower() == '.jpg':
            include(source)
        elif relative == Path('runs/finetune_dinov3/transformer_seed42/backbone/model.safetensors'):
            include(source)
    include('runs/finetune_dinov3/transformer_seed42/backbone/config.json')
    include('runs/finetune_dinov3/transformer_seed42/training_best.pt')
    for source in (ROOT / 'weights').rglob('*'):
        if not source.is_file() or 'packages' in source.parts:
            continue
        if 'sam3.1' in source.parts and source.suffix.lower() != '.json':
            continue
        include(source)
    pretrained = ROOT.parent / 'dinov3-vitb16-pretrain-lvd1689m'
    for name in ['config.json', 'configuration.json', 'preprocessor_config.json',
                 'LICENSE.md', 'model.safetensors', 'README.md']:
        include(pretrained / name, Path('weights/dinov3-vitb16-pretrain-lvd1689m') / name)
    for source in (ROOT / 'artifacts').rglob('*'):
        if source.is_file() and source.suffix.lower() in {'.json', '.md', '.csv', '.yaml', '.yml'}:
            include(source)
    for source in (ROOT / 'artifacts/pre_reconstruction/sam31_v1').rglob('*'):
        if source.is_file() and source.suffix.lower() in {'.npz', '.npy'}:
            include(source)
    for source in (ROOT / 'data/Multiple_frames_6h').rglob('*.txt'):
        include(source)
    for source in (ROOT / 'data/Multiple_frames_6h/Multiple_frames_6h_two_class_labels').rglob('*.csv'):
        include(source)
    include('data/sequence_sha256.json')
    test_images = ROOT / 'data/Multiple_frames_6h/test/images'
    sample = next(iter(sorted(test_images.glob('*.npy'))))
    include(sample)
    include('exports/云迹_完整离线版_v2.html')
    include('exports/使用说明.txt')
    include('exports/offline_v2_verification.json')

    readme = ROOT / 'GITHUB_REPRODUCIBILITY.md'
    include(readme, 'README.md')
    include(ROOT / 'GITHUB_REPRODUCIBILITY.md', 'docs/GITHUB_REPRODUCIBILITY.md')
    include(ROOT / 'GITHUB_IGNORES.txt', '.gitignore')
    include(ROOT / 'GITHUB_ATTRIBUTES.txt', '.gitattributes')
    include(ROOT / 'THIRD_PARTY_NOTICES.md')

    total = sum(size for _, size in copied)
    if total >= LIMIT:
        raise ValueError(f'Checkout exceeds 3 GB: {total} bytes')
    manifest = dict(schema=1, package_bytes=total, package_limit_bytes=LIMIT,
                    count=len(copied), files=[dict(path=path, bytes=size) for path, size in sorted(copied)])
    (DEST / 'RELEASE_FILES.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Prepared {len(copied)} files, {total/1e9:.3f} GB at {DEST}')


if __name__ == '__main__':
    main()
