"""Download SHA256-pinned NVIDIA components and extract locally, without sudo."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', type=Path, default=ROOT / '.runtime/downloads')
    p.add_argument('--plan', action='store_true', help='只打印大小，不下载')
    a = p.parse_args()
    packages = json.loads((ROOT / 'tools/sdk_packages.json').read_text())
    total = sum(int(v['Size']) for v in packages)
    unpacked = sum(int(v['Installed-Size']) * 1024 for v in packages)
    print(f'NVIDIA 下载约 {total / 1024**3:.2f} GiB；解压约 {unpacked / 1024**3:.2f} GiB。', flush=True)
    if a.plan:
        return
    if shutil.disk_usage(ROOT).free < total + unpacked + 1024**3:
        raise SystemExit('磁盘空间不足以下载并解压 SDK。')
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    staging = ROOT / '.runtime/local-sdk/staging'
    staging.mkdir(parents=True, exist_ok=True)
    for entry in packages:
        path = a.cache_dir / Path(entry['Filename']).name
        valid = path.exists() and path.stat().st_size == int(entry['Size']) and digest(path) == entry['SHA256']
        if not valid:
            # A failed/partial transfer is resumable; never execute downloaded content.
            partial = path.with_suffix(path.suffix + '.part')
            if partial.exists() and partial.stat().st_size >= int(entry['Size']):
                raise SystemExit(f'请移走校验失败的下载后重试：{partial}')
            subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--connect-timeout', '20',
                            '--continue-at', '-', '--output', str(partial),
                            BASE + entry['Filename'].removeprefix('./')], check=True)
            if partial.stat().st_size != int(entry['Size']) or digest(partial) != entry['SHA256']:
                raise SystemExit(f'SDK 校验失败：{partial}')
            partial.replace(path)
        print('已校验：', entry['Package'], flush=True)
        subprocess.run(['dpkg-deb', '-x', str(path), str(staging)], check=True)
    trt = ROOT / '.runtime/local-sdk/TensorRT-10.13.0.35'
    trt.mkdir(parents=True, exist_ok=True)
    for name, target in [('include', staging / 'usr/include/x86_64-linux-gnu'),
                         ('lib', staging / 'usr/lib/x86_64-linux-gnu')]:
        link = trt / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(Path('..') / target.relative_to(trt.parent), target_is_directory=True)
    for name in ('nvinfer', 'nvinfer_plugin', 'nvonnxparser'):
        link = trt / 'lib' / f'lib{name}.so'
        if not link.exists() and not link.is_symlink():
            link.symlink_to(f'lib{name}.so.10')
    print('SDK 已解压在项目 .runtime 下，未安装系统驱动或修改系统 CUDA。')


if __name__ == '__main__':
    main()
