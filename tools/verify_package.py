"""Verify all packaged files; does not import simulation dependencies."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    entries = json.loads((ROOT / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))['files']
    bad = []
    for entry in entries:
        path = ROOT / entry['path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            bad.append(entry['path'])
    if bad:
        raise SystemExit('包文件缺失或发生改动：\n' + '\n'.join(bad))
    print(f'通过：{len(entries)} 个文件 SHA256 一致。此检查不代表闭环已跑通。')


if __name__ == '__main__':
    main()
