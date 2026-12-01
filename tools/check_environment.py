"""Read-only environment report; Python standard library only."""
import json
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def probe(argv):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=20)
        return dict(exit_code=r.returncode, output=(r.stdout + r.stderr).strip())
    except (OSError, subprocess.TimeoutExpired) as e:
        return dict(error=str(e))


def main():
    report = dict(system=platform.platform(), architecture=platform.machine(),
                  disk_free_gib=round(shutil.disk_usage(ROOT).free / 1024**3, 2))
    for name, argv in {
        'linux': ['cat', '/etc/os-release'], 'cpu': ['lscpu'], 'wsl_memory': ['free', '-h'],
        'gpu': ['nvidia-smi'], 'python310': ['python3.10', '--version'],
        'cmake': ['cmake', '--version'], 'compiler': ['g++', '--version'],
        'ffmpeg': ['ffmpeg', '-version'],
    }.items():
        report[name] = probe(argv)
    report['note'] = '这是环境信息采集；nvidia-smi 成功不等于完整 SONIC 闭环已通过。'
    output = ROOT / 'environment_report.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('报告已保存：', output)


if __name__ == '__main__':
    main()
