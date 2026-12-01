"""Create isolated Python 3.10 environments; installs into the package only."""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(argv):
    subprocess.run(list(map(str, argv)), check=True, cwd=ROOT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('part', choices=['sim', 'human', 'all'])
    p.add_argument('--python', default=os.environ.get('PYTHON_FOR_SIM', 'python3.10'))
    p.add_argument('--sim-venv', type=Path,
                   default=Path.home() / '.cache/phasemend/venvs/sim',
                   help='Simulation venv location; use a Linux filesystem path under WSL.')
    a = p.parse_args()
    python = shutil.which(a.python) or str(Path(a.python).expanduser())
    if not Path(python).is_file():
        raise SystemExit('找不到 Python 3.10；安装后通过 --python /路径/python3.10 指定。')
    version = subprocess.check_output([python, '-c', 'import sys; print("%d.%d" % sys.version_info[:2])'], text=True).strip()
    if version != '3.10':
        raise SystemExit(f'需要 Python 3.10，当前为 {version}')
    if a.part in ('sim', 'all'):
        folder = a.sim_venv.expanduser()
        if not (folder / 'bin/python').exists():
            # uv seeds pip even when its managed Python lacks ensurepip; the
            # stdlib fallback works with distro Python carrying python3-venv.
            uv = shutil.which('uv')
            if uv:
                run([uv, 'venv', '--seed', '--python', python, folder])
            else:
                run([python, '-m', 'venv', '--copies', folder])
        sim = folder / 'bin/python'
        run([sim, '-m', 'pip', 'install', 'setuptools>=67', 'wheel'])
        run([sim, '-m', 'pip', 'install', '--no-deps', '-r', ROOT / 'requirements-sim.lock.txt'])
        run([sim, '-m', 'pip', 'install', '--no-deps', 'torch==2.6.0+cpu',
             '--index-url', 'https://download.pytorch.org/whl/cpu'])
        vendor = ROOT / 'takeover/vendor/sonic'
        for src in (vendor / 'gear_sonic', vendor / 'external_dependencies/unitree_sdk2_python'):
            run([sim, '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', '-e', src])
        run([sim, '-m', 'pip', 'check'])
        run([sim, '-c', 'import mujoco, torch, zmq, pinocchio, unitree_sdk2py; print("Simulation imports OK")'])
    if a.part in ('human', 'all'):
        env = dict(os.environ, PYTHON_FOR_HUMAN=python)
        subprocess.run(['bash', str(ROOT / 'human_motion/setup.sh')], env=env, check=True, cwd=ROOT)
        run([ROOT / 'human_motion/run.sh', 'test'])


if __name__ == '__main__':
    main()

