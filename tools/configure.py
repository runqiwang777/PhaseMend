"""Configure paths on the receiving machine; never copies GPU engine caches."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_HASHES = {
    'model_decoder.onnx': 'c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed',
    'model_encoder.onnx': '013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3',
    'observation_config.yaml': '466d05947c78af6c76388adfb86e3a2a77b2a1d921a64883ed3d085ebf58de1b',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-root', type=Path, default=ROOT / '.runtime')
    p.add_argument('--python', type=Path)
    p.add_argument('--tensorrt-root', type=Path)
    p.add_argument('--cuda-root', type=Path)
    a = p.parse_args()
    dep = a.dependency_root.expanduser().resolve()
    # Keep the venv interpreter path: resolving its symlink would bypass the venv.
    python = (a.python or dep / '.venv_sim/bin/python').expanduser().absolute()
    vendor = ROOT / 'takeover/vendor/sonic'
    ref = ROOT / 'takeover/reference/walking_quip_360_R_002__A428'
    upstream_ref = vendor / 'gear_sonic_deploy/reference/example/walking_quip_360_R_002__A428'
    required_ref_files = ('joint_pos.csv', 'joint_vel.csv', 'body_pos.csv', 'body_quat.csv',
                          'body_lin_vel.csv', 'body_ang_vel.csv', 'info.txt', 'metadata.txt')
    if not ref.exists():
        if not all((upstream_ref / name).is_file() for name in required_ref_files):
            raise SystemExit(f'Pinned SONIC reference is incomplete: {upstream_ref}')
        ref.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(upstream_ref, ref)
    if not all((ref / name).is_file() for name in required_ref_files):
        raise SystemExit(f'SONIC initialization reference is incomplete: {ref}')
    for name, expected in MODEL_HASHES.items():
        path = vendor / 'gear_sonic_deploy/policy/release' / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f'Model checksum mismatch: {name}')
    c = dict(dependency_root=str(dep), python=str(python), vendor=str(vendor), reference=str(ref),
             upstream_commit='b042411fae38ee4d1af9aac82a37a1f8d14d6dd0', models=MODEL_HASHES,
             controller_init_timeout_s=900)
    if a.tensorrt_root:
        c['tensorrt_root'] = str(a.tensorrt_root.expanduser().resolve())
    if a.cuda_root:
        c['cuda_root'] = str(a.cuda_root.expanduser().resolve())
    (ROOT / 'takeover/runtime.json').write_text(json.dumps(c, indent=2) + '\n')
    print('已生成本机配置。首次引擎构建允许等待 900 秒。')
    if not python.exists():
        print('尚未创建仿真 Python 环境，请先运行 tools/setup_python.py sim。', file=sys.stderr)
    print('下一步：python3 tools/build_controller.py，然后 ./takeover/run.sh doctor')


if __name__ == '__main__':
    main()
