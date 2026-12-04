"""Runtime paths configured on the receiving computer; no author-machine paths."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def config():
    path = ROOT / 'runtime.json'
    if not path.exists():
        raise RuntimeError('先在项目根目录运行 python3 tools/configure.py；参见 README_先看这里.md')
    c = json.loads(path.read_text())
    for key in ('dependency_root', 'python', 'vendor', 'reference', 'tensorrt_root', 'cuda_root'):
        if key in c:
            p = Path(c[key]).expanduser()
            c[key] = str(p if p.is_absolute() else (ROOT.parent / p).resolve())
    return c


def dds_interface():
    requested = os.environ.get('PHASEMEND_DDS_INTERFACE')
    devices = Path('/sys/class/net')
    if requested:
        if not (devices / requested).is_dir():
            raise RuntimeError(f'DDS interface does not exist: {requested}')
        return requested
    candidates = sorted(devices.iterdir(), key=lambda p: (p.name != 'loopback0', p.name))
    for device in candidates:
        try:
            flags = int((device / 'flags').read_text().strip(), 16)
        except (OSError, ValueError):
            continue
        if flags & 0x1 and flags & 0x1000:  # UP and MULTICAST
            return device.name
    raise RuntimeError('No UP multicast-capable DDS interface; set PHASEMEND_DDS_INTERFACE')


def environment():
    c = config()
    dep = Path(c['dependency_root'])
    trt = Path(c.get('tensorrt_root', dep / 'local-sdk/TensorRT-10.13.0.35'))
    cuda = Path(c.get('cuda_root', dep / 'local-sdk/staging/usr/local/cuda-12.9'))
    libs = [dep / 'native-deps/usr/lib/x86_64-linux-gnu', dep / 'onnxruntime-1.16.3/lib',
            trt / 'lib', cuda / 'lib64', cuda / 'targets/x86_64-linux/lib',
            Path(c['vendor']) / 'gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib/x86_64',
            Path('/usr/lib/wsl/lib')]
    env = os.environ.copy()
    env.update(TensorRT_ROOT=str(trt), CUDA_HOME=str(cuda), CUDAToolkit_ROOT=str(cuda),
               LD_LIBRARY_PATH=':'.join(map(str, libs)), HAS_ROS2='0',
               PYTHONDONTWRITEBYTECODE='1', LP_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONPATH=str(ROOT) + ':' + c['vendor'],
               PHASEMEND_DDS_INTERFACE=dds_interface())
    system_cpp = Path('/usr/lib/x86_64-linux-gnu/libstdc++.so.6')
    if system_cpp.exists():
        env['LD_PRELOAD'] = str(system_cpp)
    return env
