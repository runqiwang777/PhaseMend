"""Build the included patched SONIC controller against local dependencies."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'takeover'))
from takeover.runtime import config, environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', type=int, default=2)
    a = p.parse_args()
    if a.jobs < 1:
        p.error('--jobs must be positive')
    c = config(); env = environment()
    dep = Path(c['dependency_root']); native = dep / 'native-deps/usr'
    ort = dep / 'onnxruntime-1.16.3'; vendor = Path(c['vendor'])
    trt = Path(env['TensorRT_ROOT']); cuda = Path(env['CUDA_HOME'])
    required = [trt / 'include/NvInfer.h', trt / 'lib/libnvinfer.so.10',
                cuda / 'include/crt/host_defines.h', cuda / 'lib64/libcudart.so',
                ort / 'lib/libonnxruntime.so', native / 'include/msgpack.hpp']
    missing = [str(f) for f in required if not f.exists()]
    if missing:
        raise SystemExit('缺少依赖：\n' + '\n'.join(missing) + '\n先执行 python3 tools/fetch_sdk.py 或指定已有 SDK。')
    build = ROOT / '.runtime/build-controller'
    env['onnxruntime_ROOT'] = str(ort)
    env['CPLUS_INCLUDE_PATH'] = ':'.join(map(str, [native / 'include', native / 'include/eigen3', trt / 'include', cuda / 'include']))
    argv = ['cmake', '-S', str(vendor / 'gear_sonic_deploy'), '-B', str(build),
            '-DCMAKE_BUILD_TYPE=Release', '-DTensorRT_ROOT=' + str(trt),
            '-DCMAKE_PREFIX_PATH=' + str(native) + ';' + str(ort),
            '-DCMAKE_LIBRARY_PATH=' + str(trt / 'lib') + ';' + str(native / 'lib/x86_64-linux-gnu'),
            '-DCMAKE_INCLUDE_PATH=' + str(native / 'include'), '-DCUDAToolkit_ROOT=' + str(cuda),
            '-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=' + str(native / 'src/googletest'),
            '-DMSGPACK_INCLUDE_DIR=' + str(native / 'include'), '-DZMQ_INCLUDE_DIR=' + str(native / 'include'),
            '-DZMQ_LIBRARY=' + str(native / 'lib/x86_64-linux-gnu/libzmq.so')]
    subprocess.run(argv, env=env, check=True)
    subprocess.run(['cmake', '--build', str(build), '--target', 'g1_deploy_onnx_ref', '-j', str(a.jobs)], env=env, check=True)
    binary = vendor / 'gear_sonic_deploy/target/release/g1_deploy_onnx_ref'
    proc = subprocess.run(['ldd', str(binary)], env=env, text=True, capture_output=True, check=True)
    print(proc.stdout)
    if 'not found' in proc.stdout:
        raise SystemExit('动态库仍有缺失，不能启动实验。')
    print('控制器已编译。下一步：./takeover/run.sh doctor')


if __name__ == '__main__':
    main()
