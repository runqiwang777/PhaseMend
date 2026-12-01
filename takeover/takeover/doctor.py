import json
import subprocess
from pathlib import Path
from .runtime import config, environment


def main():
    c=config()
    env=environment()
    result=dict(config=c)
    for name,argv in [
        ('gpu',['nvidia-smi','--query-gpu=name,memory.total,memory.used','--format=csv,noheader']),
        ('python',[c['python'],'-B','-c','import mujoco,torch,zmq,numpy; print("mujoco",mujoco.__version__,"torch",torch.__version__,"numpy",numpy.__version__)']),
        ('binary_ldd',['ldd',str(Path(c['vendor'])/'gear_sonic_deploy/target/release/g1_deploy_onnx_ref')])]:
        p=subprocess.run(argv,env=env,text=True,capture_output=True,timeout=20)
        result[name]=dict(returncode=p.returncode,output=p.stdout+p.stderr)
    print(json.dumps(result,indent=2,ensure_ascii=False))
    if any(v['returncode'] or 'not found' in v['output'] for k,v in result.items() if k!='config'):
        raise SystemExit(1)
