"""Local project-port WSL routing preflight. Run --apply/--rollback as root."""
import json,socket,subprocess,sys
from pathlib import Path
PORTS=['5556-5557','8792-8793']
specs=[['to','127.0.0.1/32','ipproto','tcp',direction,port] for direction in ['dport','sport'] for port in PORTS]
def output(argv):return subprocess.check_output(argv,text=True).strip()
def present(spec):
 text=output(['ip','-4','rule','show'])
 return ('to 127.0.0.1 ipproto tcp '+spec[-2]+' '+spec[-1]+' lookup local') in text
mode=sys.argv[1] if len(sys.argv)>1 else '--inspect'
changed=[]
if mode in ['--apply','--rollback']:
 for spec in specs:
  exists=present(spec)
  if (mode=='--apply' and not exists) or (mode=='--rollback' and exists):
   subprocess.run(['ip','-4','rule','add' if mode=='--apply' else 'del','priority','0']+spec+['lookup','local'],check=True);changed.append(spec)
result=dict(mode=mode,changed=changed,rules=output(['ip','-4','rule','show']),project_route=output(['ip','-4','route','get','127.0.0.1','ipproto','tcp','dport','8792']),other_port_route=output(['ip','-4','route','get','127.0.0.1','ipproto','tcp','dport','40000']))
if mode!='--rollback':
 with socket.socket() as s:
  s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(('127.0.0.1',8793));s.listen(1)
  with socket.socket() as c:
   c.settimeout(2);c.connect(s.getsockname())
   a,_=s.accept()
   with a:
    a.settimeout(2);c.sendall(b'probe');assert a.recv(5)==b'probe';a.sendall(b'ok');assert c.recv(2)==b'ok'
 result['project_tcp_roundtrip']=True
print(json.dumps(result,indent=2))
if '--save' in sys.argv:Path(sys.argv[sys.argv.index('--save')+1]).write_text(json.dumps(result,indent=2)+'\n')
