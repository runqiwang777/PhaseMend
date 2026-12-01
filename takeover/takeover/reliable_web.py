"""Loopback command admission with client-owned IDs and retained acknowledgments."""
import json,queue,threading,uuid,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse
from .web import validate
class Dashboard:
 def __init__(self,port=8765):
  self.commands=queue.Queue(256);self.state={'phase':'starting'};self.lock=threading.Lock();self.command_lock=threading.Lock();self.records={};d=self
  class Handler(BaseHTTPRequestHandler):
   def log_message(self,*args):pass
   def respond(self,obj,code=200):
    body=json.dumps(obj,allow_nan=False).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
   def do_GET(self):
    if self.path=='/api/state':
     with d.lock:state=dict(d.state)
     return self.respond(state)
    if self.path.startswith('/api/command/'):
     with d.command_lock:record=dict(d.records.get(self.path.rsplit('/',1)[1],{}))
     return self.respond(record,200 if record else 404)
    return self.respond({'service':'reliable loopback control'})
   def do_POST(self):
    if self.path!='/api/command':return self.respond({'error':'Not found'},404)
    origin=self.headers.get('Origin');host=self.headers.get('Host','')
    if origin and urlparse(origin).netloc!=host:return self.respond({'error':'Cross-origin rejected'},403)
    try:
     size=int(self.headers.get('Content-Length','0'))
     if not 0<size<=16384:raise ValueError('Invalid size')
     command=validate(json.loads(self.rfile.read(size)));key=command.get('request_id')
     if command['action']!='operator':
      key=key or uuid.uuid4().hex
      if not isinstance(key,str) or not 1<=len(key)<=128:raise ValueError('Invalid request_id')
      fingerprint=json.dumps(command,sort_keys=True,separators=(',',':'))
      with d.command_lock:
       old=d.records.get(key)
       if old:
        if old['fingerprint']!=fingerprint:return self.respond({'error':'ID payload conflict'},409)
        return self.respond({'accepted':True,'command_id':key,'duplicate':True})
       if len(d.records)>=4096:return self.respond({'error':'Command ledger full; new session needed'},503)
       command.update(command_id=key,received_t=time.monotonic());d.commands.put_nowait(command)
       d.records[key]={'fingerprint':fingerprint,'status':'queued'}
     else:command['received_t']=time.monotonic();d.commands.put_nowait(command)
     return self.respond({'accepted':True,'command_id':key,'duplicate':False})
    except queue.Full:return self.respond({'error':'Command queue full'},429)
    except (ValueError,TypeError,json.JSONDecodeError) as e:return self.respond({'error':str(e)},400)
  class Server(ThreadingHTTPServer):request_queue_size=128;daemon_threads=True
  self.server=Server(('127.0.0.1',port),Handler);threading.Thread(target=self.server.serve_forever,daemon=True).start()
 def complete(self,key,result,state=None):
  if not key:return
  with self.command_lock:
   if key in self.records:self.records[key].update(status='applied' if result['applied'] else 'rejected',result=dict(result),state=state)
 def update(self,**state):
  with self.lock:self.state=state
 def close(self):self.server.shutdown();self.server.server_close()
