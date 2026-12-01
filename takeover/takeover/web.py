"""Loopback control UI; all commands are consumed on the simulation publishing tick."""
import json
import queue
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
from .editor import METHODS
from .motion import GROUPS, vector


def validate(command):
    if not isinstance(command, dict):
        raise ValueError('Expected a JSON object')
    action = command.get('action')
    if action not in ('takeover', 'release', 'operator', 'stop', 'demo'):
        raise ValueError('Unknown action')
    if action == 'takeover':
        if command.get('group', 'left_arm') not in GROUPS:
            raise ValueError('Unknown group')
        if command.get('target_mode') not in (None,'absolute','relative'):
            raise ValueError('Unknown reference target mode')
    if action in ('takeover','demo'):
        if command.get('method', 'bounded') not in METHODS:
            raise ValueError('Unknown method')
    if action=='takeover' and 'q' in command:
        if command.get('joint_order')!='mujoco' or command.get('units')!='rad':
            raise ValueError('Specify joint_order=mujoco and units=rad for the takeover pose')
        q=vector(command['q'])
        if np.max(np.abs(q))>6.3:
            raise ValueError('Operator angles exceed permitted input range')
    if action == 'operator':
        if command.get('joint_order') != 'mujoco' or command.get('units') != 'rad':
            raise ValueError('Specify joint_order=mujoco and units=rad')
        q = vector(command.get('q'))
        if np.max(np.abs(q)) > 6.3:
            raise ValueError('Operator angles exceed permitted input range')
    return command


class Dashboard:
    def __init__(self, port=8765):
        self.commands = queue.Queue(maxsize=256)
        self.state = dict(phase='starting')
        self.lock = threading.Lock()
        dashboard = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def respond(self, value, code=200):
                body = json.dumps(value, allow_nan=False).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)
            def do_GET(self):
                if self.path == '/api/state':
                    with dashboard.lock:
                        self.respond(dashboard.state)
                elif self.path == '/':
                    body = Path(__file__).with_name('dashboard.html').read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.respond(dict(error='Not found'), 404)
            def do_POST(self):
                if self.path != '/api/command':
                    return self.respond(dict(error='Not found'), 404)
                # Browser requests must originate from this loopback UI, no cross-site commands.
                origin = self.headers.get('Origin')
                host = self.headers.get('Host', '')
                if origin and (urlparse(origin).netloc != host):
                    return self.respond(dict(error='Cross-origin request rejected'), 403)
                try:
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= 16384:
                        raise ValueError('Invalid request size')
                    c = validate(json.loads(self.rfile.read(size)))
                    import time
                    c['received_t'] = time.monotonic()
                    command_id=uuid.uuid4().hex if c['action']!='operator' else None
                    if command_id:
                        c['command_id']=command_id
                    dashboard.commands.put_nowait(c)
                    self.respond(dict(accepted=True,command_id=command_id))
                except queue.Full:
                    self.respond(dict(error='Command queue is full'), 429)
                except (ValueError, TypeError, json.JSONDecodeError) as e:
                    self.respond(dict(error=str(e)), 400)
        self.server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def update(self, **state):
        with self.lock:
            self.state = state

    def close(self):
        self.server.shutdown()
        self.server.server_close()
