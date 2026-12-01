"""Own and supervise one simulator/controller pair; publish edited references at 50Hz."""
import copy
import fcntl
import json
import os
import pty
import queue
import re
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
import msgpack
import numpy as np
import zmq
from .editor import Editor
from .motion import Motion, limits, NAMES
from .protocol import pack
from .stream_clock_d7 import stream_frame
from .runtime import ROOT, config, environment
from .reliable_web import Dashboard


class Session:
    def __init__(self, args):
        self.args = args
        self.cfg = config()
        self.vendor = Path(self.cfg['vendor'])
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.run = ROOT / 'runs' / f'{stamp}_{args.scenario}_{args.method}_{time.time_ns()%1000000:06d}'
        self.run.mkdir(parents=True)
        self.env = environment()
        self.env.update(TAKEOVER_RUN=str(self.run), TAKEOVER_HEADLESS=str(int(args.headless)))
        self.children = {}
        self.master = None
        self.done = threading.Event()
        self.debug_latest = {}
        self.debug_time = 0.
        self.physics_latest = {}
        self.phase = 'starting'
        self.error = None
        self.command_error = None
        self.last_control_result = None
        self.api_error = None
        self.viewer_test_error = None
        self.viewer_exit_reported = False
        self.logs = {n: (self.run / (n+'.jsonl')).open('w', buffering=1)
                     for n in ('published', 'debug', 'resources', 'events')}
        self.dashboard = None
        self.active_start = self.active_end = None
        self.lock = None

    def event(self, kind, **kw):
        self.logs['events'].write(json.dumps(dict(t=time.monotonic(), kind=kind, **kw))+'\n')

    def check(self):
        if self.api_error:
            raise RuntimeError(self.api_error)
        if self.viewer_test_error:
            raise RuntimeError(self.viewer_test_error)
        for name, p in self.children.items():
            if p.poll() is not None:
                if name=='viewer':
                    if not self.viewer_exit_reported:
                        self.event('viewer_exited', returncode=p.returncode,
                                   note='Display only; physics and controller remain active')
                        self.viewer_exit_reported=True
                    continue
                if name=='controller' and self.log_contains('controller','Lost LowState data connection'):
                    raise RuntimeError('SONIC 因超过500ms未收到仿真状态（LowState）停止；'
                                       f'请查看 {self.run}/sim.log 和 controller.log')
                raise RuntimeError(f'{name} exited ({p.returncode}); see {self.run}/{name}.log')

    def launch(self, name, argv, terminal=False):
        log = (self.run / (name+'.log')).open('wb', buffering=0)
        if terminal:
            self.master, slave = pty.openpty()
            p = subprocess.Popen(argv, cwd=self.vendor, env=self.env, stdin=slave,
                                 stdout=slave, stderr=slave, start_new_session=True)
            os.close(slave)
            master = self.master
            def reader():
                try:
                    while True:
                        try:
                            chunk = os.read(master, 16384)
                        except OSError:
                            break
                        if not chunk:
                            break
                        log.write(chunk)
                finally:
                    log.close()
            threading.Thread(target=reader, daemon=True).start()
        else:
            p = subprocess.Popen(argv, cwd=self.vendor, env=self.env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            log.close()
        self.children[name] = p
        self.event('process_started', name=name, pid=p.pid)

    def wait_for(self, condition, description, timeout=60):
        print(description, flush=True)
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            self.check()
            if condition():
                return
            time.sleep(.1)
        raise RuntimeError(f'Timeout: {description}; see {self.run}')

    def log_contains(self, name, text):
        path = self.run / (name+'.log')
        return path.exists() and text in path.read_text(errors='replace')[-200000:]

    def wait_seconds(self, duration):
        end = time.monotonic()+duration
        while time.monotonic() < end:
            self.check()
            time.sleep(.05)

    def monitor(self):
        while not self.done.is_set():
            row = dict(t=time.monotonic(), rss_mib={})
            for name, pid in [('publisher', os.getpid())]+[(n,p.pid) for n,p in list(self.children.items())]:
                try:
                    m = re.search(r'VmRSS:\s+(\d+)', Path(f'/proc/{pid}/status').read_text())
                    row['rss_mib'][name] = int(m[1])/1024 if m else 0
                except (OSError, ValueError):
                    pass
            mem = Path('/proc/meminfo').read_text()
            row['available_mib'] = int(re.search(r'MemAvailable:\s+(\d+)', mem)[1])/1024
            try:
                with (self.run/'sim.jsonl').open('rb') as f:
                    f.seek(0,2)
                    f.seek(max(0,f.tell()-16384))
                    complete=f.read().splitlines()
                for line in reversed(complete):
                    try:
                        self.physics_latest=json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue
            except OSError:
                pass
            try:
                row['gpu_nvml'] = subprocess.check_output(['nvidia-smi',
                    '--query-gpu=memory.used,memory.total,utilization.gpu',
                    '--format=csv,noheader,nounits'], text=True, timeout=3).strip()
            except (subprocess.SubprocessError, OSError):
                pass
            self.logs['resources'].write(json.dumps(row)+'\n')
            self.done.wait(.5)

    def debug_receiver(self):
        ctx = zmq.Context()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.SUBSCRIBE, b'g1_debug')
        sub.setsockopt(zmq.RCVTIMEO, 200)
        sub.connect('tcp://127.0.0.1:5557')
        try:
            while not self.done.is_set():
                try:
                    raw = sub.recv()
                except zmq.Again:
                    continue
                try:
                    data = msgpack.unpackb(raw[len(b'g1_debug'):], raw=False)
                    # Keep measured and reference data, not the debug packet's placeholder translation.
                    data = {k:data[k] for k in ('index','reference_trace','body_q_target','body_q_measured',
                            'body_q','body_dq','base_quat','last_action') if k in data}
                    self.debug_latest, self.debug_time = data, time.monotonic()
                    self.logs['debug'].write(json.dumps(dict(t=self.debug_time, data=data))+'\n')
                except (ValueError, TypeError, msgpack.UnpackException) as e:
                    self.event('debug_decode_error', error=str(e))
        finally:
            sub.close(linger=0)
            ctx.term()

    def metadata(self):
        return dict(arguments=vars(self.args), config=self.cfg, active_start=self.active_start,
                    active_end=self.active_end, error=self.error, phase=self.phase,
                    joint_order='mujoco', joint_names=NAMES, dt=.02,
                    operator_source='synthetic mapped joint replay or localhost input; no human retargeting',
                    future_operator='zero-order hold when window_frames > 1; not a learned inpainter')

    def exercise_api(self):
        """Three takeovers must each change both reference and actual shoulder angle."""
        import urllib.request
        import urllib.error
        endpoint=f'http://127.0.0.1:{self.args.port}'
        def get(path):
            with urllib.request.urlopen(endpoint+path,timeout=2) as r:
                return r.read()
        def post(command):
            request=urllib.request.Request(endpoint+'/api/command',data=json.dumps(command).encode(),
                headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(request,timeout=2) as r:
                return json.load(r)
        def state():
            return json.loads(get('/api/state'))
        def wait_state(predicate,description,timeout=2.):
            end=time.monotonic()+timeout
            while not self.done.is_set() and time.monotonic()<end:
                s=state()
                if predicate(s):
                    return s
                self.done.wait(.04)
            raise AssertionError(description)
        def pose(h):
            post(dict(action='operator',q=h.tolist(),joint_order='mujoco',units='rad'))
        try:
            self.done.wait(.3)
            assert '实时接管'.encode() in get('/')
            assert json.loads(get('/api/state'))['phase']=='running'
            try:
                post(dict(action='operator',q=[0]*29))
                raise AssertionError('Malformed operator input was accepted')
            except urllib.error.HTTPError as e:
                assert e.code==400
            for cycle,initial in enumerate((-.65,.4,-.2),1):
                wait_state(lambda s:s['editor_state']=='automatic','Previous release did not finish')
                h=np.zeros(29);h[15]=initial;h[18]=.6
                pose(h)
                self.done.wait(.1)
                measured_before=float(self.debug_latest['body_q_measured'][15])
                reply=post(dict(action='takeover',method='bounded',group='left_arm',
                                q=h.tolist(),joint_order='mujoco',units='rad'))
                s=wait_state(lambda s:(s.get('last_command') or {}).get('id')==reply['command_id'],
                             'Takeover was not acknowledged')
                assert s['last_command']['applied'] and s['editor_state']=='active',s
                assert abs(s['operator_anchor_q'][15]-initial)<1e-8,s
                reference_anchor=s['reference_anchor_q'][15]
                start=time.monotonic()
                while time.monotonic()-start<1.3 and not self.done.is_set():
                    phase=np.clip((time.monotonic()-start)/.8,0.,1.)
                    h[15]=initial-.25*float(.5-.5*np.cos(np.pi*phase))
                    pose(h);self.done.wait(.05)
                s=state()
                target_delta=s['edited_q'][15]-reference_anchor
                measured_delta=s['measured_q'][15]-measured_before
                assert abs(target_delta+.25)<.015,(cycle,target_delta)
                assert measured_delta<-.06,(cycle,measured_delta)
                self.event('repeat_takeover_cycle_passed',cycle=cycle,operator_anchor=initial,
                           reference_delta_rad=target_delta,actual_delta_rad=measured_delta)
                print(f'第{cycle}次接管：参考变化{target_delta:.3f}rad，实际左肩变化{measured_delta:.3f}rad。',flush=True)
                if cycle==1:
                    # Rejected controls must remain visible despite the operator heartbeat.
                    rejected=post(dict(action='takeover',method='bounded',group='left_arm'))
                    wait_state(lambda s:(s.get('last_command') or {}).get('id')==rejected['command_id'],
                               'Rejected command was not acknowledged')
                    for _ in range(4):
                        pose(h);self.done.wait(.05)
                    s=state()
                    assert s['error'] and not s['last_command']['applied'],s
                if cycle==1 and not self.args.headless:
                    try:
                        from .capture import capture_simulator
                        details=capture_simulator(self.children['viewer'].pid,self.run/'simulation.png',self.env)
                        self.event('owned_window_captured',**details)
                    except Exception as e:
                        self.event('optional_capture_unavailable',error=str(e))
                if cycle<3:
                    post(dict(action='release'))
                # On the third cycle, intentionally stop updates and test timeout release.
                wait_state(lambda s:s['editor_state']=='automatic','Release/timeout did not recover',2.5)
            self.event('api_exercise_passed',tested=['page','state','validation','three_actual_takeovers',
                                                    'sticky_rejection','release','input_timeout'])
            print('实时 HTTP 输入测试通过：三次实际接管、错误反馈、释放与断流恢复。',flush=True)
        except Exception as e:
            self.api_error=f'HTTP integration test failed: {e}'
            self.event('api_exercise_failed',error=str(e))

    def exercise_viewer(self):
        """Suspend only our renderer for >500ms; measured physics must keep advancing."""
        from .state_mailbox import StateReader
        viewer=self.children['viewer']
        reader=StateReader(self.run/'viewer_state.bin')
        paused=False
        try:
            for at in (4.,35.,65.):
                if self.args.duration and at+3>=self.args.duration:
                    break
                if self.done.wait(max(0.,self.active_start+at-time.monotonic())):
                    return
                before=reader.read()
                if before is None or viewer.poll() is not None:
                    raise RuntimeError('No live measured-state viewer for the stall test')
                os.kill(viewer.pid,signal.SIGSTOP)
                paused=True
                self.event('viewer_stall_started',pid=viewer.pid,seconds=2)
                interrupted=self.done.wait(2.)
                os.kill(viewer.pid,signal.SIGCONT)
                paused=False
                if interrupted:
                    return
                after=reader.read()
                age=time.monotonic()-self.debug_time
                if (after is None or after['sim_time']-before['sim_time']<1.7
                        or age>.2 or self.children['controller'].poll() is not None):
                    raise RuntimeError('Physics or feedback stalled while the renderer was suspended')
                self.event('viewer_stall_test_passed',physics_advanced_s=after['sim_time']-before['sim_time'],
                           feedback_age_s=age)
                print('显示进程暂停2秒：物理步进与 SONIC 反馈持续正常。',flush=True)
        except Exception as e:
            self.viewer_test_error=str(e)
            self.event('viewer_stall_test_failed',error=str(e))
        finally:
            if paused and viewer.poll() is None:
                os.kill(viewer.pid,signal.SIGCONT)
            reader.close()

    def exercise_walking(self):
        """Exercise arm takeovers after the old clip end, and measure walking during them."""
        try:
            if self.done.wait(12.):
                return
            begin=time.monotonic()
            self.event('walking_takeover_test_started')
            self.exercise_api()
            if self.api_error:
                return
            # Keep large log parsing out of the 50Hz process; analyze() validates the
            # measured walking intervals after physics and controller have stopped.
            self.event('walking_input_test_completed',test_start=begin)
        except Exception as e:
            self.api_error=f'Continuous walking test failed: {e}'
            self.event('walking_takeover_test_failed',error=str(e))

    def start(self):
        self.lock = (ROOT / '.session.lock').open('w')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for port in (5556,5557):
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                s.bind(('127.0.0.1',port))
        if self.args.web:
            self.dashboard = Dashboard(self.args.port)
            print(f'控制面板：http://localhost:{self.args.port}', flush=True)
        self.monitor_thread = threading.Thread(target=self.monitor, daemon=True)
        self.debug_thread = threading.Thread(target=self.debug_receiver, daemon=True)
        self.monitor_thread.start()
        self.debug_thread.start()
        print(f'日志：{self.run}', flush=True)
        self.launch('sim', [self.cfg['python'], '-B', '-u', '-m', 'takeover.simulator'])
        self.wait_for(lambda: (self.run/'sim.jsonl').exists() and (self.run/'sim.jsonl').stat().st_size > 0,
                      '正在启动 MuJoCo 单 G1 仿真…')
        if not self.args.headless:
            self.wait_for(lambda:(self.run/'viewer_state.bin').exists(), '准备独立显示进程…', 10)
            self.launch('viewer',[self.cfg['python'],'-B','-u','-m','takeover.viewer'])
            self.wait_for(lambda:self.log_contains('viewer','VIEWER_READY'),
                          '启动 MuJoCo 显示（与物理/通信隔离）…', 30)
        policy = self.vendor / 'gear_sonic_deploy/policy/release'
        reference = Path(self.cfg['reference']).parent
        argv = [str(self.vendor/'gear_sonic_deploy/target/release/g1_deploy_onnx_ref'), '',
                str(policy/'model_decoder.onnx'), str(reference), '--obs-config', str(policy/'observation_config.yaml'),
                '--encoder-file', str(policy/'model_encoder.onnx'), '--disable-crc-check',
                '--input-type', 'zmq', '--output-type', 'zmq', '--zmq-host', 'localhost',
                '--zmq-port', '5556', '--zmq-topic', 'pose', '--logs-dir', str(self.run/'deploy')]
        self.launch('controller', argv, terminal=True)
        self.wait_for(lambda:self.log_contains('controller','Init Done'), '正在加载预训练 SONIC / TensorRT 缓存…', float(self.cfg.get('controller_init_timeout_s',90)))
        os.write(self.master,b']')
        self.wait_for(lambda:self.log_contains('controller','transitioning to CONTROL state'),
                      '启动 SONIC 控制循环…', 20)
        self.wait_for(lambda:'body_q_target' in self.debug_latest, '等待真实控制器反馈…', 10)
        self.publish()

    def publish(self):
        args = self.args
        motion = Motion(self.cfg['reference'],loop=args.moving and not args.once)
        self.event('motion_configured',**motion.describe())
        lo, hi = limits(self.vendor)
        editor = Editor(lo,hi,method=args.method)
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        pub.setsockopt(zmq.LINGER,0)
        pub.setsockopt(zmq.SNDHWM,2)
        pub.bind('tcp://127.0.0.1:5556')
        operator = np.zeros(29)
        operator[15],operator[18] = -.65,.6
        demo_start = None
        demo_taken = demo_released = False
        operator_last = None
        group = 'left_arm'
        b,bv,quat = motion.sample(0,False)
        frame = 0
        stream_epoch = None
        def send_hold(seconds):
            nonlocal frame
            begin = time.monotonic()
            for i in range(int(seconds/.02)):
                self.check()
                time.sleep(max(0,begin+i*.02-time.monotonic()))
                n=args.window_frames
                if stream_epoch is not None:frame=stream_frame(time.monotonic(),stream_epoch,frame)
                pub.send(pack(np.repeat(b[None,:],n,axis=0),np.zeros((n,29)),
                              np.repeat(quat[None,:],n,axis=0),frame,time.monotonic()))
                frame+=1
        try:
            send_hold(1)
            os.write(self.master,b'\n')
            self.wait_for(lambda:self.log_contains('controller','ZMQ STREAMING MODE: ENABLED'),
                          '接入自写实时动作流…', 5)
            # The controller resets its merger on Enter; begin the new stream timeline at 0.
            frame=0;stream_epoch=time.monotonic()
            self.event('stream_epoch_started',frame_index=0)
            send_hold(5)
            # Put feet onto the floor before removing the initialization spring.
            # Active experiments always run with spring AND its applied forces disabled.
            (self.run/'settle.request').touch()
            if self.cfg.get('standing_contact_release'):
                from .standing_release import wait_for_double_support
                wait_for_double_support(self, send_hold)
            else:
                settle_deadline = time.monotonic() + 8
                while True:
                    samples = (self.run/'sim.jsonl').read_text().splitlines()
                    state = json.loads(samples[-1]) if samples else {}
                    height = state.get('qpos', [0, 0, 0])[2]
                    vertical_speed = state.get('qvel', [0, 0, 0])[2]
                    if .78 <= height <= .83 and vertical_speed <= -.12:
                        self.event('settle_release_phase', height=height, vertical_speed=vertical_speed)
                        break
                    if time.monotonic() >= settle_deadline:
                        raise RuntimeError(f'No stable spring-release phase: height={height:.3f}, vz={vertical_speed:.3f}')
                    send_hold(.1)
            (self.run/'drop.request').touch()
            self.wait_for(lambda:self.log_contains('sim','SPRING_REMOVED'),
                          '落脚后解除初始化悬挂…',10)
            send_hold(3)
            target=getattr(motion,'settled_q',None)
            if target is not None:
                initial=b.copy();delta=target-initial;duration=5.;begin=time.monotonic()
                self.event('standing_reference_ramp_start',duration_s=duration,initial_q=initial.tolist(),target_q=target.tolist())
                with (self.run/'preparation.jsonl').open('w',buffering=1) as preparation:
                    for k in range(251):
                        self.check();time.sleep(max(0,begin+k*.02-time.monotonic()))
                        elapsed=time.monotonic()-begin;future=elapsed+.02*np.arange(args.window_frames);u=np.clip(future/duration,0,1)
                        alpha=u**3*(10-15*u+6*u*u);speed=30*u*u*(1-u)**2/duration
                        rq=initial[None,:]+alpha[:,None]*delta;rv=speed[:,None]*delta
                        frame=stream_frame(time.monotonic(),stream_epoch,frame)
                        pub.send(pack(rq,rv,np.repeat(quat[None,:],args.window_frames,axis=0),frame,time.monotonic()))
                        preparation.write(json.dumps(dict(t=time.monotonic(),frame_index=frame,q=rq[0].tolist(),dq=rv[0].tolist()))+'\n');frame+=1
                motion.q[:]=target;motion.dq[:]=0;b=target.copy();bv=np.zeros(29)
                self.event('standing_reference_ramp_complete',final_q=b.tolist());send_hold(3)
                from .standing_release import wait_for_double_support
                wait_for_double_support(self,send_hold,stable_seconds=.5)
            if '"kind": "fall"' in (self.run/'physics_events.jsonl').read_text():
                raise RuntimeError('Fall during initialization; active trial not started')
            self.active_start = time.monotonic()
            self.phase = 'running'
            if args.exercise_viewer:
                self.viewer_test_thread=threading.Thread(target=self.exercise_viewer,daemon=True)
                self.viewer_test_thread.start()
            if args.window_frames<47:
                print('注意：窗口少于 SONIC 关节模式所需的未来参考，会产生缓冲等待延迟。',flush=True)
            if args.exercise_api:
                self.api_thread=threading.Thread(target=self.exercise_api,daemon=True)
                self.api_thread.start()
            if args.exercise_walking:
                self.walking_test_thread=threading.Thread(target=self.exercise_walking,daemon=True)
                self.walking_test_thread.start()
            if args.scenario == 'demo':
                demo_start = self.active_start
            print('闭环运行中：SONIC → MuJoCo 实际动力学；50Hz 发布编辑参考。',flush=True)
            next_tick = self.active_start
            tick = 0
            feedback_required_since = None
            feedback_reacquired = False
            while args.duration <= 0 or time.monotonic()-self.active_start < args.duration:
                self.check()
                now=time.monotonic()
                if now < next_tick:
                    time.sleep(next_tick-now)
                stamp=time.monotonic()
                lateness=max(0.,stamp-next_tick)
                # Do not burst stale references after a WSL scheduling stall.
                next_tick = (stamp if lateness > .1 else next_tick)+.02
                source_frame=tick if args.moving else 0
                b,bv,quat=motion.sample(source_frame,args.moving)
                stopped=False
                if self.dashboard:
                    for _ in range(64):
                        try:
                            command=self.dashboard.commands.get_nowait()
                        except queue.Empty:
                            break
                        try:
                            action=command['action']
                            if action=='stop':
                                stopped=True
                                break
                            if action=='operator':
                                if demo_start is None:
                                    operator=np.array(command['q'],dtype=float)
                                    operator_last=command['received_t']
                            elif action=='takeover':
                                if demo_start is not None:
                                    raise ValueError('Wait for the prerecorded demo to finish')
                                if editor.state!='automatic':
                                    raise ValueError('已在接管中时直接拖动滑块；如需重新接管，请先释放并等待恢复')
                                if 'q' in command:
                                    # Capture the browser's click-time pose atomically with the anchor.
                                    operator=np.asarray(command['q'],dtype=float).copy()
                                    operator_last=command['received_t']
                                editor.method=command.get('method',editor.method)
                                group=command.get('group',group)
                                editor.takeover(b,operator,group,target_mode=command.get('target_mode'))
                            elif action=='release':
                                editor.release(b,bv)
                            elif action=='demo':
                                if editor.state!='automatic':
                                    raise ValueError('Release the current intervention first')
                                editor.method=command.get('method',editor.method)
                                group='left_arm'
                                demo_start=stamp
                                demo_taken=demo_released=False
                            self.event('command',command=command, consumed_t=stamp)
                            if action!='operator':
                                self.command_error=None
                                self.last_control_result=dict(id=command.get('command_id'),action=action,
                                                              applied=True,error=None)
                                self.dashboard.complete(command.get('command_id'),self.last_control_result,dict(base_q=b.tolist(),measured_q=self.debug_latest.get('body_q_measured'),reference_anchor_q=editor.anchor.tolist() if editor.anchor is not None else None,editor_state=editor.state,run=str(self.run),phase=self.phase,error=None))
                        except (ValueError,TypeError) as e:
                            self.command_error=str(e)
                            self.last_control_result=dict(id=command.get('command_id'),action=command.get('action'),
                                                          applied=False,error=str(e))
                            self.event('command_rejected',command=command,error=str(e))
                            self.dashboard.complete(command.get('command_id'),self.last_control_result)
                if stopped:
                    break
                if demo_start is not None:
                    demo_elapsed=stamp-demo_start
                    operator=np.zeros(29)
                    operator[15],operator[18]=-.65,.6
                    if demo_elapsed>=2 and not demo_taken:
                        editor.takeover(b,operator,'left_arm')
                        self.event('takeover',method=editor.method,group='left_arm',source_frame=source_frame,consumed_t=stamp)
                        demo_taken=True
                    if demo_taken:
                        phase=np.clip((demo_elapsed-2)/2.,0.,1.)
                        operator[15]-=args.amplitude*float(.5-.5*np.cos(np.pi*phase))
                        operator[18]+=.5*args.amplitude*float(.5-.5*np.cos(np.pi*phase))
                    if demo_elapsed>=6 and not demo_released:
                        editor.release(b,bv)
                        self.event('release')
                        demo_released=True
                    if demo_elapsed>=8:
                        demo_start=None
                        operator_last=None
                elif operator_last and stamp-operator_last>1 and editor.state=='active':
                    editor.release(b,bv)
                    self.event('operator_timeout_release',age_s=stamp-operator_last)
                    operator_last=None
                before=time.perf_counter()
                q,dq=editor.step(b,bv,operator)
                window_q,window_dq,window_quat=[q],[dq],[quat]
                if args.window_frames>1:
                    # Reference future is known, future operator motion is explicitly held.
                    forecast=copy.deepcopy(editor)
                    for ahead in range(1,args.window_frames):
                        fb,fv,fquat=motion.sample(source_frame+ahead,args.moving)
                        fq,fdq=forecast.step(fb,fv,operator)
                        window_q.append(fq);window_dq.append(fdq);window_quat.append(fquat)
                edit_ms=(time.perf_counter()-before)*1000
                frame=stream_frame(time.monotonic(),stream_epoch,frame)
                pub.send(pack(window_q,window_dq,window_quat,frame,stamp))
                row=dict(t=stamp,sent_t=time.monotonic(),frame_index=frame,source_frame=source_frame,
                         state=editor.state,method=editor.method,target_mode=editor.target_mode,group=group,base_q=b.tolist(),
                         operator_q=operator.tolist(),q=q.tolist(),dq=dq.tolist(),
                         edit_ms=edit_ms,lateness_ms=lateness*1000,
                         clipped=editor.clipped,rate_limited=editor.rate_limited)
                self.logs['published'].write(json.dumps(row)+'\n')
                if self.dashboard and tick%5==0:
                    measured=self.debug_latest.get('body_q_measured')
                    tracking=float(np.sqrt(np.mean((q-measured)**2))) if measured else None
                    self.dashboard.update(phase=self.phase,editor_state=editor.state,
                        elapsed=stamp-self.active_start,method=editor.method,group=group,
                        source_frame=source_frame,base_q=b.tolist(),edited_q=q.tolist(),
                        measured_q=measured,tracking_rmse_rad=tracking,edit_ms=edit_ms,
                        base_height_m=self.physics_latest.get('qpos',[None,None,None])[2],
                        viewer_status=('headless' if args.headless else
                                       'closed' if self.children['viewer'].poll() is not None else 'running'),
                        input_mode='demo' if demo_start is not None else 'manual',
                        motion_mode='cyclic' if args.moving and motion.loop else 'once' if args.moving else 'standing',
                        gait_cycle=motion.cycle_index(source_frame),
                        clip_finished=bool(args.moving and not motion.loop and source_frame>=len(motion.q)-1),
                        demo_remaining_s=max(0.,8-(stamp-demo_start)) if demo_start is not None else 0.,
                        selected_joints=np.flatnonzero(editor.mask).tolist(),
                        operator_anchor_q=editor.operator_anchor.tolist() if editor.operator_anchor is not None else None,
                        reference_anchor_q=editor.anchor.tolist() if editor.anchor is not None else None,
                        last_command=self.last_control_result,
                        run=str(self.run),error=self.command_error)
                frame+=1;tick+=1
                # Any reset during the active experiment invalidates the trial.
                events=(self.run/'physics_events.jsonl').read_text()
                if '"kind": "fall"' in events:
                    raise RuntimeError('MuJoCo recorded a fall/reset; trial marked failed, logs preserved')
                feedback_required = editor.state in ('active', 'releasing')
                if not feedback_required:
                    feedback_required_since = None
                    feedback_reacquired = False
                else:
                    if feedback_required_since is None:
                        feedback_required_since = stamp
                        feedback_reacquired = self.debug_time >= stamp
                    if not feedback_reacquired and self.debug_time >= feedback_required_since:
                        feedback_reacquired = True
                        self.event('controller_feedback_reacquired_after_takeover',
                                   delay_s=stamp-feedback_required_since)
                    if feedback_reacquired and stamp-self.debug_time > 1.:
                        raise RuntimeError('No fresh SONIC feedback for >1 second during active edit/release')
                    if not feedback_reacquired and stamp-feedback_required_since > .5:
                        raise RuntimeError('No new SONIC feedback within 0.5 seconds after takeover')
            self.active_end=time.monotonic()
            self.phase='completed'
        finally:
            pub.close(linger=0)
            ctx.term()

    def close(self):
        self.active_end=self.active_end or time.monotonic()
        self.done.set()
        viewer=self.children.get('viewer')
        if viewer and viewer.poll() is None:
            # A test or a stuck window must not prevent cleanup of its process group.
            try:
                os.killpg(viewer.pid,signal.SIGCONT)
            except ProcessLookupError:
                pass
        # Stop physics FIRST: never count uncontrolled shutdown motion as a trial.
        for name in ('sim','controller','viewer'):
            p=self.children.get(name)
            if p and p.poll() is None:
                try:
                    os.killpg(p.pid,signal.SIGINT)
                except ProcessLookupError:
                    pass
        for p in self.children.values():
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGTERM)
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait()
        for name in ('monitor_thread','debug_thread','api_thread','viewer_test_thread','walking_test_thread'):
            t=getattr(self,name,None)
            if t:
                t.join(timeout=4)
        if self.master is not None:
            os.close(self.master)
        if self.dashboard:
            self.dashboard.close()
        for f in self.logs.values():
            f.close()
        (self.run/'metadata.json').write_text(json.dumps(self.metadata(),indent=2)+'\n')
        if self.lock:
            self.lock.close()


def run_session(args):
    session=Session(args)
    try:
        session.start()
    except KeyboardInterrupt:
        session.phase='interrupted'
    except Exception as e:
        session.error=str(e)
        session.phase='failed'
        print(f'运行失败：{e}',flush=True)
    finally:
        session.close()
    from .analyze import analyze
    metrics=analyze(session.run)
    print(json.dumps(metrics,indent=2,ensure_ascii=False),flush=True)
    return 0 if metrics.get('verified') else 1


def smooth_replay(seconds):
    s=np.clip(seconds/2.,0.,1.)
    return .5-.5*np.cos(np.pi*s)
