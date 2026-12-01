"""Opt-in D1 release gate: require sustained measured double support."""
import json
import time
import numpy as np


def wait_for_double_support(session, send_hold, timeout=12., stable_seconds=.25):
    deadline=time.monotonic()+timeout
    stable_since=None
    latest={}
    while time.monotonic()<deadline:
        lines=(session.run/'sim.jsonl').read_text().splitlines()
        state=None
        for line in reversed(lines[-4:]):
            try:state=json.loads(line);break
            except json.JSONDecodeError:continue
        now=time.monotonic()
        if state is not None:
            z=float(state['qpos'][2]);vz=float(state['qvel'][2])
            angular_speed=float(np.linalg.norm(state['qvel'][3:6]))
            latest=dict(height=z,vertical_speed=vz,angular_speed=angular_speed,
                        contact=state['foot_contact'],state_age_s=now-state['t'])
            good=(all(state['foot_contact'].values()) and .74<=z<=.84 and abs(vz)<.08
                  and angular_speed<.6 and now-state['t']<.15)
            stable_since=now if good and stable_since is None else stable_since if good else None
            if stable_since is not None and now-stable_since>=stable_seconds:
                session.event('double_support_release_gate',stable_seconds=now-stable_since,**latest)
                return
        send_hold(.1)
    raise RuntimeError(f'No sustained double-support release state: {latest}')
