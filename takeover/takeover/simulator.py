"""Launch official physics unchanged; instrument actual state and spring removal."""
import json
import os
import runpy
import sys
import time
from pathlib import Path
import mujoco
from .runtime import config
from .state_mailbox import StateWriter


def main():
    run = Path(os.environ['TAKEOVER_RUN'])
    vendor = Path(config()['vendor'])
    sys.path.insert(0, str(vendor))
    from gear_sonic.utils.mujoco_sim import base_sim
    original_init = base_sim.BaseSimulator.__init__
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.viewer_dt = .05  # WSLg software rendering: 20 Hz, physics remains 200 Hz.
    base_sim.BaseSimulator.__init__ = init
    original_step = base_sim.DefaultEnv.sim_step
    original_fall = base_sim.DefaultEnv.check_fall
    steps = 0
    settling = False
    contact_initialization = os.environ.get('D1_CONTACT_INITIALIZATION') == '1'
    settle_height = .78 if contact_initialization else .82
    state_writer = None
    state_log = (run / 'sim.jsonl').open('w', buffering=1)
    event_log = (run / 'physics_events.jsonl').open('w', buffering=1)
    def event(kind, **kw):
        event_log.write(json.dumps(dict(t=time.monotonic(), kind=kind, **kw)) + '\n')
    def check_fall(self):
        if self.mj_data.qpos[2] < .2:
            event('fall', sim_time=float(self.mj_data.time), height=float(self.mj_data.qpos[2]))
        return original_fall(self)
    def step(self):
        nonlocal steps, settling, state_writer
        settle_request = run / 'settle.request'
        if settle_request.exists():
            settle_request.unlink()
            settling = True
            self.elastic_band.point = self.elastic_band.point.astype(float)
            if contact_initialization:
                self.elastic_band.kd_ang = 10.
                self.elastic_band.kp_ang = 100.
            event('lowering_for_initialization', target_height=settle_height,
                  angular_damping=float(self.elastic_band.kd_ang), angular_stiffness=float(self.elastic_band.kp_ang))
        if settling and self.elastic_band and self.elastic_band.enable:
            self.elastic_band.point[2] = max(settle_height, float(self.elastic_band.point[2]) - .1*self.sim_dt)
        request = run / 'drop.request'
        if request.exists():
            request.unlink()
            if self.elastic_band and self.elastic_band.enable:
                self.elastic_band.MujuocoKeyCallback(57)
            event('spring_removed', enabled=bool(self.elastic_band.enable))
            print('SPRING_REMOVED', flush=True)
        result = original_step(self)
        steps += 1
        if state_writer is None:
            state_writer = StateWriter(run / 'viewer_state.bin', self.mj_model.nq,
                                       self.mj_model.nv, self.mj_model.nu)
        if steps % 10 == 0:
            state_writer.publish(self.mj_data.qpos, self.mj_data.qvel,
                                 self.mj_data.ctrl, float(self.mj_data.time))
        if steps % 4 == 0:
            feet, contact = {}, {'left': False, 'right': False}
            for side in contact:
                bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY,
                                       side + '_ankle_roll_link')
                if bid >= 0:
                    feet[side] = self.mj_data.xpos[bid].tolist()
                    for c in self.mj_data.contact:
                        b1, b2 = self.mj_model.geom_bodyid[[c.geom1, c.geom2]]
                        if (b1 == bid and b2 == 0) or (b2 == bid and b1 == 0):
                            contact[side] = True
            state_log.write(json.dumps(dict(t=time.monotonic(), sim_time=float(self.mj_data.time),
                qpos=self.mj_data.qpos.tolist(), qvel=self.mj_data.qvel.tolist(),
                ctrl=self.mj_data.ctrl.tolist(), spring=bool(self.elastic_band.enable),
                external_force=self.mj_data.xfrc_applied[self.band_attached_link].tolist(),
                feet=feet, foot_contact=contact)) + '\n')
        return result
    base_sim.DefaultEnv.check_fall = check_fall
    base_sim.DefaultEnv.sim_step = step
    # Physics always has no window: no viewer.sync(), GUI lock, or is_running() on this path.
    sys.argv = ['run_sim_loop.py', '--interface', os.environ.get('PHASEMEND_DDS_INTERFACE', 'lo'), '--no-enable-onscreen']
    try:
        runpy.run_module('gear_sonic.scripts.run_sim_loop', run_name='__main__')
    finally:
        if state_writer is not None:
            state_writer.close()
        state_log.close()
        event_log.close()


if __name__ == '__main__':
    main()
