"""Independent MuJoCo renderer of measured physics snapshots, never a DDS peer."""
import json
import os
import time
from pathlib import Path
import mujoco
import mujoco.viewer
from .runtime import config
from .state_mailbox import StateReader


def main():
    run = Path(os.environ['TAKEOVER_RUN'])
    vendor = Path(config()['vendor'])
    scene = vendor / 'gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml'
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    reader = StateReader(run / 'viewer_state.bin')
    if reader.shape != (model.nq, model.nv, model.nu):
        raise RuntimeError('Viewer model does not match the physics model')
    try:
        with mujoco.viewer.launch_passive(model, data, show_left_ui=False,
                                         show_right_ui=False) as viewer:
            viewer.cam.azimuth = 120
            viewer.cam.elevation = -30
            viewer.cam.distance = 2.0
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body('pelvis').id
            print('VIEWER_READY: measured-state display in independent process', flush=True)
            last_status = 0.
            while viewer.is_running():
                start = time.monotonic()
                snapshot = reader.read()
                if snapshot is not None:
                    with viewer.lock():
                        data.qpos[:] = snapshot['qpos']
                        data.qvel[:] = snapshot['qvel']
                        data.ctrl[:] = snapshot['ctrl']
                        data.time = snapshot['sim_time']
                        mujoco.mj_forward(model, data)
                    # WSLg can block here during a drag/minimize; only THIS process waits.
                    viewer.sync()
                    now = time.monotonic()
                    if now-last_status >= .5:
                        status = dict(t=now, state_age_s=now-snapshot['t'],
                                      sequence=snapshot['sequence'], sim_time=snapshot['sim_time'])
                        temp = run / 'viewer_status.tmp'
                        temp.write_text(json.dumps(status))
                        temp.replace(run / 'viewer_status.json')
                        last_status = now
                time.sleep(max(0., .05-(time.monotonic()-start)))
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()


if __name__ == '__main__':
    main()
