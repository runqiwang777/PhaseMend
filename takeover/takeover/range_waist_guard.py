"""Waist-only stabilization ablation; SONIC leg and arm torques unchanged.

Captures measured entry joints; holds legs/waist there. Arm increments are read
from the reference actually consumed by SONIC. Floating base remains unactuated.
Static contact inverse dynamics supplies gravity feedforward; no applied forces.
"""
import os,json,time
from pathlib import Path
import numpy as np,mujoco

def tail(path):
 try:
  with path.open('rb') as f:
   f.seek(0,2);f.seek(max(0,f.tell()-40000));lines=f.read().splitlines()
  for row in reversed(lines):
   try:return json.loads(row)
   except (ValueError,UnicodeDecodeError):pass
 except OSError:pass
 return None

def main():
 from takeover.runtime import config
 import sys
 sys.path.insert(0,str(config()['vendor']))
 from gear_sonic.utils.mujoco_sim import base_sim
 original=base_sim.DefaultEnv.compute_body_torques
 run=Path(os.environ['TAKEOVER_RUN']);log=(run/'waist_guard.jsonl').open('w',buffering=1)
 anchor=None;reference_anchor=None;target=None;last_read=0.;last_ref_t=None;iteration=0;steps=0
 kp=np.array([100,100,80,140,80,60]*2+[100,100,100]+[55,55,35,45,8,8,8]*2,float)
 kd=np.array([5,5,4,7,5,4]*2+[5,5,5]+[3,3,2,2.5,.5,.5,.5]*2,float)
 def pd(self):
  nonlocal anchor,reference_anchor,target,last_read,last_ref_t,iteration,steps
  if not (run/'waist_guard.request').exists():return original(self)
  now=time.monotonic();begin=time.perf_counter();d=self.mj_data;m=self.mj_model
  qa=self.body_joint_index+self.qpos_offset-1;va=self.body_joint_index+self.qvel_offset-1
  if anchor is None:
   row=tail(run/'debug.jsonl')
   if row is None or 'body_q_target' not in row['data']:return original(self)
   anchor=d.qpos[qa].copy();target=anchor.copy();reference_anchor=np.array(row['data']['body_q_target']);last_ref_t=row['t']
   (run/'waist_guard_anchor.json').write_text(json.dumps(dict(t=now,actual_entry_q=anchor.tolist(),reference_entry_q=reference_anchor.tolist(),kp=kp.tolist(),kd=kd.tolist(),scope='Waist-only stabilization ablation; SONIC leg and arm torques remain original',root_unactuated=True),indent=2)+'\n')
  if now-last_read>=.018:
   row=tail(run/'debug.jsonl');last_read=now
   if row is not None and 'body_q_target' in row['data']:
    last_ref_t=row['t'];delta=np.array(row['data']['body_q_target'])-reference_anchor
    goal=anchor.copy();goal[15:]=anchor[15:]+delta[15:]
    # Limit desired velocity at execution boundary, independently of input timing.
    target+=np.clip(goal-target,-.5*.02,.5*.02)
  # Same physical joint limits as the original model.
  jids=self.body_joint_index
  ranges=m.jnt_range[jids];desired=np.clip(target,ranges[:,0]+.01,ranges[:,1]-.01)
  # Build two ankle-body spatial Jacobians [linear;angular], in world axes.
  J=[]
  for side in ['left','right']:
   jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv));mujoco.mj_jacBody(m,d,jp,jr,m.body(side+'_ankle_roll_link').id);J.append(np.vstack([jp,jr]))
  J=np.vstack(J)
  # Minimum-norm static support wrench satisfying the 6 unactuated equations.
  # Bias includes gravity/Coriolis. Feedforward does not inject a base wrench.
  wrench=np.linalg.lstsq(J[:,:6].T,d.qfrc_bias[:6],rcond=1e-8)[0]
  gravity=d.qfrc_bias-J.T@wrench
  feedback=kp*(desired-d.qpos[qa])-kd*d.qvel[va]
  torque=gravity[va]+feedback
  steps+=1
  if steps%4==0:
   feet={}
   for i,side in enumerate(['left','right']):
    f=wrench[6*i:6*i+3];moment=wrench[6*i+3:6*i+6];b=m.body(side+'_ankle_roll_link').id;p=d.xpos[b];z=p[2]
    cop=p[:2]+np.array([-moment[1]-z*f[0],moment[0]-z*f[1]])/max(f[2],1e-6)
    feet[side]=dict(force_world_N=f.tolist(),moment_at_ankle_Nm=moment.tolist(),predicted_cop_world_m=cop.tolist(),friction_ratio=float(np.linalg.norm(f[:2])/max(f[2],1e-6)))
   log.write(json.dumps(dict(t=now,desired_q=desired.tolist(),actual_q=d.qpos[qa].tolist(),raw_torque=torque.tolist(),feedforward=gravity[va].tolist(),feedback=feedback.tolist(),support=feet,root_equilibrium_residual=float(np.linalg.norm(J[:,:6].T@wrench-d.qfrc_bias[:6])),reference_age_s=now-last_ref_t,compute_ms=1000*(time.perf_counter()-begin)))+'\n')
  applied=original(self)
  applied[12:15]=torque[12:15]
  return applied
 base_sim.DefaultEnv.compute_body_torques=pd
 try:
  from takeover.range_simulator import main as observed_main
  observed_main()
 finally:log.close()

if __name__=='__main__':main()
