"""Observation-only DDS/PD/contact instrumentation around official dynamics."""
import os,json,time
from pathlib import Path
import numpy as np
import mujoco

def main():
 from takeover.runtime import config
 import sys
 sys.path.insert(0,str(config()['vendor']))
 from gear_sonic.utils.mujoco_sim import base_sim
 from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import UnitreeSdk2Bridge
 run=Path(os.environ['TAKEOVER_RUN']);f=(run/'execution.jsonl').open('w',buffering=1)
 def receive(self,msg):
  with self.low_cmd_lock:
   self.low_cmd=msg;self.low_cmd_received=True;self.new_low_cmd=True
   self.range_rx_t=time.monotonic();self.range_rx_seq=getattr(self,'range_rx_seq',0)+1
 UnitreeSdk2Bridge.LowCmdHandler=receive
 original_pd=base_sim.DefaultEnv.compute_body_torques
 original_step=base_sim.DefaultEnv.sim_step
 mixed=0;steps=0;pending=None
 def pd(self):
  nonlocal mixed,pending
  b=self.unitree_bridge;seq=getattr(b,'range_rx_seq',0);now=time.monotonic()
  result=original_pd(self)
  after=getattr(b,'range_rx_seq',0);mixed+=int(after!=seq)
  if steps%4==0:
   with b.low_cmd_lock:
    cmd=b.low_cmd;rx=getattr(b,'range_rx_t',None);cmdseq=getattr(b,'range_rx_seq',0)
   pending=dict(pd_t=now,rx_t=rx,rx_age_s=now-rx if rx else None,rx_seq=cmdseq,
    pd_seq_before=seq,pd_seq_after=after,mixed_pd_total=mixed,
    motor_q=[c.q for c in cmd.motor_cmd[:29]],motor_dq=[c.dq for c in cmd.motor_cmd[:29]],
    kp=[c.kp for c in cmd.motor_cmd[:29]],kd=[c.kd for c in cmd.motor_cmd[:29]],
    tau_ff=[c.tau for c in cmd.motor_cmd[:29]],raw_body_torque=result.tolist(),
    body_q_before=self.mj_data.qpos[self.body_joint_index+self.qpos_offset-1].tolist(),
    body_dq_before=self.mj_data.qvel[self.body_joint_index+self.qvel_offset-1].tolist())
  return result
 def step(self):
  nonlocal steps,pending
  result=original_step(self)
  if pending is not None:
   d=self.mj_data;m=self.mj_model;feet={}
   for side in ['left','right']:
    bid=m.body(side+'_ankle_roll_link').id;force=0.;cop=np.zeros(3);points=[]
    for i,c in enumerate(d.contact):
     bodies=m.geom_bodyid[[c.geom1,c.geom2]]
     if bid in bodies and 0 in bodies:
      wrench=np.zeros(6);mujoco.mj_contactForce(m,d,i,wrench)
      normal=max(0.,float(wrench[0]));force+=normal;cop+=normal*c.pos
      points.append(dict(pos=c.pos.tolist(),normal_N=normal,distance_m=float(c.dist)))
    feet[side]=dict(normal_N=force,cop_world=(cop/force).tolist() if force>1e-8 else None,points=points)
   w,x,y,z=d.qpos[3:7];tilt=float(np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1))))
   applied=d.ctrl[self.body_joint_index-1];limit=self.torque_limit[self.body_joint_index-1]
   pending.update(t=time.monotonic(),sim_time=float(d.time),root_tilt_deg=tilt,
    applied_body_torque=applied.tolist(),torque_limit=limit.tolist(),
    saturated_joints=np.flatnonzero(np.abs(pending['raw_body_torque'])>limit+1e-6).tolist(),
    feet=feet,com_world=d.subtree_com[0].tolist())
   f.write(json.dumps(pending)+'\n');pending=None
  steps+=1
  return result
 base_sim.DefaultEnv.compute_body_torques=pd
 base_sim.DefaultEnv.sim_step=step
 try:
  from takeover.simulator import main as sim_main
  sim_main()
 finally:f.close()

if __name__=='__main__':main()
