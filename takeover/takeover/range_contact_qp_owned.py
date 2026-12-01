"""Double-support inverse dynamics QP. Independent baseline, not pure SONIC.

Variables: generalized acceleration, all motor torques, two ankle wrenches.
Hard constraints: floating-base dynamics, fixed-foot acceleration, torque limits,
positive normal forces, friction pyramid, measured sole CoP and yaw-moment bounds.
Soft tasks: COM support-center, base orientation/height, measured-anchor arm edits.
"""
import json,time,os
from pathlib import Path
import numpy as np,mujoco,osqp
from scipy import sparse
from scipy.spatial.transform import Rotation

class ContactQP:
 def __init__(self,m,d,limit,reference):
  self.m=m;self.d=d;self.nv=m.nv;self.nu=m.nu;self.n=self.nv+self.nu+12
  self.limit=np.array(limit);self.jids=m.actuator_trnid[:,0].copy();self.qa=m.jnt_qposadr[self.jids];self.va=m.jnt_dofadr[self.jids]
  assert m.nv==49 and m.nu==43 and np.all(m.actuator_gear[:,0]==1.)
  from takeover.motion import NAMES
  self.body_act=np.array([int(np.flatnonzero(self.jids==m.joint(n).id)[0]) for n in NAMES])
  self.anchor=d.qpos[self.qa].copy();self.desired=self.anchor.copy();self.vdes=np.zeros(self.nu);self.reference=np.array(reference).copy();self.qrange=m.jnt_range[self.jids]
  self.root=d.qpos[:7].copy();self.rootR=Rotation.from_quat(self.root[[4,5,6,3]]).as_matrix();self.begin=float(d.time)
  self.feet=[m.body(s+'_ankle_roll_link').id for s in ['left','right']];self.footpos=d.xpos[self.feet].copy();self.footrot=d.xmat[self.feet].reshape(2,3,3).copy()
  self.bounds=[];centers=[]
  for i,b in enumerate(self.feet):
   points=[]
   for c in d.contact:
    bodies=m.geom_bodyid[[c.geom1,c.geom2]]
    if b in bodies and 0 in bodies and c.dist<.002:points.append(c.pos.copy())
   if len(points)<3:raise ValueError('QP entry requires >=3 sole contacts per foot')
   points=np.array(points);local=(points-self.footpos[i])@self.footrot[i]
   lo=local.min(axis=0);hi=local.max(axis=0)
   if hi[0]-lo[0]<.10 or hi[1]-lo[1]<.03:raise ValueError('Insufficient measured sole support span')
   self.bounds.append([lo[0]+.006,hi[0]-.006,lo[1]+.006,hi[1]-.006,float(local[:,2].mean())]);centers.append(points.mean(axis=0))
  self.support_center=np.mean(centers,axis=0)[:2];self.com_entry=d.subtree_com[0,:2].copy();self.previous_com_J=None;self.last_sim=None;self.last_tau=np.zeros(self.nu);self.solver=None;self.last_ref_wall=None;self.previous_target=None
  self.S=np.zeros((self.nv,self.nu));self.S[self.va,np.arange(self.nu)]=1.
  self.last_info=None

 def target(self,ref):
  goal=self.anchor.copy();bodygoal=self.anchor[self.body_act].copy();bodygoal[15:]+=np.array(ref)[15:]-self.reference[15:];goal[self.body_act]=bodygoal
  goal=np.clip(goal,self.qrange[:,0]+.01,self.qrange[:,1]-.01)
  step=np.clip(goal-self.desired,-.01,.01);self.desired+=step;self.vdes=.7*self.vdes+.3*step/.02

 def solve(self):
  m,d=self.m,self.d;begin=time.perf_counter()
  if self.last_sim is not None and d.time-self.last_sim<.0099:return self.last_tau,self.last_info,False
  mujoco.mj_forward(m,d)
  dt=float(d.time-self.last_sim) if self.last_sim is not None else .01;self.last_sim=float(d.time)
  nv,nu,n=self.nv,self.nu,self.n;M=np.empty((nv,nv));mujoco.mj_fullM(m,M,d.qM);h=d.qfrc_bias.copy()-d.qfrc_passive;J=[];contact_rhs=[]
  foot_errors=[]
  for i,b in enumerate(self.feet):
   jp=np.zeros((3,nv));jr=jp.copy();dp=jp.copy();dr=jp.copy();mujoco.mj_jacBody(m,d,jp,jr,b);mujoco.mj_jacDot(m,d,dp,dr,d.xpos[b],b)
   jac=np.vstack([jp,jr]);jdot=np.vstack([dp,dr]);rot=d.xmat[b].reshape(3,3);poserr=self.footpos[i]-d.xpos[b];orierr=Rotation.from_matrix(self.footrot[i]@rot.T).as_rotvec();err=np.r_[poserr,orierr]
   gains=np.array([200.]*3+[100.]*3);damp=np.array([28.]*3+[20.]*3);contact_rhs.append(gains*err-damp*(jac@d.qvel)-jdot@d.qvel);J.append(jac);foot_errors.append(float(np.linalg.norm(poserr)))
  J=np.vstack(J);contact_rhs=np.concatenate(contact_rhs)
  # Quadratic acceleration tasks.
  P=np.eye(n)*1e-6;q=np.zeros(n)
  def task(A,b,weight):
   nonlocal P,q
   weights=np.broadcast_to(np.asarray(weight),(len(b),));P[:nv,:nv]+=A.T@(weights[:,None]*A);q[:nv]-=A.T@(weights*np.asarray(b))
  A=np.zeros((nu,nv));A[np.arange(nu),self.va]=1.
  kp=np.full(nu,50.);weight=np.full(nu,.3);kp[self.body_act[15:]]=150.;weight[self.body_act[15:]]=12.;weight[self.body_act[12:15]]=.5
  acc=kp*(self.desired-d.qpos[self.qa])+2*np.sqrt(kp)*(self.vdes-d.qvel[self.va]);task(A,np.clip(acc,-60,60),weight)
  rootR=Rotation.from_quat(d.qpos[[4,5,6,3]]).as_matrix();rot_error_local=rootR.T@Rotation.from_matrix(self.rootR@rootR.T).as_rotvec()
  task(np.eye(nv)[3:6],60*rot_error_local-15*d.qvel[3:6],50.)
  task(np.eye(nv)[2:3],np.array([80*(self.root[2]-d.qpos[2])-18*d.qvel[2]]),50.)
  task(np.eye(nv)[:2],10*(self.root[:2]-d.qpos[:2])-5*d.qvel[:2],.1)
  jc=np.zeros((3,nv));mujoco.mj_jacSubtreeCom(m,d,jc,0);bias=(jc-self.previous_com_J)@d.qvel/dt if self.previous_com_J is not None else np.zeros(3);self.previous_com_J=jc.copy()
  u=np.clip((d.time-self.begin)/3.,0,1);blend=u**3*(10-15*u+6*u*u);goal_com=self.com_entry+blend*(self.support_center-self.com_entry)
  com_acc=45*(goal_com-d.subtree_com[0,:2])-14*(jc@d.qvel)[:2]-bias[:2];task(jc[:2],com_acc,500.)
  P[nv:nv+nu,nv:nv+nu]+=np.eye(nu)*.0002;q[nv:nv+nu]-=.0002*self.last_tau
  P[-12:,-12:]+=np.diag([.0001]*3+[.002]*3+[.0001]*3+[.002]*3)
  # Linear hard constraints.
  blocks=[];lower=[];upper=[]
  def constraint(A,lo,hi):blocks.append(A);lower.extend(np.broadcast_to(lo,(len(A),)));upper.extend(np.broadcast_to(hi,(len(A),)))
  constraint(np.c_[M,-self.S,-J.T],-h,-h)
  constraint(np.c_[J,np.zeros((12,nu+12))],contact_rhs,contact_rhs)
  torque=np.zeros((nu,n));torque[:,nv:nv+nu]=np.eye(nu);constraint(torque,-self.limit,self.limit)
  aa=np.zeros((nv,n));aa[:,:nv]=np.eye(nv);constraint(aa,-200.,200.)
  for i in range(2):
   # Local ankle wrench [f,tau] = blockdiag(R^T,R^T) * world wrench.
   transform=np.zeros((6,6));transform[:3,:3]=self.footrot[i].T;transform[3:,3:]=self.footrot[i].T
   loc=np.zeros((6,n));loc[:,nv+nu+6*i:nv+nu+6*i+6]=transform
   fx,fy,fz,tx,ty,tz=loc;lo_x,hi_x,lo_y,hi_y,z=self.bounds[i]
   constraint(fz[None],20.,500.)
   friction=np.array([fx-.5*fz,-fx-.5*fz,fy-.5*fz,-fy-.5*fz]);constraint(friction,-np.inf,0.)
   copx=-ty+z*fx;copy=tx+z*fy
   constraint(np.array([copx-lo_x*fz,hi_x*fz-copx,copy-lo_y*fz,hi_y*fz-copy]),0.,np.inf)
   constraint(np.array([tz-.025*fz,-tz-.025*fz]),-np.inf,0.)
  dense=np.vstack(blocks);l=np.array(lower);u=np.array(upper)
  if self.solver is None:
   # Explicit zero entries retain a fixed pattern for numeric updates.
   pmask=np.eye(n,dtype=bool);pmask[:nv,:nv]=True;pmask=np.triu(pmask);self.pmask=pmask
   row,col=np.nonzero(pmask);order=np.lexsort((row,col));self.p_rows=row[order];self.p_cols=col[order]
   mask=np.zeros(dense.shape,dtype=bool);mask[:nv,:nv]=True
   mask[self.va,nv+np.arange(nu)]=True
   for side in range(2):
    ancestors=np.r_[np.arange(6),self.va[self.body_act[6*side:6*(side+1)]]]
    wcols=np.arange(nv+nu+6*side,nv+nu+6*side+6)
    mask[np.ix_(ancestors,wcols)]=True
    mask[np.ix_(np.arange(nv+6*side,nv+6*side+6),ancestors)]=True
    start=nv+12+nu+nv+11*side;mask[np.ix_(np.arange(start,start+11),wcols)]=True
   mask[nv+12+np.arange(nu),nv+np.arange(nu)]=True
   mask[nv+12+nu+np.arange(nv),np.arange(nv)]=True
   self.amask=mask;rows,cols=np.nonzero(mask);order=np.lexsort((rows,cols));self.a_rows=rows[order];self.a_cols=cols[order]
   if np.max(np.abs(dense[~mask]))>1e-10 or np.max(np.abs(np.triu(P)[~pmask]))>1e-10:raise RuntimeError('Unrepresented QP matrix coefficient')
   Ps=sparse.csc_matrix((P[self.p_rows,self.p_cols],(self.p_rows,self.p_cols)),shape=(n,n))
   As=sparse.csc_matrix((dense[self.a_rows,self.a_cols],(self.a_rows,self.a_cols)),shape=dense.shape)
   self.solver=osqp.OSQP();self.solver.setup(P=Ps,q=q,A=As,l=l,u=u,verbose=False,eps_abs=1e-4,eps_rel=1e-4,max_iter=1000,polishing=False,check_termination=10,adaptive_rho=True)
  else:
   if np.max(np.abs(dense[~self.amask]))>1e-10 or np.max(np.abs(np.triu(P)[~self.pmask]))>1e-10:raise RuntimeError('Unrepresented QP matrix coefficient')
   self.solver.update(Px=P[self.p_rows,self.p_cols],q=q,Ax=dense[self.a_rows,self.a_cols],l=l,u=u)
  result=self.solver.solve(raise_error=False)
  if result.x is None:raise RuntimeError('Contact QP returned no solution: '+result.info.status)
  x=result.x;val=dense@x;violation=float(max(np.max(l-val),np.max(val-u),0.))
  if result.info.status_val not in [1,2] or violation>.05:raise RuntimeError('Contact QP rejected: '+result.info.status+' max constraint violation '+str(violation))
  tau=x[nv:nv+nu];self.last_tau=tau.copy();normal=[];cops=[]
  for i in range(2):
   w=x[nv+nu+6*i:nv+nu+6*i+6];f=self.footrot[i].T@w[:3];mom=self.footrot[i].T@w[3:];z=self.bounds[i][4];normal.append(float(f[2]));cops.append([float((-mom[1]+z*f[0])/f[2]),float((mom[0]+z*f[1])/f[2])])
  self.last_info=dict(sim_time=float(d.time),compute_ms=1000*(time.perf_counter()-begin),solver_status=result.info.status,solver_iter=result.info.iter,solver_time_ms=1000*result.info.solve_time,max_constraint_violation=violation,foot_position_error_m=foot_errors,com_goal_xy=goal_com.tolist(),com_xy=d.subtree_com[0,:2].tolist(),normal_N=normal,cop_local_m=cops,torque=tau.tolist(),desired_q=self.desired[self.body_act].tolist(),actual_q=d.qpos[self.qa[self.body_act]].tolist())
  return tau,self.last_info,True

def main():
 from takeover.runtime import config
 import sys
 sys.path.insert(0,str(config()['vendor']))
 from gear_sonic.utils.mujoco_sim import base_sim
 from takeover.range_impedance import tail
 orig_body=base_sim.DefaultEnv.compute_body_torques;orig_hand=base_sim.DefaultEnv.compute_hand_torques
 from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import UnitreeSdk2Bridge
 original_publish=UnitreeSdk2Bridge.PublishLowState
 def publish(self,obs):
  if getattr(self,'range_independent_owner',False):
   if obs['time']-getattr(self,'range_last_publish',-1.)<.0099:return
   self.range_last_publish=obs['time']
  return original_publish(self,obs)
 UnitreeSdk2Bridge.PublishLowState=publish

 run=Path(os.environ['TAKEOVER_RUN']);log=(run/'contact_qp.jsonl').open('w',buffering=1);controller=None;last_read=0.;ref_t=None
 def body(self):
  nonlocal controller,last_read,ref_t
  if not (run/'contact_qp_owned.request').exists():return orig_body(self)
  now=time.monotonic()
  if controller is None:
   row=tail(run/'debug.jsonl')
   if not row or 'body_q_target' not in row['data']:return orig_body(self)
   mujoco.mj_forward(self.mj_model,self.mj_data);controller=ContactQP(self.mj_model,self.mj_data,self.torque_limit,row['data']['body_q_target']);ref_t=row['t']
   # The independent QP now owns all motor torques. Nominal SONIC commands
   # remain published for observation but their subscribers are unnecessary.
   bridge=self.unitree_bridge
   for subscriber in [bridge.low_cmd_suber,bridge.left_hand_cmd_suber,bridge.right_hand_cmd_suber]:subscriber.Close()
   bridge.range_independent_owner=True
   (run/'motor_authority_handoff.json').write_text(json.dumps(dict(t=time.monotonic(),mode='independent_QP',closed_subscriptions=['rt/lowcmd','rt/dex3/left/cmd','rt/dex3/right/cmd'],nominal_state_hz=100,physics_hz=200,qp_hz=100,no_injected_wrench=True),indent=2)+'\n')
   (run/'contact_qp_anchor.json').write_text(json.dumps(dict(root=controller.root.tolist(),motor_q=controller.anchor.tolist(),reference=controller.reference.tolist(),foot_positions=controller.footpos.tolist(),support_bounds=controller.bounds,support_center=controller.support_center.tolist(),method='Independent inverse dynamics QP; SONIC body and hand torques bypassed after stable initialization'),indent=2)+'\n')
  if now-last_read>=.018:
   row=tail(run/'debug.jsonl');last_read=now
   if row and 'body_q_target' in row['data']:controller.target(row['data']['body_q_target']);ref_t=row['t']
  torque,info,updated=controller.solve()
  if updated:log.write(json.dumps(dict(t=time.monotonic(),reference_age_s=time.monotonic()-ref_t,**info))+'\n')
  return torque[self.body_joint_index-1]
 def hand(self):
  if controller is None:return orig_hand(self)
  return np.r_[controller.last_tau[self.left_hand_index-1],controller.last_tau[self.right_hand_index-1]]
 base_sim.DefaultEnv.compute_body_torques=body;base_sim.DefaultEnv.compute_hand_torques=hand
 try:
  from takeover.range_simulator import main as observed_main
  observed_main()
 finally:log.close()
if __name__=='__main__':main()
