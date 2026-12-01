"""Evidence from real controller targets AND MuJoCo state, never publisher counts alone."""
import json
import re
from pathlib import Path
import numpy as np
from .motion import GROUPS


def rows(path):
    if not path.exists():
        return []
    result=[]
    with path.open() as f:
        for line in f:
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return result


def quantiles(values):
    if len(values)==0:
        return None
    return {k:float(np.percentile(values,p)) for k,p in [('p50',50),('p95',95),('max',100)]}


def analyze(directory):
    d=Path(directory)
    meta=json.loads((d/'metadata.json').read_text())
    start,end=meta.get('active_start'),meta.get('active_end')
    out=dict(phase=meta['phase'],error=meta.get('error'),run=str(d))
    if start is None:
        out['verified']=False
        (d/'metrics.json').write_text(json.dumps(out,indent=2)+'\n')
        return out
    def active(name):
        return [r for r in rows(d/name) if start<=r['t']<=end]
    published=active('published.jsonl')
    debug=[r for r in active('debug.jsonl') if 'body_q_target' in r['data']]
    sim=active('sim.jsonl')
    events=active('events.jsonl')
    falls=[r for r in active('physics_events.jsonl') if r['kind']=='fall']
    out.update(active_seconds=end-start,published_frames=len(published),debug_samples=len(debug),
               physics_samples=len(sim),fall_count=len(falls))
    if not published or not debug or not sim:
        out.update(verified=False,error=out['error'] or 'Missing actual closed-loop evidence')
    else:
        pt=np.array([r['t'] for r in published])
        q=np.array([r['q'] for r in published])
        b=np.array([r['base_q'] for r in published])
        target=np.array([r['data']['body_q_target'] for r in debug])
        measured=np.array([r['data']['body_q_measured'] for r in debug])
        z=np.array([r['qpos'][2] for r in sim])
        distances=[]
        nearest_indices=[]
        for chunk in np.array_split(target,max(1,len(target)//64)):
            dist=((chunk[:,None,:]-q[None,:,:])**2).mean(axis=2)
            distances.extend(np.sqrt(dist.min(axis=1)).tolist())
            nearest_indices.extend(dist.argmin(axis=1).tolist())
        changes=np.r_[0.,np.max(np.abs(np.diff(q,axis=0)),axis=1)]
        target_changes=np.r_[0.,np.max(np.abs(np.diff(target,axis=0)),axis=1)]
        target_lags=[(r['t']-pt[i])*1000 for r,i,err,change in zip(debug,nearest_indices,distances,target_changes)
                     if changes[i]>1e-5 and change>1e-5 and err<1e-4 and 0<=r['t']-pt[i]<2]
        cyclic=any(e['kind']=='motion_configured' and e.get('loop') for e in rows(d/'events.jsonl'))
        if cyclic:
            # Identical poses recur each gait period; nearest-pose matching aliases latency.
            target_lags=[]
        timing_text=(d/'controller.log').read_text(errors='replace')
        timings=re.findall(r'Obs: (\d+)us, Policy: (\d+)us, Obs 2 Motor Command: (\d+)us',timing_text)
        hz=(len(pt)-1)/(pt[-1]-pt[0]) if len(pt)>1 else 0
        sim_duration=sim[-1]['sim_time']-sim[0]['sim_time']
        realtime=sim_duration/(sim[-1]['t']-sim[0]['t']) if len(sim)>1 else 0
        velocity=np.diff(q,axis=0)/.02
        acceleration=np.diff(velocity,axis=0)/.02
        controlled_speed=[]
        controlled_accel=[]
        for i in range(1,len(published)):
            row=published[i]
            if row['state']=='active':
                joints=GROUPS[row['group']]
                controlled_speed.extend(np.abs(velocity[i-1,joints]).tolist())
                if i>=2 and published[i-1]['state']=='active':
                    controlled_accel.extend(np.abs(acceleration[i-2,joints]).tolist())
        base_positions=np.array([r['qpos'][:3] for r in sim])
        out.update(publish_hz=hz,debug_hz=(len(debug)-1)/(debug[-1]['t']-debug[0]['t']) if len(debug)>1 else 0,
            realtime_factor=realtime,spring_disabled=all(not s['spring'] for s in sim),
            base_height_min_m=float(z.min()),base_height_max_m=float(z.max()),
            actual_base_displacement_m=float(np.linalg.norm(base_positions[-1,:2]-base_positions[0,:2])),
            actual_base_path_length_m=float(np.linalg.norm(np.diff(base_positions[:,:2],axis=0),axis=1).sum()),
            tracking_rmse_rad=float(np.sqrt(((target-measured)**2).mean())),
            left_arm_tracking_rmse_rad=float(np.sqrt(((target[:,15:22]-measured[:,15:22])**2).mean())),
            controller_target_to_published_nearest_rmse_rad=quantiles(distances),
            target_observation_lag_ms=quantiles(target_lags),
            max_reference_edit_rad=float(np.max(np.abs(q-b))),
            left_shoulder_actual_range_rad=float(np.ptp(measured[:,15])),
            left_arm_reference_speed_max_rad_s=float(np.max(np.abs(velocity[:,15:22]))) if len(velocity) else 0,
            left_arm_reference_accel_max_rad_s2=float(np.max(np.abs(acceleration[:,15:22]))) if len(acceleration) else 0,
            intervention_selected_speed_max_rad_s=max(controlled_speed,default=0),
            intervention_selected_accel_max_rad_s2=max(controlled_accel,default=0),
            edit_compute_ms=quantiles([r['edit_ms'] for r in published]),
            physics_sample_gap_ms=quantiles(np.diff([r['t'] for r in sim])*1000),
            feedback_sample_gap_ms=quantiles(np.diff([r['t'] for r in debug])*1000),
            publish_interval_ms=quantiles(np.diff(pt)*1000),
            scheduling_lateness_ms=quantiles([r['lateness_ms'] for r in published]),
            final_editor_state=published[-1]['state'],
            controller_timing_sampled_ms={name:quantiles([int(t[i])/1000 for t in timings])
                                          for i,name in enumerate(('observation','policy','observation_to_motor'))})
        takes=[e for e in events if e['kind']=='takeover' or (e['kind']=='command' and e['command']['action']=='takeover')]
        commands=[e for e in events if e['kind']=='command' and 'received_t' in e['command']]
        if commands:
            out['http_command_queue_ms']=quantiles([(e['consumed_t']-e['command']['received_t'])*1000 for e in commands])
            delays=[]
            for e in commands:
                i=int(np.searchsorted(pt,e['consumed_t']))
                if i<len(published):
                    delays.append((published[i]['sent_t']-e['command']['received_t'])*1000)
            out['http_to_reference_publish_ms']=quantiles(delays)
        if takes:
            seam=[]
            for e in takes:
                event_time=e.get('consumed_t',e['t'])
                i=int(np.argmin(np.abs(pt-event_time)))
                if i>0:
                    offset=q-b
                    seam.append(dict(t=e['t'],reference_step_max_rad=float(np.max(np.abs(q[i]-q[i-1]))),
                                     edit_offset_step_max_rad=float(np.max(np.abs(offset[i]-offset[i-1])))))
            out['takeover_seams']=seam
        checks=dict(no_runtime_error=meta.get('error') is None,
                    actual_controller_feedback=len(debug)>=20,
                    spring_disabled=out['spring_disabled'],no_fall=len(falls)==0,
                    initialization_no_fall=not any(r['kind']=='fall' for r in rows(d/'physics_events.jsonl')),
                    spring_external_force_zero=all(np.max(np.abs(s.get('external_force',[float('inf')])))<1e-9 for s in sim),
                    realtime=.9<=realtime<=1.1,publish_rate=45<=hz<=55,
                    target_received=out['controller_target_to_published_nearest_rmse_rad']['p95']<.02)
        if meta['arguments']['scenario']=='demo' and meta['arguments']['duration']>=8:
            checks['nonzero_edit']=out['max_reference_edit_rad']>.05
            checks['measured_arm_motion']=out['left_shoulder_actual_range_rad']>.05
            checks['released']=out['final_editor_state']=='automatic'
            if out['target_observation_lag_ms']:
                checks['reference_feedback_lag_under_150ms']=out['target_observation_lag_ms']['p95']<150
        if meta['arguments']['moving']:
            checks['actual_robot_translation']=out['actual_base_displacement_m']>.5
        if meta['arguments']['method']=='bounded' and controlled_speed:
            checks['intervention_speed_limit']=out['intervention_selected_speed_max_rad_s']<=1.5+1e-6
            checks['intervention_acceleration_limit']=out['intervention_selected_accel_max_rad_s2']<=8+1e-6
        if meta['arguments'].get('exercise_api'):
            checks['api_integration']=any(e['kind']=='api_exercise_passed' for e in events)
            repeats=[e for e in events if e['kind']=='repeat_takeover_cycle_passed']
            if repeats:
                out['repeated_takeovers']=repeats
                checks['three_actual_takeovers']=len(repeats)==3
        if meta['arguments'].get('exercise_walking'):
            start_events=[e for e in events if e['kind']=='walking_takeover_test_started']
            walking_results=[]
            if start_events:
                trial_start=start_events[-1]['t']
                accepted=[e for e in events if e['t']>=trial_start and e['kind']=='command'
                          and e['command']['action']=='takeover']
                finished=[e for e in events if e['t']>=trial_start and e['kind']=='repeat_takeover_cycle_passed']
                for cycle,(take,finish) in enumerate(zip(accepted,finished),1):
                    samples=[r for r in sim if take['consumed_t']<=r['t']<=finish['t']]
                    refs=[r for r in published if take['consumed_t']<=r['t']<=finish['t']]
                    if len(samples)<2 or len(refs)<2:
                        continue
                    position=np.array([r['qpos'][:2] for r in samples])
                    legs=np.array([r['q'][:12] for r in refs])
                    bases=np.array([r['base_q'][:12] for r in refs])
                    distance=float(np.linalg.norm(position[-1]-position[0]))
                    variation=float(legs.std(axis=0).max())
                    error=float(np.max(np.abs(legs-bases)))
                    walking_results.append(dict(cycle=cycle,displacement_m=distance,
                        leg_reference_std_rad=variation,leg_reference_edit_max_rad=error,
                        passed=distance>=.4 and variation>=.05 and error<=1e-8))
            out['walking_takeovers']=walking_results
            checks['walking_during_arm_takeovers']=len(walking_results)==3 and all(r['passed'] for r in walking_results)
        if meta['arguments'].get('exercise_viewer'):
            passed=[e for e in events if e['kind']=='viewer_stall_test_passed']
            expected=sum(at+3<meta['arguments']['duration'] for at in (4.,35.,65.))
            out['viewer_stall_tests']=passed
            checks['viewer_stall_isolation']=len(passed)==expected and expected>0
        checks={k:bool(v) for k,v in checks.items()}
        out['checks']=checks
        out['verified']=all(checks.values())
    resources=rows(d/'resources.jsonl')
    if resources:
        out['resources']=dict(max_rss_mib={n:max(r['rss_mib'].get(n,0) for r in resources)
                                 for n in ('sim','controller','publisher','viewer')},
                             max_sum_rss_mib=max(sum(r['rss_mib'].values()) for r in resources),
                             min_wsl_available_mib=min(r['available_mib'] for r in resources),
                             nvml_gpu_peak_mib=max([int(r['gpu_nvml'].split(',')[0]) for r in resources if 'gpu_nvml' in r] or [0]),
                             caveat='RSS sums may double count shared pages; WSL NVML is not exact total VRAM.')
    (d/'metrics.json').write_text(json.dumps(out,indent=2)+'\n')
    report=['# 本次真实仿真运行', '', f'- 实验判定：{"通过" if out.get("verified") else "未通过"}',
            f'- 场景：{meta["arguments"]["scenario"]}；方法：{meta["arguments"]["method"]}',
            '- 基线控制器：冻结的官方 SONIC，C++ TensorRT；物理：单 G1 MuJoCo。',
            '- 操作者输入：已映射的合成关节流/本地控制面板；未验证真人捕捉或人体重定向。',
            '- 编辑耗时不等于输入到实际关节响应延迟；周期日志中的策略耗时是抽样统计。',
            '- target_observation_lag_ms 是动态且匹配明确的参考帧在反馈中出现的估计滞后；不含人体感知和机械响应。',
            '- 关节限位和速度限制不构成动态平衡或碰撞可行性的保证。', '', '```json',
            json.dumps(out,indent=2,ensure_ascii=False),'```','']
    (d/'REPORT.md').write_text('\n'.join(report))
    return out
