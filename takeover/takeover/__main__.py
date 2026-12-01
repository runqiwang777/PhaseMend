import argparse
from pathlib import Path


def main():
    import math
    p=argparse.ArgumentParser(description='G1 + pretrained SONIC + reference-anchored takeover')
    sub=p.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run',help='Run the actual physics/controller closed loop')
    run.add_argument('--headless',action='store_true')
    run.add_argument('--web',action='store_true',help='Serve localhost control panel')
    run.add_argument('--port',type=int,default=8765)
    run.add_argument('--duration',type=float,default=12,help='Active seconds; 0 = until stopped')
    run.add_argument('--scenario',choices=['baseline','demo','interactive'],default='demo')
    run.add_argument('--method',choices=['absolute','incremental','smooth','bounded'],default='bounded')
    run.add_argument('--moving',action='store_true',help='Walk continuously using a closed gait cycle')
    run.add_argument('--once',action='store_true',help='With --moving, play the original clip once instead')
    run.add_argument('--amplitude',type=float,default=.2,help='Replay shoulder edit amplitude (rad)')
    run.add_argument('--window-frames',type=int,default=51,
                     help='Future reference window (51 matches SONIC joint-mode lookahead); operator held')
    run.add_argument('--exercise-api',action='store_true',help='Exercise live HTTP takeover/release/timeout in real physics')
    run.add_argument('--exercise-viewer',action='store_true',
                     help='Regression: pause the display process for 2s while physics keeps running')
    run.add_argument('--exercise-walking',action='store_true',
                     help='After 12s, test repeated arm takeovers while gait and actual walking continue')
    analyze=sub.add_parser('analyze')
    analyze.add_argument('directory',type=Path)
    sub.add_parser('doctor')
    a=p.parse_args()
    if a.command=='run':
        if (not 1<=a.window_frames<=51 or not math.isfinite(a.amplitude) or a.amplitude<0
                or not math.isfinite(a.duration) or a.duration<0):
            p.error('Invalid window, amplitude, or duration')
        if a.scenario=='interactive' and not a.web:
            p.error('Interactive scenario requires --web')
        if a.exercise_api and (not a.web or a.scenario!='interactive' or a.duration<12):
            p.error('--exercise-api requires --web --scenario interactive --duration >=12')
        if a.exercise_viewer and (a.headless or a.duration<12):
            p.error('--exercise-viewer requires a window and --duration >=12')
        if a.once and not a.moving:
            p.error('--once requires --moving')
        if a.exercise_walking and (not a.moving or a.once or not a.web
                                  or a.scenario!='interactive' or a.duration<30 or a.exercise_api):
            p.error('--exercise-walking requires --moving --web --scenario interactive --duration >=30; omit --once/--exercise-api')
        from .session import run_session
        raise SystemExit(run_session(a))
    elif a.command=='analyze':
        import json
        from .analyze import analyze
        print(json.dumps(analyze(a.directory),indent=2,ensure_ascii=False))
    else:
        from .doctor import main
        main()


if __name__=='__main__':
    main()
