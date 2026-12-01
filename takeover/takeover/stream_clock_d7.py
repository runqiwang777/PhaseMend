"""Stream index follows elapsed monotonic time; no stale packet bursts."""
import math
def stream_frame(now,epoch,next_index,dt=.02):
    if not all(math.isfinite(x) for x in (now,epoch,dt)) or dt<=0 or now<epoch:raise ValueError('Invalid stream clock')
    return max(next_index,int(math.floor((now-epoch)/dt+1e-7)))
