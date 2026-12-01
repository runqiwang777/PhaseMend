import numpy as np
from collections import deque
class DeliveryGuard:
    def __init__(self):self.history=deque();self.latched=False
    def observe(self,t,q,target,feedback_age,active):
        if not active:self.history.clear();return None
        if target is None or feedback_age>.2:return None
        self.history.append((t,np.array(q),np.array(target)))
        while self.history and t-self.history[0][0]>1.05:self.history.popleft()
        if len(self.history)<10 or t-self.history[0][0]<.95:return None
        a=float(np.ptp([x[1] for x in self.history],axis=0).max());b=float(np.ptp([x[2] for x in self.history],axis=0).max())
        if a>.08 and b<.002 and not self.latched:
            self.latched=True;return dict(requested_range_rad=a,decoded_range_rad=b,window_s=t-self.history[0][0])
        return None
