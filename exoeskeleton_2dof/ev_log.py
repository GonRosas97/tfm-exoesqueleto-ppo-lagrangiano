import csv, os, torch
from omnisafe.algorithms.on_policy.base.policy_gradient import PolicyGradient
_orig = PolicyGradient._update
def _update(self):
    get = self._buf.get
    def get_ev():
        data = get()
        with torch.no_grad():
            v = self._actor_critic.reward_critic(data['obs'])[0]
            y = data['target_value_r']
            ev = 1 - torch.var(y - v) / torch.var(y)
        with open(os.environ["EV_CSV"], "a", newline="") as f:
            csv.writer(f).writerow([float(ev)])
        return data
    self._buf.get = get_ev
    try:
        _orig(self)
    finally:
        self._buf.get = get
PolicyGradient._update = _update
