"""Forecasters behind one skill engine (dynfield's L). A forecaster turns the images so far into a future track; everything else is shared.
L, L2: constant velocity from 4 / 2 images. K: L's forecast, always careful (dynfield). CA: constant acceleration, as KRA 2611.41679 and AHEAD 2606.02486 extrapolate, fitted to the last 4 images.
MAP: the velocity last seen at this place (a map of dynamics, built online). R: replay the track that followed the most similar earlier piece of track. RS (ours): the place of a change from the precedent, the pace from the object itself. RF (ours): RS, but hold the push while the precedents disagree about where the plate will be (a fork ahead). Rown: R with the object's own past only. X: true future (expert).
With the LLM (judge.py): Q trusts a precedent as the LLM says: yes; no (ignore it); unknown (it may also go straight on: hold the push while that matters). Qblind: the LLM without the image. W: always unknown."""
import numpy as np

from spark_bench.dynfield import policy as D
from spark_bench.dynfield.policy import DT, LAT, RELEASE, LOOK, VMAX

P_ = LAT * DT                  # image period
AHEAD = np.arange(0, 6.01, DT)
WIN = 10                       # images compared at most
NEAR = .03                     # m, how far off the earlier track may lie
PASSED = .01                   # m, uncertain precedent: 'it turns' is dropped once the object is this far past the turn, 'it goes straight on' once it is this far off its line
SAME = .007                    # m rms, how well its shape must fit (SAM3 error is about 3 mm)


def interp(t, tr):
    return np.stack([np.interp(t, tr[:, 0], tr[:, i]) for i in (1, 2)], -1)


class Belief(D.Belief):
    def __init__(self, method):
        super().__init__(True, True, False)
        self.method, self.window, self.cache = method, 2 if method == 'L2' else D.WINDOW, {}
        self.target = self.truth = None                         # X only
        self.paces = np.arange(.6, 1.61, .1) if method in ('RS', 'RF', 'W', 'Q', 'Qblind') else [1.]      # speed relative to the precedent
        self.options = {}
        self.trust = {}                                         # precedent -> what the LLM said
        self.used = []                                          # R: (step, object, whose track, its time)

    def track(self, o):
        """Images of o as (time, x, y), without what the fingers did."""
        return np.array([(k * DT, *(p - (self.E[k] if o == D.C else 0))) for k, p in self.obs[o]])

    def future(self, o):
        """Displacement from the last image on, at every AHEAD."""
        key = (o, len(self.obs[o]), self.obs[o][-1][0])
        if self.cache.get(o, (None,))[0] != key:
            self.cache[o] = key, getattr(self, 'f_' + self.method)(o, self.track(o))
        return self.cache[o][1]

    def f_CA(self, o, h):
        h = h[-self.window:]
        if len(h) < 3:
            return AHEAD[:, None] * self.fit(o, self.obs[o])
        c = np.polyfit(h[:, 0] - h[-1, 0], h[:, 1:], 2)
        return AHEAD[:, None] * c[1] + AHEAD[:, None] ** 2 * c[0]

    def f_MAP(self, o, h):
        v, x, out = self.fit(o, self.obs[o]), h[-1, 1:], [np.zeros(2)]
        seen = [(a[1:], (b[1:] - a[1:]) / (b[0] - a[0])) for q in self.obs for t in [self.track(q)] for a, b in zip(t, t[1:])]
        for _ in AHEAD[1:]:
            near = min([(np.linalg.norm(x + out[-1] - p) + .012 * (w @ v <= 0), tuple(w)) for p, w in seen if np.linalg.norm(w) > .002], default=(1,))
            if near[0] < NEAR:                                  # same heading preferred by 1.2 cm; where something stood still there is no direction: drive on
                v = np.array(near[1])
            out.append(out[-1] + v * DT)
        return np.array(out)

    def f_R(self, o, h, others=True):
        """Best earlier piece: smallest shape error + offset over the last WIN images. Its continuation, then constant velocity."""
        out, best = AHEAD[:, None] * self.fit(o, self.obs[o]), (np.inf,)
        self.options[o] = []                                    # one continuation per precedent
        rests = np.linalg.norm(h[-WIN:, 1:] - h[-1, 1:], axis=1).max() < .01
        straight, v = out, self.fit(o, self.obs[o])
        ahead = v / max(np.linalg.norm(v), 1e-6)
        old = h[-4, 1:] - h[-WIN:][0, 1:] if len(h) > 4 else np.zeros(2)                    # its line until a second ago
        turned = abs(np.cross(old, h[-1, 1:] - h[-WIN:][0, 1:])) > PASSED * np.linalg.norm(old)   # off that line: it did not go straight on
        for q in [] if rests else self.obs if others else [o]:
            trust = 'yes' if q == o or self.method not in ('W', 'Q', 'Qblind') else self.trust.get(q, 'unknown')
            if trust == 'no':
                continue
            t, mine = self.track(q), (np.inf,)
            back = h[-1, 0] - h[-WIN:, 0]
            for s in np.arange(t[0, 0] + P_, t[-1, 0] - DT / 2, DT):
                if q == o and np.linalg.norm(t[t[:, 0] > s, 1:] - t[-1, 1:], axis=1).max() < NEAR + np.linalg.norm(interp(s, t) - t[-1, 1:]):
                    continue                                    # its own past counts only if it has been away since
                for g in self.paces:
                    n = s - g * back >= t[0, 0] - 1e-6
                    if n.sum() < 3:
                        continue
                    e = h[-WIN:][n, 1:] - interp(s - g * back[n], t)
                    if trust == 'unknown' and e[-1] @ ahead > PASSED:
                        continue
                    off, rms = np.linalg.norm(e.mean(0)), np.sqrt(((e - e.mean(0)) ** 2).sum(1).mean())
                    if off < NEAR and rms < SAME and off + rms < mine[0]:
                        mine = off + rms, q, s, g
            if mine[0] < np.inf:
                self.options[o].append(self.replay(t, mine[2], mine[3], q == o))
                if trust == 'unknown' and not turned:
                    self.options[o].append(straight)
            if mine[0] < best[0]:
                best = mine
                out = self.replay(t, mine[2], mine[3], q == o)
        if best[0] < np.inf:
            self.used.append((len(self.E) - 1, o, best[1], round(float(best[2]), 2), float(best[3])))
        return out

    def replay(self, t, s, g, own):
        """What track t did after time s, at pace g; past its end: its own lap again, or straight on."""
        a, lap = g * AHEAD, t[-1, 0] - s
        if own:
            return interp(s + a % lap, t) - interp(s, t) + (a // lap)[:, None] * (t[-1, 1:] - interp(s, t))
        v = (t[-1, 1:] - t[-2, 1:]) / (t[-1, 0] - t[-2, 0])
        return interp(s + a, t) - interp(s, t) + np.maximum(0, a - lap)[:, None] * v

    f_RF = f_RS = f_W = f_Q = f_Qblind = f_R

    def disagree(self, o, ahead):
        """Largest distance between the places where the precedents were, that far ahead."""
        self.future(o)
        a = (len(self.E) - 1 - self.obs[o][-1][0]) * DT + ahead
        x = [np.array([np.interp(a, AHEAD, f[:, i]) for i in (0, 1)]) for f in self.options[o]]
        return max((np.linalg.norm(p - q) for p in x for q in x), default=0)

    def f_Rown(self, o, h):
        return self.f_R(o, h, False)

    def at(self, o, ahead=0.):
        if self.method in ('L', 'L2', 'K') or (self.method == 'X' and o != self.target):
            return super().at(o, ahead)
        k, x = self.obs[o][-1]
        now = len(self.E) - 1
        rob = self.E[now] - self.E[k] if o == D.C else 0
        if self.method == 'X':
            return self.truth((now - 1) * DT + ahead) + (self.E[now] if o == D.C else 0)
        f = self.future(o)
        a = (now - k) * DT + ahead
        return x + rob + np.array([np.interp(a, AHEAD, f[:, i]) for i in (0, 1)])

    def vel(self, o):
        if self.method in ('L', 'L2', 'K') or (self.method == 'X' and o != self.target):
            return super().vel(o)
        return (self.at(o, .1) - self.at(o)) / .1


class Policy(D.Policy):
    def __init__(self, method, skill, obstacles, offset):
        super().__init__('K' if method == 'K' else 'L2' if method == 'L2' else 'L', skill, obstacles, offset)
        self.b = Belief(method)

    def aim(self, ee, ph):
        """Where the object still has to go, read from the forecast at the moment the skill ends. For constant velocity this is dynfield's formula."""
        b, x = self.b, self.b.at(D.C)
        wait = np.linalg.norm(ee[:2] - x) / VMAX * (ph == 'hover') + max(0, ee[2] - D.PUSH_Z) / .15
        rest = RELEASE + LOOK * (self.stroke == 'look')
        r0 = b.at(D.P, rest + wait) + self.offset - x - b.vel(D.C) * (rest + wait)
        r = b.at(D.P, rest) + self.offset - x - b.vel(D.C) * rest
        for _ in range(10):
            L = np.linalg.norm(r) + .025
            stroke = (L - .047) / .15 + np.log((.14 + .01) / (.012 + .01)) / 3
            r = r0 + b.at(D.P, rest + wait + stroke) - b.at(D.P, rest + wait)
        return r

    def push(self, ee):
        before, out = self.phase, super().push(ee)
        if self.b.method in ('RF', 'W', 'Q', 'Qblind') and (before, self.phase) == ('hover', 'descend'):
            T = .3 + np.linalg.norm(self.aim(ee, 'descend')) / .15 + .6 + RELEASE          # dynfield's estimate of the time to the end
            if self.b.disagree(D.P, T) > D.TOL['push']:
                self.go('hover')
        return out
