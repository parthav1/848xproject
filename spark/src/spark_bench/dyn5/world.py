"""One belief for all scenes: an object keeps its velocity unless something changes it. Three causes: gravity, contact, place (what an earlier object did there).
Rao-Blackwellised particle filter. A particle = one draw of the unknowns (how much speed a contact leaves, whether the object will do what an earlier one did here)
plus a Kalman filter (position, velocity) per object. Its forecast is one possible future of the whole table; images decide which futures survive."""
import numpy as np

from spark_bench.dynfield import policy as D
from spark_bench.dynfield.policy import DT, HORIZON, RELEASE, TOL, VMAX
from spark_bench.dynfield.scenes import C, LIFT, M, P, REST, TABLE_Z, W
from spark_bench.dyn2.policy import NEAR, SAME, WIN, Policy as Skills, interp

N = 300                                   # futures
AHEAD = np.arange(0, 6.71, DT)
G = 9.81
R = .003                                  # m, image error
Q = .003                                  # m/s per sqrt(s), slow change of the velocity
JUMP = .1                                 # share of the futures that allow a change without a known cause at each image, and its size in m/s
SURE, PATIENCE = .8, 200                  # act when this share of the futures agrees within the tolerance, or after this many steps of holding (10 s)
PACE = np.arange(.6, 1.61, .1)
OBJ = [C, P, W, M]
STAND = {o: h + LIFT for o, h in REST.items()}
SIZE = {C: .03, P: .066, W: .03, M: .027}  # disc radius


class World(D.Belief):
    """causes: letters g, c, p. many=False: the single nominal future (ONE). solids: (x, y, half x, half y, top z, slope along y) of the fixed things on the table."""
    method = 'world'

    def __init__(self, causes='gcp', many=True, solids=(), size=SIZE, rest=STAND, seed=0, memory=None):
        super().__init__(True, True, False)
        self.causes, self.many, self.rng = causes, many, np.random.default_rng(seed)
        self.solids = [(0, 0, 9, 9, TABLE_Z, 0), *solids]
        self.r, self.h = np.array([size[o] for o in OBJ]), np.array([rest[o] for o in OBJ])
        self.contact, self.lesson = False, None                                                # the draws that explained the last contact, judged by the image after it
        self.memory = memory                                              # draws kept from an earlier episode (MEM)
        self.th = self.draw() if many else np.tile([[.3], [.3], [.75], [.85]], N)
        self.xi = self.rng.normal(size=(N, 4, 2)) * many
        self.x, self.v = np.full((N, 4, 3), 99.) + 9 * np.arange(4)[:, None], np.zeros((N, 4, 3))
        self.pxx, self.pxv, self.pvv = np.zeros((N, 4, 3)), np.zeros((N, 4, 3)), np.zeros((N, 4, 3))
        self.touch = np.zeros((N, 4, 4), bool)
        self.w, self.label, self.k, self.path, self.memo = np.full(N, 1 / N), np.ones((N, 4)), None, None, {}
        self.pref = self.rng.random((N, 4, 4))                            # whom a future follows first, if several tracks fit

    def draw(self):
        """Speed left after: landing (up), hitting a wall, starting to push a load, landing (along)."""
        if self.memory is not None:                                       # what was learnt before, slightly blurred
            return np.clip(self.memory[:, self.rng.integers(0, self.memory.shape[1], N)] + self.rng.normal(0, .02, (4, N)), 0, 1)
        return self.rng.uniform([[0], [0], [.5], [.7]], [[.6], [.6], [1], [1]], (4, N))

    def learnt(self):
        """What the last contact taught, to be the prior of the next episode."""
        return self.lesson

    def survivors(self):
        return self.th[:, np.searchsorted(np.cumsum(self.w), (np.arange(N) + .5) / N).clip(0, N - 1)]

    # ---- images
    def see(self, o, k, x):
        x = np.array([*x, TABLE_Z + self.h[OBJ.index(o)]]) if len(x) == 2 else x
        if k != self.k:
            self.predict_to(k)
        i, new, self.ok[o] = OBJ.index(o), o not in self.obs, True
        z = x - np.array([*self.E[k], 0]) * (o == C)
        self.obs.setdefault(o, []).append((k, x[:2]))
        if new:
            self.x[:, i], self.pxx[:, i], self.pvv[:, i] = z, R ** 2, [.25, .25, 9]
        else:
            if o == C and self.hand():
                self.x[:, i, 2], self.v[:, i, 2] = z[2], 0                # its height is the robot's doing, not evidence
            jump = self.rng.random(N) < JUMP
            self.pxx[jump, i] += (JUMP * .35) ** 2
            self.pxv[jump, i] += JUMP ** 2 * .35
            self.pvv[jump, i] += JUMP ** 2
            s, e = self.pxx[:, i] + R ** 2, z - self.x[:, i]
            self.w = self.w * np.exp(-.5 * (e ** 2 / s + np.log(s / R ** 2)).sum(1)) + 1e-300
            self.w /= self.w.sum()
            a, b = self.pxx[:, i] / s, self.pxv[:, i] / s
            self.x[:, i] += a * e
            self.v[:, i] += b * e
            self.pvv[:, i] -= b * self.pxv[:, i]
            self.pxv[:, i] *= 1 - a
            self.pxx[:, i] *= 1 - a
        self.path, self.memo = None, {}

    def hand(self):
        """The robot has the box in hand or is pushing it."""
        return np.abs(self.E[-1] - self.E[max(0, len(self.E) - 15)]).max() > 0

    def predict_to(self, k):
        while self.k is not None and k - self.k > len(AHEAD) - 1:        # no image for longer than the forecast: go there in pieces
            self.predict_to(self.k + len(AHEAD) - 1)
            self.path = None
        if self.k is not None:
            n, t = k - self.k, (k - self.k) * DT
            self.roll()
            X, V, hit, touch = self.path
            if self.contact:                                              # the images since have judged the draws that explained it
                self.lesson = self.survivors()
            self.contact = (np.abs(self.w @ hit[n, :, 0, :2]) > .05).any()   # the box or ball hit something in this interval (walls, landing along)
            self.x, self.v, self.touch = X[n].copy(), V[n].copy(), touch[n].copy()
            self.pxx += 2 * t * self.pxv + t * t * self.pvv + Q ** 2 * t ** 3 / 3
            self.pxv += t * self.pvv + Q ** 2 * t ** 2 / 2
            self.pvv += Q ** 2 * t
            kick = (.1 * hit[n]) ** 2                                      # what a contact does is known to about 10 %, given the draw
            self.pxx, self.pxv, self.pvv = self.pxx + kick * t * t, self.pxv + kick * t, self.pvv + kick
            self.pxx[:, 0, :2] += (.2 * (self.E[k] - self.E[self.k])) ** 2   # what the fingers did is known to about 20 %
            if 1 / (self.w ** 2).sum() < N / 2:
                j = np.minimum(np.searchsorted(np.cumsum(self.w), (np.arange(N) + self.rng.random()) / N), N - 1)
                for a in ('x', 'v', 'pxx', 'pxv', 'pvv', 'touch', 'label', 'pref'):
                    setattr(self, a, getattr(self, a)[j])
                self.th, self.w = self.th[:, j], np.full(N, 1 / N)
        self.k = k
        if self.many:                                                     # below .5: follows nobody; above: one of those whose track fits (roll)
            new = self.rng.random((N, 4)) < (JUMP if len(self.obs) else 1)
            self.label = np.where(new, self.rng.random((N, 4)), self.label)
            self.pref = np.where(new[..., None], self.rng.random((N, 4, 4)), self.pref)
            self.th = np.where(self.rng.random(N) < JUMP, self.draw(), self.th)      # resampling must not use up the draws

    # ---- place: the velocity changes of an earlier object, from where this one is now
    def track(self, o):
        return np.array([(k * DT, *(p - (self.E[k] if o == C else 0))) for k, p in self.obs[o]])

    def follow(self, o, q):
        """dyn2's RS match: the piece of q's track that fits o's last images best in shape and place, at any pace -> velocity change at every AHEAD, or None."""
        h, t = self.track(o)[-WIN:], self.track(q)
        if len(h) < 3 or len(t) < 3 or np.linalg.norm(h[:, 1:] - h[-1, 1:], axis=1).max() < .01:
            return None
        s = np.arange(t[0, 0] + D.LAT * DT, t[-1, 0] - DT / 2, DT)
        if q == o:                                                        # its own past counts only if it has been away since
            s = np.array([a for a in s if np.linalg.norm(t[t[:, 0] > a, 1:] - t[-1, 1:], axis=1).max() >= NEAR + np.linalg.norm(interp(a, t) - t[-1, 1:])])
        if not len(s):
            return None
        at = s[:, None, None] - PACE[:, None] * (h[-1, 0] - h[:, 0])
        n = (at >= t[0, 0] - 1e-6)[..., None]
        c = np.maximum(n.sum(2), 1)
        e = (h[:, 1:] - interp(at, t)) * n
        mean = e.sum(2) / c
        off, rms = np.linalg.norm(mean, axis=-1), np.sqrt((((e - mean[:, :, None]) * n) ** 2).sum((2, 3)) / c[..., 0])
        cost = np.where((off < NEAR) & (rms < SAME) & (n.sum(2)[..., 0] >= 3), off + rms, np.inf)
        i, j = np.unravel_index(cost.argmin(), cost.shape)
        if cost[i, j] == np.inf:
            return None
        a, g = s[i] + PACE[j] * (AHEAD + (self.k - self.obs[o][-1][0]) * DT), PACE[j]
        if q == o:
            a = s[i] + (a - s[i]) % (t[-1, 0] - s[i])
        u = np.diff(t[:, 1:], axis=0) / np.diff(t[:, 0])[:, None]
        return np.diff(g * u[np.clip(np.searchsorted(t[:, 0], a, 'right') - 1, 0, len(u) - 1)], axis=0, append=0)[:-1], cost[i, j]

    # ---- the causal model
    def roll(self):
        if self.path is not None:
            return
        x, v, touch, hit = self.x.copy(), self.v.copy(), self.touch.copy(), np.zeros((N, 4, 3))
        (land, wall, load, skid), seen, rows = self.th, [OBJ.index(o) for o in self.obs], np.arange(N)
        free = [i for i in seen if not (self.hand() and i == 0)]
        dv, off = {}, np.zeros((4, 3))
        off[0, :2] = self.E[self.k]                                       # x is kept without what the fingers did; contacts need the real place
        x = x + off
        if 'p' in self.causes:
            for i in seen:
                fits = {q: f for q in seen for f in [self.follow(OBJ[i], OBJ[q])] if f is not None}
                if fits:
                    pick = self.pref[:, i, list(fits)].argmax(1) if self.many else np.full(N, np.argmin([f[1] for f in fits.values()]))
                    for j, q in enumerate(fits):
                        dv[i, q] = ((pick == j) & (self.label[:, i] > .5))[:, None], fits[q][0]
        out = [[a.copy() for a in (x - off, v, hit, touch)]]
        for n in range(len(AHEAD) - 1):
            z0, x = x[:, :, 2], x + v * DT
            for (i, q), (on, f) in dv.items():
                v[:, i, :2] += on * f[n]
            before = v.copy()
            for i in free:
                top, slope = np.full(N, -9.), np.zeros(N)
                for a, b, ha, hb, z, s in self.solids:
                    d = x[:, i, :2] - [a, b]
                    surf, r = z + s * d[:, 1], 0 if s or ha > 1 else self.r[i]
                    over = (np.abs(d) < [ha + r, hb + r]).all(1)
                    on = over & (z0[:, i] - self.h[i] > surf - .015)      # it came from above
                    slope, top = np.where(on & (surf > top), s, slope), np.where(on, np.maximum(top, surf), top)
                    if 'c' in self.causes and not s and ha < 1:           # beside it, not above: a wall
                        pen = np.array([ha + r, hb + r]) - np.abs(d)
                        ax = pen.argmin(1)
                        side = np.sign(d[rows, ax])
                        u = v[rows, i, ax]
                        b_ = over & ~on
                        x[rows, i, ax] += np.where(b_, side * pen[rows, ax] * (1 + wall), 0)
                        v[rows, i, ax] = np.where(b_ & (u * side < 0), -wall * u, u)
                if 'g' in self.causes:
                    gap = x[:, i, 2] - self.h[i] - top
                    air = (gap > .004) | (v[:, i, 2] > .3)
                    up = np.where(v[:, i, 2] < -.3, -land * v[:, i, 2], 0)
                    x[:, i, 2] = np.where(air, x[:, i, 2] - G * DT ** 2 / 2, top + self.h[i] + up * np.clip(gap / np.minimum(v[:, i, 2], -.3), 0, DT))
                    v[:, i, :2] *= np.where(~air & (v[:, i, 2] < -1), skid, 1)[:, None]        # a real landing, not filter noise
                    v[:, i, 2] = np.where(air, v[:, i, 2] - G * DT, up)
                    v[:, i, 1] -= np.where(air, 0, 5 / 7 * G * slope * DT)  # rolls down a slope
                else:
                    v[:, i, 2] = 0
            if 'c' in self.causes:
                for a in free:
                    for b in free:
                        if a == b:
                            continue
                        d = x[:, b, :2] - x[:, a, :2]
                        dist = np.linalg.norm(d, axis=1)
                        m, gap = d / dist[:, None], dist - self.r[a] - self.r[b]
                        va, vb = (v[:, a, :2] * m).sum(1), (v[:, b, :2] * m).sum(1)
                        old = touch[:, a, b] & (gap < .01)
                        first = ~old & (gap < 0) & (va > .015) & (np.linalg.norm(v[:, b, :2], axis=1) < .015)      # a driven thing meets a resting one
                        v[:, a, :2] -= (first * (1 - load) * va)[:, None] * m
                        va = np.where(first, load * va, va)
                        go = (first | old) & (va > vb)
                        v[:, b, :2] += (go * (va - vb))[:, None] * m
                        touch[:, a, b] = first | old
            hit = hit + np.abs(v - before) * (np.abs(v - before) > [0, 0, 1])
            out.append([a.copy() for a in (x - off, v, hit, touch)])
        self.path = [np.array(a) for a in zip(*out)]

    # ---- what the skills ask
    def when(self, ahead):
        return min(len(AHEAD) - 1, len(self.E) - 1 - self.k + round(ahead / DT))

    def spread(self, o, n):
        """Every future's xy at path step n, with the uncertainty of its velocity."""
        i = OBJ.index(o)
        return self.path[0][n, :, i, :2] + self.xi[:, i] * np.sqrt(self.pxx[:, i, :2] + (n * DT) ** 2 * self.pvv[:, i, :2])

    def at(self, o, ahead=0.):
        """The place that most futures share."""
        self.roll()
        n = self.when(ahead)
        if (o, n) not in self.memo:
            X = self.path[0][n, :, OBJ.index(o), :2]
            near = np.linalg.norm(X[:, None] - X[None], axis=-1) < TOL['push']
            c = near[(near @ self.w).argmax()] * self.w
            self.memo[o, n] = c @ X / c.sum()
        return self.memo[o, n] + (self.E[len(self.E) - 1] if o == C else 0)

    def vel(self, o):
        return (self.at(o, .1) - self.at(o)) / .1

    def agree(self, o, ahead, tol):
        """Share of the futures in which o is then within tol of at()."""
        x = self.at(o, ahead) - (self.E[-1] if o == C else 0)
        return self.w @ (np.linalg.norm(self.spread(o, self.when(ahead)) - x, axis=1) < tol)

    def meet(self, ee):
        """Where the hand should go for the object. Candidates: prepare for one of 20 futures i (be at its earliest catching place, then stay with it). If j comes true instead:
        the same catch if i and j are still within 3 cm when it ends; else go for j from there, once two images have shown the difference. Object out of reach by then: 10 s.
        The i with the least mean time."""
        if ('meet', len(self.E)) in self.memo:
            return self.memo['meet', len(self.E)]
        n0 = self.when(0)
        j = np.searchsorted(np.cumsum(self.w), (np.arange(20) + .5) / 20).clip(0, N - 1)
        X, V = self.path[0][n0:, j, 0] + [*self.E[-1], 0], self.path[1][n0:, j, 0]
        t, xy, grasp = np.arange(len(X)) * DT, X[..., :2], HORIZON['grasp'][0]
        ok = (np.linalg.norm(V[..., :2], axis=-1) < .9 * VMAX) & (X[..., 2] < TABLE_Z + self.h[0] + .01) & (X[..., 0] > -.33) & (X[..., 0] < .23) & (np.abs(X[..., 1]) < .42)
        ok = np.array([ok[a:a + round(grasp / DT)].all(0) for a in range(len(ok))])      # it can be followed for the length of a grasp

        def first(hand, start):                                            # earliest time and step at which the hand, free from start on, can be at each object
            can = ok & (t[:, None] >= start) & (np.linalg.norm(xy - hand, axis=-1) <= VMAX * (t[:, None] - start) + .01)
            return np.where(can.any(0), t[can.argmax(0)], 10.), can.argmax(0)
        now, at = first(ee[:2], np.zeros(20))
        best = 1e9, np.clip(np.median(xy[0], axis=0), [-.33, -.42], [.23, .42])
        for i in np.flatnonzero(now < 10):
            off = np.linalg.norm(xy - xy[:, i:i + 1], axis=-1) > .03
            apart = np.where(off.any(0), t[off.argmax(0)], 99.)
            know = np.minimum(apart + 2 * D.LAT * DT, t[-1])
            goal = xy[at[i], i]
            way = ee[:2] + (goal - ee[:2]) * np.minimum(1, know / max(now[i], DT))[:, None]
            hand = np.where((know > now[i])[:, None], xy[np.round(know / DT).astype(int), i], way)
            cost = np.where(apart > now[i] + grasp, now[i], first(hand, know)[0]).mean()
            best = min(best, (cost, goal), key=lambda c: c[0])
        self.memo['meet', len(self.E)] = best[1]
        return best[1]


def _later(self, o, T, tol, reach, offset=np.zeros(2)):
    """(act now, wait) success shares over 20 futures. Now: the future ends within tol of the shared place. Wait: it does so anyway, or it shows itself
    (leaves the others by tol, plus two images) and its goal can still be reached then. A future that never shows itself gains nothing by waiting."""
    n0 = self.when(0)
    j = np.searchsorted(np.cumsum(self.w), (np.arange(20) + .5) / 20).clip(0, N - 1)
    xy = self.path[0][n0:, j, OBJ.index(o), :2]
    t = np.arange(len(xy)) * DT
    off = np.linalg.norm(xy - np.median(xy, axis=1, keepdims=True), axis=-1) > tol
    know = np.where(off.any(0), t[off.argmax(0)], 0) + 2 * D.LAT * DT
    end = np.minimum(np.round((know + T) / DT).astype(int), len(t) - 1)
    x, n = self.at(C), min(round(T / DT), len(t) - 1)
    close = np.linalg.norm(xy[n] - (self.at(o, T) - (self.E[-1] if o == C else 0)), axis=1) < tol
    shows = off.any(0)
    return close.mean(), np.mean([close[i] or (shows[i] and reach(xy[end[i], i] + offset, x)) for i in range(20)])


def _in_way(self, ee, ap):
    """The hand as one more thing on the table: will the object, still fast, run into a finger while the hand goes down (dyn5: the ball hit the fingers)?"""
    n0 = self.when(0)
    n = slice(n0, min(n0 + round(HORIZON['grasp'][0] / DT), len(AHEAD) - 1))
    X, V = self.path[0][n, :, 0, :2] + self.E[-1], self.path[1][n, :, 0, :2]
    v = self.vel(C)
    v = v * min(1, VMAX / max(np.linalg.norm(v), 1e-9))                  # the hand goes down following the object as fast as it can
    hand = ee[:2] + v * (np.arange(X.shape[0]) * DT)[:, None]
    hit = np.zeros(N, bool)
    for s in (-1, 1):
        d = np.linalg.norm(X - (hand + [0, s * (ap / 2 + D.FINGER_R)])[:, None], axis=-1)
        hit |= ((d < self.r[0] + D.FINGER_R + .005) & (np.linalg.norm(V - v, axis=-1) > .1)).any(0)
    return self.w @ hit > .5


World.later, World.in_way = _later, _in_way


class Policy(Skills):
    """The same skills as L (dyn2). New: the hand goes to meet() while the object is far, and a skill that cannot be repaired (push, drop) starts
    when enough futures agree about its end. A missed grasp is simply tried again."""

    def __init__(self, world, skill, obstacles, offset, v2=''):
        """v2 (dyn6), letters: W wait only if it pays, H a grasp of a fast object waits for the futures to agree (a miss knocks it away), R look after a push and push again."""
        super().__init__('L', skill, obstacles, offset)
        self.b, self.held, self.v2 = world, 0, v2
        if 'R' in v2:                                                            # dyn6: after a stroke, look; not there yet: push again
            self.stroke = 'look'

    def track(self, ee, o, z, offset=np.zeros(2)):
        u, err = super().track(ee, o, z, offset)
        if o == C and self.phase == 'hover' and err > .05 and self.V is None:
            d = self.b.meet(ee) - ee[:2]
            u[:2] = VMAX * d / max(np.linalg.norm(d), .05)
        return u, err

    def hold(self, o, ahead, tol, later=None):
        """v2: hold only if the futures say that acting once they have shown themselves succeeds more often than acting now."""
        if 'W' in self.v2 and self.b.many and self.held < PATIENCE:
            if later is None:
                return False
            now, wait = later()
            if wait > now:
                self.held += 1
                return True
            return False
        if self.b.many and self.held < PATIENCE and self.b.agree(o, ahead, tol) < SURE:
            self.held += 1
            return True
        return False

    def place(self, ee, ap):
        before, out = self.phase, super().place(ee, ap)
        if (before, self.phase) == ('move', 'lower') and self.hold(P, HORIZON['drop'][0], TOL['drop'], lambda: self.b.later(P, HORIZON['drop'][0], TOL['drop'], self.reach)):
            self.go('move')
        if 'H' in self.v2 and (before, self.phase) == ('hover', 'descend') and np.linalg.norm(self.b.vel(C)) > .1 and self.b.agree(C, HORIZON['grasp'][0], .03) < SURE:
            self.go('hover')                                              # a miss would knock a fast object away: not repairable, so wait as for a push
        return out

    def trusted(self, action, T, est, o):
        """v2: a push is always followed by a look (dynfield's 'look' stroke); everything else as before."""
        return super().trusted(action, T, est, o) and not ('R' in self.v2 and action == 'push')

    def reach(self, goal, x):
        """Can the skill still be done for this goal: on the table and, for a push, along the fingers' direction within 40 degrees (beyond that the box slips, dyn5)."""
        inside = -.33 < goal[0] < .23 and abs(goal[1]) < .42
        if self.skill != 'push':
            return inside
        d = goal - x
        return inside and abs(d[0]) <= np.tan(np.deg2rad(40)) * abs(d[1])

    def push(self, ee):
        before, out = self.phase, super().push(ee)
        if 'R' in self.v2 and (before, self.phase) == ('look', 'hover'):          # not there: push again only if the goal can still be reached
            if not self.reach(self.b.at(P, RELEASE) + self.offset, self.b.at(C)):
                self.go('rise')
        T = .9 + np.linalg.norm(self.aim(ee, 'descend')) / .15 + RELEASE
        if (before, self.phase) == ('hover', 'descend') and self.hold(P, T, TOL['push'], lambda: self.b.later(P, T, TOL['push'], self.reach, self.offset)):
            self.go('hover')
        return out
