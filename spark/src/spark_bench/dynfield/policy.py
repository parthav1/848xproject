"""Belief (object state from delayed images), space-time field, and the one skill engine shared by all methods. See PLAN.md."""
import numpy as np

from spark_bench.dynfield.scenes import C, M, P, PUSH_OFFSET, W

DT = 0.05
LAT = 7                                   # control steps: image age on arrival, and image period
VMAX = 0.26                               # hand speed at action 1
WINDOW = 4                                # images in the velocity fit
HALF = {C: np.array([.041, .021])}        # box of the manipulated object
FINGER_R = 0.010
TOUCH = HALF[C] + [FINGER_R, 2 * FINGER_R]   # hand-object distance at contact, closed jaws (two finger discs side by side along y)
RELEASE = 0.65                            # s from the end of a push to 'done' (the hand rises)
LOOK = 1.15                               # s a look after a stroke takes
KEEPOUT = np.array([.08, .14])            # hand (3.5 x 10.5 cm half) + obstacle (2.7 cm half) + margin
HOVER, GRASP, DROP, PUSH_Z = 1.01, 0.908, 0.935, 0.912
HELD = 0.01                               # aperture above which something is in the jaws (they did not meet); the cheese is 4.2 cm flat, 1.8 cm on edge
METHODS = {'S1': (False, False, True), 'S2': (True, False, False), 'A': (True, False, True), 'B': (True, True, False), 'AB': (True, True, True), 'S2e': (True, False, False), 'D': (True, True, False),
           'Brigid': (True, True, False), 'Bcontact': (True, True, False)}   # ablations: VoxPoser's 'object translates with the gripper'; no outside flow on the cheese
EVENT = ('S2e', 'D')                      # surprise test on every image (Belief.see)
SURPRISE = 0.01                           # m, about 3x the SAM3 position error measured on the static scenes
# push by open strokes instead of servoing the belief: plan one stroke to the (led) goal, execute it blind, then look again / trust it
STROKE = {'S1look': ('S1', 'look'), 'S2look': ('S2', 'look'), 'S2trust': ('S2', 'trust'),
          'L': ('A', 'trust'), 'Lsnap': ('A', 'trust'),
          'L2': ('A', 'trust'), 'K': ('A', 'look'), 'K2': ('A', 'look'), 'G': ('A', 'trust'), 'G2': ('A', 'trust'), 'H': ('A', 'trust'), 'H2': ('A', 'trust')}   # L = lead + field V(x,t); Lsnap: the same with the obstacles frozen where they are now
# when to trust the prediction (PLAN_TRUST.md): L always commits; K is always cautious (follow at close range, look after every stroke); G commits when
# the lagged prediction error at the action's own horizon is below the action's tolerance; with a history too
# short to have tested that horizon, G scales up its longest tested prediction and H does not trust. A trailing 2 = velocity from the last 2 images.
TOL = {'grasp': .012, 'drop': .04, 'push': .03}
HORIZON = {'grasp': (.85, .65), 'drop': (.9, .7)}    # s (measured on scenes 2, 7, 8) until the jaws have closed / opened: from hover height, from close range
NEAR = {C: .945, P: .955}                 # hand height when following at close range


class Belief:
    window, strict = WINDOW, False

    def __init__(self, predict: bool, split: bool, event: bool):
        self.predict, self.split, self.event = predict, split, event
        self.rigid = self.noflow = False
        self.ee = None
        self.ok = {}                      # object -> the newest image agreed with the prediction
        self.obs = {}                     # object -> [(step, xy)]
        self.E = [np.zeros(2)]            # cumulative robot-caused displacement of the cheese, per step

    def see(self, o, k, x):
        """A delayed image taken at step k. Event methods test it against the prediction: a surprise while the fingers moved the
        object is the robot's (keep the exogenous flow, shift its history); any other surprise is the world's (restart the flow)."""
        h = self.obs.setdefault(o, [])
        self.ok[o] = True
        if self.event and len(h) >= 2:
            kl, xl = h[-1]
            e = self.E[k] - self.E[kl] if o == C else np.zeros(2)
            miss = x - (xl + self.vel(o) * (k - kl) * DT + e)
            self.ok[o] = np.linalg.norm(miss) < SURPRISE
            if not self.ok[o]:
                h[:] = [(i, p + miss) for i, p in h] if np.linalg.norm(e) > .002 else h[-1:]
        h.append((k, x))

    def vel(self, o):
        return self.fit(o, self.obs[o])

    def fit(self, o, pts):
        pts = pts[-self.window:]
        if not self.predict or len(pts) < 2 or (o == C and self.noflow):
            return np.zeros(2)
        t = np.array([k for k, _ in pts]) * DT
        x = np.array([p - (self.E[k] if o == C else 0) for k, p in pts])
        return np.polyfit(t, x, 1)[0]

    def err(self, o, T):
        """Time-lagged error (Dixit et al., arXiv 2212.00278, window of 2, no adaptive level): replay the last two predictions that reached as far as one for
        T seconds from now and that an image has answered since; the larger miss. A history too short for that: infinite if strict, else its longest prediction scaled up."""
        h = self.obs[o]
        if len(h) < 3:
            return np.inf
        reach = (len(self.E) - 1 - h[-1][0]) * DT + T
        n, out = int(np.ceil(reach / (LAT * DT))), []
        if self.strict and len(h) < n + 3:
            return np.inf
        for m in range(max(2, len(h) - 2), len(h)):
            j = max(1, m - n)
            dt = (h[m][0] - h[j][0]) * DT
            out.append(np.linalg.norm(h[m][1] - h[j][1] - self.fit(o, h[:j + 1]) * dt) * reach / dt)
        return max(out)

    def at(self, o, ahead=0.0):
        """Predicted xy ``ahead`` seconds from now."""
        k, x = self.obs[o][-1]
        now = len(self.E) - 1
        x = x + self.vel(o) * ((now - k) * DT * self.predict + ahead)
        return x + (self.E[now] - self.E[k] if o == C else 0)

    def step(self, ee, ap, held):
        """Advance one control step; with the split, book the displacement the fingers cause."""
        self.E.append(self.E[-1].copy())
        if not self.split or C not in self.obs:
            self.ee = ee[:2].copy()
            return
        if self.ee is None or held or ee[2] >= 0.93:
            self.ee = ee[:2].copy()
        if held:
            self.E[-1] += ee[:2] - self.at(C)
        elif ee[2] < 0.93 and self.ee is not None:
            if self.rigid:
                d = self.at(C) - ee[:2]
                if (np.abs(d) < TOUCH + .003).all():
                    self.E[-1] += ee[:2] - self.ee
                self.ee = ee[:2].copy()
                return
            for s in (-1, 1):
                d = self.at(C) - (ee[:2] + [0, s * (ap / 2 + FINGER_R)])
                pen = HALF[C] + FINGER_R - np.abs(d)
                if (pen > 0).all():
                    i = int(np.argmin(pen))
                    self.E[-1][i] += pen[i] * (1 if d[i] >= 0 else -1)


CELL, TDT, H = 0.026, 0.1, 30
GX, GY = np.arange(-.35, .25, CELL), np.arange(-.45, .45, CELL)
GRID = np.stack(np.meshgrid(GX, GY, indexing='ij'), -1)


def blocked(x, obstacles, t):
    return np.any([(np.abs(x - (p + v * t)) < KEEPOUT).all(-1) for p, v in obstacles], axis=0)


def field_velocity(x, goal, gv, obstacles):
    """Hand velocity from V(x,t), or None when the straight timed path to the predicted goal is free. Also returns V(.,0)."""
    if not obstacles:
        return None, None
    T = np.linalg.norm(goal - x) / VMAX
    ts = np.arange(0, T + 0.5, 0.05)
    if not any(blocked(x + (goal - x) * min(t / max(T, 1e-6), 1), obstacles, t) for t in ts):
        return None, None
    V = np.linalg.norm(GRID - (goal + gv * H * TDT), axis=-1) / VMAX
    moves = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    for k in range(H - 1, -1, -1):
        step = np.pad(V + 10.0 * blocked(GRID, obstacles, (k + 1) * TDT), 1, constant_values=1e3)
        Q = np.stack([step[1 + i:1 + i + len(GX), 1 + j:1 + j + len(GY)] + TDT * (1 if i * j == 0 else 2 ** .5) for i, j in moves])
        V = Q.min(0)
        V[(np.abs(GRID - (goal + gv * k * TDT)) <= CELL / 2 + 1e-6).all(-1)] = 0
    a, b = np.abs(GX - x[0]).argmin(), np.abs(GY - x[1]).argmin()
    step = np.array(moves[int(Q[:, a, b].argmin())], float)
    return VMAX * step / max(1, np.linalg.norm(step)), V


class Policy:
    def __init__(self, method, skill, obstacles, offset=PUSH_OFFSET):
        predict, split, self.field = METHODS[STROKE.get(method, (method,))[0]]
        self.stroke = STROKE.get(method, ('', ''))[1]
        self.snap = method == 'Lsnap'
        self.b = Belief(predict, split, method in EVENT)
        self.mode = method[0] if method in ('L', 'L2', 'K', 'K2', 'G', 'G2', 'H', 'H2') else ''
        self.b.window = 2 if self.mode and method[-1] == '2' else WINDOW
        self.b.strict = self.mode == 'H'
        self.gate = []                                         # every decision: step, action, horizon, estimated error, trusted, predicted positions
        self.b.rigid, self.b.noflow = method == 'Brigid', method == 'Bcontact'
        self.skill, self.obstacles, self.offset = skill, obstacles, offset
        self.phase, self.n, self.V = 'hover', 0, None
        self.grasp = GRASP                                     # hand height at the grasp, for the flat box

    def go(self, phase):
        self.phase, self.n = phase, 0

    def trusted(self, action, T, est, o):
        ok = self.mode in ('', 'L') or (self.mode in 'GH' and bool(est < TOL[action]))
        self.gate.append((len(self.b.E) - 1, action, float(T), float(est), ok, self.b.at(o, T)))
        return ok

    def track(self, ee, o, z, offset=np.zeros(2)):
        """Velocity toward object ``o`` (+offset) at its predicted meeting point; returns (velocity, xy error now)."""
        v, now = self.b.vel(o), self.b.at(o) + offset
        meet = self.b.at(o, np.linalg.norm(now - ee[:2]) / VMAX) + offset
        meet = np.clip(meet, [-.33, -.42], [.23, .42])
        u = 5 * (now - ee[:2]) + v
        if np.linalg.norm(u) > VMAX:
            u = VMAX * (meet - ee[:2]) / np.linalg.norm(meet - ee[:2])
        self.V = None
        if self.field and ee[2] < 1.08:
            obs = [(self.b.at(k), self.b.vel(k) * (not self.snap)) for k in self.obstacles if k in self.b.obs]
            f, self.V = field_velocity(ee[:2], now, v, obs)
            u = u if f is None else f
        return np.array([*u, np.clip(5 * (z - ee[2]), -VMAX, VMAX)]), np.linalg.norm(now - ee[:2])

    def act(self, ee, ap):
        """-> (hand velocity, close jaws, done)"""
        self.n += 1
        closed = self.phase in ('close', 'lift', 'move', 'near_P', 'lower')
        self.b.step(ee, ap, closed and self.phase != 'close' and ap > HELD)
        if C not in self.b.obs or P not in self.b.obs:
            return np.zeros(3), False, False
        return self.push(ee) if self.skill == 'push' else self.place(ee, ap)

    def place(self, ee, ap):
        ph = self.phase
        if ph in ('lift', 'move', 'near_P', 'lower') and self.n > 3 and ap < HELD:
            self.go('hover')
            ph = 'hover'
        if ph == 'hover':
            u, err = self.track(ee, C, HOVER)
            if err < .012 and abs(ee[2] - HOVER) < .02:
                self.go('descend' if self.trusted('grasp', HORIZON['grasp'][0], self.b.err(C, HORIZON['grasp'][0]), C) else 'near_C')
            return u, False, False
        if ph in ('near_C', 'near_P'):                         # follow at close range; K goes on as soon as it is there, G waits until the error fits
            o, action = (C, 'grasp') if ph == 'near_C' else (P, 'drop')
            u, err = self.track(ee, o, NEAR[o])
            if err > .03:
                self.go('hover' if o == C else 'move')
            elif err < .012 and ee[2] < NEAR[o] + .006:
                if self.trusted(action, HORIZON[action][1], self.b.err(o, HORIZON[action][1]), o) or self.mode == 'K':
                    self.go('descend' if o == C else 'lower')
            return u, o == P, False
        if ph == 'descend':
            u, err = self.track(ee, C, self.grasp - .01)
            if err > .03 or self.n > 60:
                self.go('hover')
            elif ee[2] < self.grasp + .004 and err < .012 and self.b.ok[C]:
                self.go('close')
            return u, False, False
        if ph == 'close':
            u, _ = self.track(ee, C, self.grasp)
            if self.n > 12:
                self.go('lift')
            return np.array([*self.b.vel(C), u[2]]), True, False
        if ph == 'lift':
            if ee[2] > HOVER - .02:
                self.go('move')
            return np.array([0, 0, VMAX]), True, False
        if ph == 'move':
            u, err = self.track(ee, P, HOVER)
            if err < .012:
                self.go('lower' if self.trusted('drop', HORIZON['drop'][0], self.b.err(P, HORIZON['drop'][0]), P) else 'near_P')
            return u, True, False
        if ph == 'lower':
            u, err = self.track(ee, P, DROP)
            if ee[2] < DROP + .006:
                self.go('open')
            return u, True, False
        if ph == 'open':
            if self.n > 8:
                self.go('rise')
            return np.array([*self.b.vel(P), 0]), False, False
        return np.array([0, 0, VMAX]), False, self.n > 12

    def aim(self, ee, ph):
        x, w, vg = self.b.at(C), self.b.vel(C), self.b.vel(P)
        r = self.b.at(P) + self.offset - x + (vg - w) * RELEASE
        if self.stroke:                                        # lead: time until the stroke starts (both drift), then its duration
            r = r + (vg - w) * LOOK * (self.stroke == 'look')
            wait = np.linalg.norm(ee[:2] - x) / VMAX * (ph == 'hover') + max(0, ee[2] - PUSH_Z) / .15
            led = r
            for _ in range(10):
                L = np.linalg.norm(led) + .025
                led = r + (vg - w) * wait + vg * ((L - .047) / .15 + np.log((.14 + .01) / (.012 + .01)) / 3)   # cruise, then v = 3 d + 0.01
            r = led
        return r

    def push(self, ee):
        """r: where the object still has to go so that the relation holds at 'done', after the hand has risen."""
        ph = self.phase
        x, w, vg = self.b.at(C), self.b.vel(C), self.b.vel(P)
        r = self.aim(ee, ph)
        n = r / np.linalg.norm(r)
        reach = (TOUCH / np.maximum(np.abs(n), 1e-6)).min()
        if ph in ('hover', 'descend'):
            u = 5 * (x - n * (reach + .025) - ee[:2]) + w
            err = np.linalg.norm(u - w) / 5
            u *= min(1, VMAX / np.linalg.norm(u))
            z = HOVER - .04 if ph == 'hover' else PUSH_Z
            if ph == 'hover' and err < .012 and ee[2] < z + .02:
                mode = self.stroke
                if self.mode:
                    T = .3 + np.linalg.norm(r) / .15 + .6 + RELEASE
                    mode = 'trust' if self.trusted('push', T, self.b.err(P, T) + self.b.err(C, .5), P) else 'look'
                if mode == self.stroke:
                    self.go('descend')
                self.stroke = mode                             # changed: the stroke has another aim, line up again first
            if ph == 'descend' and ee[2] < PUSH_Z + .006:
                self.go('push')
            return np.array([*u, np.clip(5 * (z - ee[2]), -VMAX, VMAX)]), True, False
        if ph == 'push' and self.stroke:
            if self.n == 1:
                self.end = x + r - n * reach
            d = self.end - ee[:2]
            dist = np.linalg.norm(d)
            if dist < .004 or self.n > 100:
                self.go('rise' if self.stroke == 'trust' else 'look')
                self.cut = len(self.b.E) - 1
            return np.array([*(d / dist * min(.15, 3 * dist + .01)), 5 * (PUSH_Z - ee[2])]), True, False
        if ph == 'look':                                       # out of the way until two images from after the stroke are in
            if self.n == 1:
                self.b.obs[C] = [(self.cut, x)]
            if sum(k > self.cut + 5 for k, _ in self.b.obs[C]) >= 2:
                self.b.obs[C] = self.b.obs[C][1:]
                self.go('rise' if np.linalg.norm(self.b.at(P) + self.offset - self.b.at(C) + (vg - self.b.vel(C)) * RELEASE) < .015 else 'hover')
            return np.array([-.1 if ee[0] > -.3 else 0, 0, VMAX if ee[2] < 1.05 else 0]), True, False
        if ph == 'push':
            if np.linalg.norm(r) < .010:
                self.go('rise')
            elif n @ (x - ee[:2]) < .015 or self.n > 200:      # no longer behind the object: come round again
                self.go('hover')
            d = x - ee[:2]
            u = n * min(.15, 2 * np.linalg.norm(r) + .01) + vg + 4 * (d - n * (n @ d))
            return np.array([*u, 5 * (PUSH_Z - ee[2])]), True, False
        return np.array([0, 0, VMAX]), True, self.n > 12
