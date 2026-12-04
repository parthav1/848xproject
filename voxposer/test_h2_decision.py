"""h2_decision.decide on a scripted contact function (no simulator geometry; pyrep must import:
LD_LIBRARY_PATH needs CoppeliaSim). Run: python test_h2_decision.py"""
import unittest

import numpy as np

from h2_decision import HOLD_MAX, HOLD_STEP, decide

DT, HORIZON = .05, 20
CURRENT, ROUTE, ALT = 0., 1., 2.


def scripted(route_blocked_until=None, hold_blocked_from=None, alt_blocked=False):
    """Configs are scalars: CURRENT (holding), ROUTE, ALT. A ROUTE state at time t collides if
    t < route_blocked_until; a CURRENT state collides if t >= hold_blocked_from; ALT collides if alt_blocked."""
    def contact(plan):
        for j, q in enumerate(plan):
            t = j*DT
            if q == ROUTE and route_blocked_until is not None and t < route_blocked_until:
                return t
            if q == CURRENT and hold_blocked_from is not None and t >= hold_blocked_from:
                return t
            if q == ALT and alt_blocked:
                return t
        return None
    return contact


class Decide(unittest.TestCase):
    remaining = [ROUTE]*60

    def no_candidates(self):
        self.fail('candidates must not be requested')

    def test_go_when_clear(self):
        self.assertEqual(decide(scripted(), CURRENT, self.remaining, HORIZON, DT, self.no_candidates), dict(decision='go'))

    def test_shortest_safe_hold(self):
        d = decide(scripted(route_blocked_until=0.6), CURRENT, self.remaining, HORIZON, DT, self.no_candidates)
        self.assertEqual((d['decision'], d['hold_s']), ('hold', 0.75))

    def test_hold_risk_forces_evade(self):
        calls = []
        d = decide(scripted(route_blocked_until=10., hold_blocked_from=0.3), CURRENT, self.remaining, HORIZON, DT,
                   lambda: calls.append(1) or [dict(algorithm='SBL', route=[ALT]*30)])
        self.assertEqual((d['decision'], d['candidate']['algorithm'], calls), ('evade', 'SBL', [1]))

    def test_persistent_blockage_evades_even_if_holding_is_safe(self):
        d = decide(scripted(route_blocked_until=10.), CURRENT, self.remaining, HORIZON, DT,
                   lambda: [dict(algorithm='RRTConnect', route=[ALT]*30)])
        self.assertEqual(d['decision'], 'evade')

    def test_hold_within_grid_only(self):
        # clears just after HOLD_MAX: not a hold
        d = decide(scripted(route_blocked_until=HOLD_MAX + 0.1), CURRENT, self.remaining, HORIZON, DT, lambda: [])
        self.assertTrue(d['fallback'])
        self.assertEqual(d['decision'], 'hold')   # holding itself is safe: latest (no) contact
        self.assertEqual(d['hold_s'], HOLD_STEP)

    def test_fallback_latest_contact(self):
        d = decide(scripted(route_blocked_until=10., hold_blocked_from=0.2, alt_blocked=True), CURRENT,
                   self.remaining, HORIZON, DT, lambda: [dict(algorithm='SBL', route=[ALT]*30)])
        # go hits at 0.05 s, hold at 0.2 s, the candidate at 0.05 s (state 1): hold is latest
        self.assertEqual((d['decision'], d['fallback'], d['hold_contact_s']), ('hold', True, 0.2))

    def test_shortest_clear_candidate(self):
        d = decide(scripted(route_blocked_until=10., hold_blocked_from=0.05), CURRENT, self.remaining, HORIZON, DT,
                   lambda: [dict(algorithm='long', route=[ALT]*50), dict(algorithm='short', route=[ALT]*20)])
        self.assertEqual(d['candidate']['algorithm'], 'short')


if __name__ == '__main__':
    np.seterr(all='raise')
    unittest.main()
