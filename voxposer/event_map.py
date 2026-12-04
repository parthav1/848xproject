"""Experimental perception-triggered map cache; not a safety certificate."""
import numpy as np
import time


class EventMap:
    def __init__(self, generate, observe, threshold_m=.02):
        self.generate = generate
        self.observe = observe
        self.threshold = threshold_m
        self.center = None
        self.value = None
        self.rebuilds = 0
        self.checks = 0

    def __call__(self):
        started = time.perf_counter()
        current = self.observe()
        observer_s = time.perf_counter()-started
        self.checks += 1
        print(f'EVENT_MAP_OBSERVATION check={self.checks} center_m={current.tolist()}', flush=True)
        generator_s = 0.
        rebuilt = False
        if self.center is None or np.linalg.norm(current-self.center) > self.threshold:
            started = time.perf_counter()
            self.value = self.generate().copy()
            generator_s = time.perf_counter()-started
            self.center = current.copy()
            self.rebuilds += 1
            print(f'EVENT_MAP rebuild={self.rebuilds}', flush=True)
            rebuilt = True
        print(f'EVENT_MAP_CHECK check={self.checks} rebuilt={int(rebuilt)} observer_s={observer_s:.9f} generator_s={generator_s:.9f}', flush=True)
        return self.value.copy()
