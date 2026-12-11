"""Belt corner (scene 21, state 300, fast arm) at 7.7 s: the plate's 300 futures and their weights, from a FAN=1 run (run_fan.sh),
saved small enough to keep in the repository.   python export_fan.py runs/fan/OURS_21_300.pkl"""
import os, pickle, sys
import numpy as np

P, M, K, AH = 'plate_1', 'milk_1', 154, 40                      # K: step 154 = 7.7 s; AH: draw 40 steps (2 s) ahead
log = pickle.load(open(sys.argv[1], 'rb'))
f = log[K]['fan']
n = AH + (K - f['k0'])
np.savez_compressed(os.path.join(os.path.dirname(__file__), '..', 'data', 'belt_corner_fan.npz'), K=K,
                    plate=np.array([b['true'][P][:2] for b in log]), milk=np.array([b['true'][M][:2] for b in log]),
                    X=f['X'][:n, :, 1, :2], w=f['w'],             # X: step x future x (x, y) of the plate, the 2 s drawn
                    end=f['X'][-1, :, 1, :2])                     # where each future is at the end of the 6.7 s rollout
