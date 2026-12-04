"""Test (decisions 47): a family obstacle is registered as an H2 oracle box. For every --family obstacle* episode of
the run dirs: result.json h2_box_observation holds exactly one box, of the family's cube size, at the event's
centre (persistent level: it never moves). python stage03/check_obstacle_h2.py RUN..."""
import json
import sys
from pathlib import Path

import numpy as np

n = 0
for run in sys.argv[1:]:
    for f in Path(run).glob('*obstacle*/result.json'):
        r = json.loads(f.read_text())
        e = r['perturbations'][0]
        boxes = r['h2_box_observation']['boxes']
        assert len(boxes) == 1, (f, boxes)
        assert abs(boxes[0]['size'] - 0.08) < 1e-6, (f, boxes)
        if e['kind'].startswith('persistent'):
            assert np.allclose(boxes[0]['position'], e['centre'], atol=1e-5), (f, boxes, e['centre'])
        n += 1
assert n > 0
print(f'PASS ({n} obstacle episodes)')
