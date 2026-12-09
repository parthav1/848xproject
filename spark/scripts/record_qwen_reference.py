"""Record terminal RGB and reset provenance around one historical SPARK rollout."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from spark_bench import run_libero_pro as runner


def main() -> None:
    """Use the upstream trace for intermediate RGB and retain the exact terminal frame."""
    native_trial = runner.run_trial

    def recorded_trial(env, init_states, trial, task_info, cfg):
        index = cfg.trial_offset + trial
        if cfg.only_task_id not in (2, 4) or index != 25 or cfg.num_trials != 1 or cfg.dev_placements:
            raise ValueError('Expected official state 25 on task 2 or 4')
        if not (os.environ['SPARK_NO_ORACLE'] == '1' and cfg.push_servo and cfg.iou_dedupe
                and int(env.env.horizon) == 2000 and cfg.trace_frames == 2):
            raise ValueError('Unexpected reference protocol')
        out = Path(cfg.output_dir)
        reset_sha = hashlib.sha256(np.asarray(init_states[index]).tobytes()).hexdigest()
        result = native_trial(env, init_states, trial, task_info, cfg)
        # The benchmark has already scored this episode. This render adds no controls.
        rgb = env.sim.render(width=640, height=480, camera_name='agentview')
        Image.fromarray(rgb[::-1]).save(out / 'terminal.jpg', quality=95)
        packages = ('mujoco', 'robosuite', 'numpy', 'torch')
        checkout = Path(runner.__file__).resolve().parents[2]
        patch = checkout.parent / 'score-141-original.patch'
        flags = ('SPARK_NO_ORACLE', 'SPARK_PHRASES_V2', 'SPARK_PICK_REGROUND_GATE_M',
                 'SPARK_MOTION_FIX', 'SPARK_FAST_CLOSE', 'SPARK_IGNORE_DONE')
        metadata = {
            'suite': cfg.suite, 'perturbation': cfg.perturbation, 'task': cfg.only_task_id,
            'state': index, 'instruction': task_info['instruction'], 'init_state_sha256': reset_sha,
            'terminal_success': result['success'], 'terminal_step': int(env.env.timestep),
            'horizon': int(env.env.horizon), 'config': {k: v for k, v in asdict(cfg).items() if not k.startswith('_')},
            'simulator_packages': {p: importlib.metadata.version(p) for p in packages},
            'strict_flags': {k: os.environ.get(k) for k in flags},
            'upstream_code_revision': subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip(),
            'historical_patch_sha256': hashlib.sha256(patch.read_bytes()).hexdigest(),
            'argv': sys.argv[1:], 'model': os.environ['SPARK_LLM_MODEL'],
            'model_revision': os.environ['SCORE_MODEL_REVISION'],
            'sam_revision': os.environ['SAM3_CKPT_REVISION'], 'slurm_job': os.environ['SLURM_JOB_ID'],
            'planner_module_sha256': hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest(),
            'recording': 'Native agentview + wrist observation JPEGs at stride 2; final agentview after score.',
        }
        (out / 'reference.json').write_text(json.dumps(metadata, indent=2) + '\n')
        return result

    runner.run_trial = recorded_trial
    runner.main()


if __name__ == '__main__':
    main()
