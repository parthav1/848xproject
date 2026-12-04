"""VoxPoser baseline on LIBERO-PRO: one suite under one perturbation, scored by LIBERO's own success predicate.

    python -m spark_bench.voxposer_libero.run --suite goal --perturbation task --only-task-id 0 --trial-offset 25 --num-trials 1 --output-dir <dir>

Same protocol as spark_bench.run_libero_pro (seed, reset, set_init_state, 10 settle steps, check_success read once
after the last action, horizon 2000 steps, <suite>.json / .partial.json); the policy is VoxPoser (LLM composes value
maps -> greedy planner -> closed-loop re-planning). See CHOICES.md.
"""
from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import tyro
from PIL import Image

VOX = Path(__file__).parent / 'voxposer_src'
sys.path.insert(0, str(VOX))   # VoxPoser's modules import each other as top-level modules

from arguments import get_config            # noqa: E402
from interfaces import setup_LMP            # noqa: E402
from utils import set_lmp_objects           # noqa: E402

from spark_bench.fair.config import FairConfig                                   # noqa: E402
from spark_bench.fair.env import ProSuite, check_upstream_libero, get_perturbation_suite, make_env   # noqa: E402
from spark_bench.libero_pro.bddl import get_task_prompts_for_suite              # noqa: E402
from spark_bench.libero_pro.perception import get_sam3                          # noqa: E402
from spark_bench.run_libero_pro import _load_checkpoint, _write                 # noqa: E402
from spark_bench.voxposer_libero.env import BudgetExhausted, LiberoVoxEnv       # noqa: E402
from spark_core.planner import SPARKPlanner                                     # noqa: E402

log = logging.getLogger(__name__)

NUM_WAYPOINTS_PER_PLAN = 5   # K: re-plan after this many waypoints (VoxPoser's own closed-loop knob, interfaces.execute)
MAX_PLAN_ITER = 20           # at most this many plan/execute rounds per execute() call


def voxposer_config(model: str):
    config = get_config(config_path=str(VOX / 'configs' / 'rlbench_config.yaml'))
    config['lmp_config']['env']['num_waypoints_per_plan'] = NUM_WAYPOINTS_PER_PLAN
    config['lmp_config']['env']['max_plan_iter'] = MAX_PLAN_ITER
    config['lmp_config']['env']['visualize'] = False
    for lmp_cfg in config['lmp_config']['lmps'].values():
        lmp_cfg['model'] = model
        lmp_cfg['load_cache'] = False
    return config


def run_trial(env, sam3, init_states, trial: int, task_info: dict, cfg: FairConfig, out_dir: Path) -> dict:
    trial_meta: dict = {'trial': trial}
    idx = trial + cfg.trial_offset
    np.random.seed(idx)   # VoxPoser's pushing MPC samples controls with np.random
    env.seed(idx)
    env.reset()
    env.set_init_state(init_states[idx % len(init_states)])   # no reset after this, as run_libero_pro
    for _ in range(10):
        env.step(np.zeros(7))
    os.environ['VOXPOSER_CACHE_DIR'] = str(out_dir / 'llm_calls' / f'T{idx}')
    t0, s0 = time.perf_counter(), int(env.env.timestep)
    lmps = vox_env = None
    try:
        vox_env = LiberoVoxEnv(env, sam3, cfg)
        trial_meta['workspace'] = [vox_env.workspace_bounds_min.tolist(), vox_env.workspace_bounds_max.tolist()]
        # object names the LLM is told: the planner VLM's detection phrases from instruction + agentview image (SPARK's phase 1)
        objects = list(dict.fromkeys(SPARKPlanner().generate_prompts(task_info['instruction'], scene_image=Image.fromarray(vox_env.snapshot()['rgb']))))
        trial_meta['objects'] = objects
        lmps, lmp_env = setup_LMP(vox_env, voxposer_config(os.environ['SPARK_LLM_MODEL']))
        set_lmp_objects(lmps, objects)
        lmps['plan_ui'](task_info['instruction'])
    except BudgetExhausted:
        trial_meta['budget_exhausted'] = True
    except Exception:   # noqa: BLE001 - recorded; the episode is still scored on the state it left
        trial_meta['policy_error'] = traceback.format_exc()
        log.warning("trial %d policy error:\n%s", trial, trial_meta['policy_error'])
    if lmps is not None:
        trial_meta['programs'] = {k: v.exec_hist for k, v in lmps.items()}
    # the one scoring read, after a short settle (as SPARK's runner)
    for _ in range(20):
        if env.env.timestep >= env.env.horizon:
            break
        env.step(np.zeros(7))
    if vox_env is not None:
        trial_meta['detect_stats'] = vox_env.stats
        trial_meta['waypoints'] = vox_env.trace
    trial_meta['success'] = bool(env.check_success())
    steps = int(env.env.timestep) - s0
    trial_meta.update(t_wall_s=round(time.perf_counter() - t0, 2), sim_steps=steps, sim_time_s=round(steps / float(env.env.control_freq), 2))
    return trial_meta


def run_suite(cfg: FairConfig) -> None:
    unsupported = dict(dev_placements=cfg.dev_placements, phys_friction=cfg.phys_friction != 1.0, phys_drawer_damping=cfg.phys_drawer_damping != 0.0,
                       depth_noise_k=cfg.depth_noise_k, depth_dropout=cfg.depth_dropout, seg_noise_px=cfg.seg_noise_px, calib_noise_cm=cfg.calib_noise_cm,
                       views=cfg.views != 'both')
    if any(unsupported.values()):
        raise ValueError(f"not supported by the VoxPoser runner: {[k for k, v in unsupported.items() if v]}")
    if os.environ.get('SPARK_IGNORE_DONE') != '1':
        raise RuntimeError("source scripts/env.sh: SPARK_IGNORE_DONE=1 keeps LIBERO's done flag (the success predicate) out of the motion loops")
    base_suite = f"libero_{cfg.suite}"
    pert_suite = get_perturbation_suite(base_suite, cfg.perturbation)
    check_upstream_libero(pert_suite)
    task_suite = ProSuite(base_suite, pert_suite)
    out_dir = Path(cfg.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / f'{cfg.suite}.partial.json'
    task_details = _load_checkpoint(partial, cfg)
    done = {d.get('task_id') for d in task_details}
    sam3 = get_sam3()
    for task_id in range(task_suite.n_tasks):
        if task_id in done or (cfg.only_task_id >= 0 and task_id != cfg.only_task_id):
            continue
        task = task_suite.get_task(task_id)
        bddl_path = task_suite.get_task_bddl_file_path(task_id)
        task_info = get_task_prompts_for_suite(base_suite, task_id, task, bddl_path=bddl_path)   # only the instruction is used
        detail = {'task_id': task_id, 'trial_offset': cfg.trial_offset, 'task_name': task.name, 'instruction': task_info['instruction']}
        env = make_env(bddl_path, cfg)
        init_states = task_suite.get_task_init_states(task_id)
        metas = []
        for trial in range(cfg.num_trials):
            metas.append(run_trial(env, sam3, init_states, trial, task_info, cfg, out_dir))
            print("ok" if metas[-1]['success'] else "*", end="", flush=True)
        env.close()
        wins = [bool(m['success']) for m in metas]
        task_details.append({**detail, 'success_rate': sum(wins) / len(wins), 'trials': wins, 'trial_meta': metas})
        print(f" {task.name[:50]} {sum(wins)}/{len(wins)}", flush=True)
        _write(partial, cfg, task_details)
    task_details.sort(key=lambda d: d['task_id'])
    _write(out_dir / f'{cfg.suite}.json', cfg, task_details)


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    run_suite(tyro.cli(FairConfig))


if __name__ == '__main__':
    main()
