"""Run a camera-grounded VoxPoser approach to an actual RLBench button."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import traceback

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"VoxPoser/src")]
from arguments import get_config
from dynamic_voxposer import install_whole_arm_reaches
from envs.rlbench_env import VoxPoserRLBench
from interfaces import setup_LMP
from local_llm import qwen_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument("--whole-arm", action="store_true")
    policies.add_argument("--collision-planner", action="store_true", help="Use stock RLBench collision-aware planning")
    parser.add_argument("--continuous", action="store_true", help="Disable the scripted controller pause")
    parser.add_argument("--clutter-count", type=int, choices=(0,2,4))
    parser.add_argument("--clutter-reference", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.clutter_count and not args.clutter_reference:
        parser.error("Static obstacles require a matched seed reference trajectory")
    reference = args.clutter_reference.resolve() if args.clutter_reference else None
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(out)
    np.random.seed(args.seed)
    random.seed(args.seed)
    result = dict(whole_arm=args.whole_arm, seed=args.seed, success=False,
                  task="approach 12 cm above the button")
    result["policy"] = ("whole_arm" if args.whole_arm else
                        "standard" if args.collision_planner else "stock")
    result["interruption_enabled"] = args.whole_arm and not args.continuous
    monitor = None
    env = None
    try:
        env = VoxPoserRLBench(headless=True)
        env.load_task("PushButton")
        env.reset(variation=0)
        if args.clutter_count is not None:
            from rlbench_clutter import install_clutter
            monitor = install_clutter(env,args.seed,args.clutter_count,reference_path=reference,output=out)
            result["clutter"] = monitor
        if args.collision_planner:
            env.rlbench_env._action_mode.arm_action_mode._collision_checking = True
        cfg = qwen_config(get_config(config_path=str(ROOT/"VoxPoser/src/configs/rlbench_config.yaml")))
        cfg["lmp_config"]["env"]["visualize"] = False
        lmps, iface = setup_LMP(env, cfg)
        Image.fromarray(env.latest_obs.front_rgb).save(out/"initial.png")
        ticks = 0
        def interrupt_once():
            nonlocal ticks
            ticks += 1
            return not args.continuous and ticks == 17
        if args.whole_arm:
            result["plans"] = install_whole_arm_reaches(lmps, iface, seed=args.seed,
                                                       interrupted=interrupt_once)
        def affordance():
            goal = iface.detect("button")["_position_world"] + np.array([0,0,.12])
            result["camera_goal"] = goal.tolist()
            target = iface.get_empty_affordance_map()
            target[tuple(iface._world_to_voxel(goal))] = 1
            return target
        # Exercise the actual function binding exposed to generated composer code.
        lmps["composer_ui"]._variable_vars["execute"](lambda: iface.detect("gripper"),
                                                    affordance_map=affordance)
        dist = float(np.linalg.norm(env.get_ee_pos()-result["camera_goal"]))
        result.update(final_error_m=dist, success=dist<=.035)
        Image.fromarray(env.latest_obs.front_rgb).save(out/"final.png")
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        if monitor is not None:
            monitor.finalize()
            result["contact_free_success"] = (result["success"] and not monitor["arm_contact"]
                                               and not monitor["gripper_contact"])
        if env is not None:
            result["arm_action_errors"] = env.rlbench_env._action_mode.arm_action_errors
        (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result),flush=True)
        if env is not None:
            env.rlbench_env.shutdown()
    return int("error" in result)


if __name__ == "__main__":
    sys.exit(main())
