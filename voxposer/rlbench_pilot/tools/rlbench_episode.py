"""Run one actual VoxPoser/RLBench episode and record simulator-grounded results."""

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "VoxPoser/src")]


def write_result(path: Path, result: dict) -> None:
    """Publish a complete JSON snapshot even if an episode later times out."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="PushButton")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variation", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sim-only", action="store_true", help="Check reset, cameras and object perception without LLM calls")
    parser.add_argument("--max-actions", type=int, default=500)
    parser.add_argument("--replay-programs", type=Path,
                        help="Execute previously generated programs with exact request matching")
    parser.add_argument("--button-stop", choices=("pause", "shift"),
                        help="Interrupt PushButton after four commands, optionally moving the target")
    parser.add_argument("--refresh-target", action="store_true",
                        help="Discard stale waypoints when the observed affordance map moves after a stop")
    parser.add_argument("--whole-arm-reaches", action="store_true",
                        help="Use whole-arm value-map planning for translation-only end-effector reaches")
    parser.add_argument("--clutter-count", type=int, choices=(0, 2, 4),
                        help="Add instrumented obstacles to the native PushButton scene")
    parser.add_argument("--clutter-reference", type=Path, help="Recorded nominal arm trajectory for this seed")
    parser.add_argument("--collision-planner", action="store_true",
                        help="Use collision-aware PyRep planning with intended button contacts allowed")
    args = parser.parse_args()
    if (args.clutter_count is not None or args.collision_planner) and args.task != "PushButton":
        parser.error("The quantitative clutter layouts and allowed contacts are defined for PushButton")
    reference = args.clutter_reference.resolve() if args.clutter_reference else None
    if args.clutter_count and not reference:
        parser.error("Nonempty layouts require a matching --clutter-reference")
    if args.whole_arm_reaches and (args.button_stop or args.sim_only):
        parser.error("--whole-arm-reaches requires a full episode with its own reach controller")
    if args.button_stop and (args.task != "PushButton" or args.sim_only):
        parser.error("--button-stop requires a full PushButton episode")
    if args.refresh_target and not args.button_stop:
        parser.error("--refresh-target requires --button-stop")
    bundle = json.loads(args.replay_programs.read_text()) if args.replay_programs else None
    if bundle:
        os.environ["VOXPOSER_LLM_MODEL"] = bundle["model"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(output)
    os.environ["VOXPOSER_LLM_TRACE"] = str(output / "llm_calls.jsonl")
    started = time.perf_counter()
    result = dict(task=args.task, seed=args.seed, variation=args.variation,
                  status="running", phase="initializing", success=False,
                  action_count=0, sim_only=args.sim_only, arm_action_errors=[])
    result_path = output / "episode.json"
    write_result(result_path, result)
    env = None
    frames = []
    try:
        import numpy as np
        from PIL import Image
        from arguments import get_config
        from envs.rlbench_env import VoxPoserRLBench
        from interfaces import setup_LMP
        from local_llm import qwen_config
        from utils import set_lmp_objects

        random.seed(args.seed)
        np.random.seed(args.seed)
        env = VoxPoserRLBench(headless=True)
        env.load_task(args.task)
        result["phase"] = "reset"
        descriptions, obs = env.reset(variation=args.variation)
        if args.task == "PutRubbishInBin":
            from native_rubbish import TomatoMotion
            result["native_distractors"] = TomatoMotion(env)
        if args.clutter_count is not None:
            from rlbench_clutter import install_clutter
            result["clutter"] = install_clutter(env, args.seed, args.clutter_count,
                                                reference_path=reference, output=output)
            obs = env._process_obs(env.task.get_observation())
            env.latest_obs = obs
        if args.collision_planner:
            from button_collision_planner import install_collision_planner
            result["collision_planner"] = install_collision_planner(env)
        result["instruction"] = descriptions[0]
        result["object_names"] = env.get_object_names()
        result["initial_success"] = bool(env.task._task.success()[0])
        if result["initial_success"]:
            raise RuntimeError("Scene already satisfies the success condition before any action")
        first = Image.fromarray(obs.front_rgb)
        first.save(output / "initial.png")
        frames.append(first)
        result["camera_shape"] = list(obs.front_rgb.shape)
        if not np.isfinite(obs.front_point_cloud).all():
            raise RuntimeError("Camera point cloud has nonfinite coordinates")
        if args.sim_only:
            result["perception_points"] = {
                name: len(env.get_3d_obs_by_name(name)[0]) for name in env.get_object_names()
            }
            result["status"] = "simulator_ready"
        else:
            config = qwen_config(get_config(config_path=str(ROOT / "VoxPoser/src/configs/rlbench_config.yaml")))
            config["lmp_config"]["env"]["visualize"] = False
            for cfg in config["lmp_config"]["lmps"].values():
                cfg["load_cache"] = False
                if bundle:
                    cfg.update(model=bundle["model"], temperature=bundle.get("temperature", 0),
                               max_tokens=bundle.get("max_tokens", 512))
            (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            result["model"] = config["lmp_config"]["lmps"]["planner"]["model"]
            result["phase"] = "language_and_control"
            write_result(result_path, result)
            original_apply = env.apply_action

            def tracked_apply(action):
                if result["action_count"] >= args.max_actions:
                    raise RuntimeError(f"Episode exceeded {args.max_actions} actions")
                # The environment converts quaternion order in place. Keep the
                # logged action in VoxPoser's original xyz/wxyz/gripper format.
                requested_action = np.asarray(action).copy()
                observation, reward, terminate = original_apply(action)
                result["action_count"] += 1
                # RLBench returns sparse task.success() as reward with shaped_rewards=False.
                result["success"] = result["success"] or bool(reward > 0)
                result["arm_action_errors"] = list(env.rlbench_env._action_mode.arm_action_errors)
                record = {"action": requested_action.tolist(), "reward": float(reward),
                          "terminate": bool(terminate), "ee_pose": env.get_ee_pose().tolist()}
                with (output / "actions.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                if len(frames) < 200:
                    frames.append(Image.fromarray(observation.front_rgb))
                write_result(result_path, result)
                return observation, reward, terminate

            env.apply_action = tracked_apply
            lmps, interface = setup_LMP(env, config, debug=False)
            if bundle:
                from freeze_programs import install_replay
                install_replay(lmps, bundle)
                result["frozen_trace_sha256"] = bundle["trace_sha256"]
            if args.whole_arm_reaches:
                from dynamic_voxposer import install_whole_arm_reaches
                result["whole_arm_plans"] = install_whole_arm_reaches(lmps, interface, seed=args.seed)
            if args.button_stop:
                from button_disturbance import make_button_stop
                from interruption import install_resume_monitor
                result.update(resume_events=[], condition=args.button_stop,
                              policy="refresh" if args.refresh_target else "resume")
                poll = make_button_stop(env, output, result, args.button_stop, frames)
                install_resume_monitor(lmps, interface, env, poll, args.refresh_target,
                                       result["resume_events"])
            set_lmp_objects(lmps, env.get_object_names())
            lmps["plan_ui"](result["instruction"])
            result["final_success"] = bool(env.task._task.success()[0])
            result["success"] = result["success"] or result["final_success"]
            result["status"] = "completed"
        Image.fromarray(env.latest_obs.front_rgb).save(output / "final.png")
        result["phase"] = "finished"
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if "native_distractors" in result:
            result["native_distractors"].close()
        if "clutter" in result:
            try:
                result["clutter"].finalize()
            except Exception as exc:
                result.update(status="error", instrumentation_error=str(exc))
        result["elapsed_seconds"] = time.perf_counter() - started
        # Save before simulator shutdown, which can itself fail or hang.
        write_result(result_path, result)
        if frames:
            frames[0].save(output / "action_keyframes.gif", save_all=True,
                           append_images=frames[1:], duration=200, loop=0)
        print(json.dumps(result, indent=2), flush=True)
        if env is not None:
            env.rlbench_env.shutdown()
    return 1 if result["status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
