"""Instrument the existing VoxPoser without changing its maps or planner."""
import hashlib
import json
import os
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

import click
import numpy as np

SOURCE = Path(__file__).resolve().parent / 'voxposer_src'
sys.path.insert(0, str(SOURCE))
from eval_taxonomy import EpisodeTimeout, NonFiniteState, ReplayCacheMiss, SimTimeLimit, classify_exception, episode_outcome, score_contacts
# decisions.md 21 (benchmark runs only, --corrected-object-names): VoxPoser's task_object_names.json maps 'meat'
# only to the chicken, so the steak variation cannot be grounded. Expose both meats by their RLBench names
# (both are always in the scene; the instruction names the one to move).
def exclusive_object_ids(name2ids):
    """decisions.md 30. VoxPoser's load_task gives an exposed object the handles of its whole RLBench subtree, so
    an exposed object nested inside another (saucepan_lid under saucepan) is part of both point clouds. Here an
    object's ids exclude the subtree of every other exposed object whose root lies inside its own subtree.
    name2ids: exposed name -> [root handle, descendant handles...]."""
    return {a: [h for h in ids if not any(h in other for b, other in name2ids.items()
                                          if b != a and other[0] in ids and other[0] != ids[0])]
            for a, ids in name2ids.items()}


CORRECTED_OBJECT_NAMES = {'meat_off_grill': [['grill', 'grill'], ['chicken', 'chicken'], ['steak', 'steak']]}


@click.command()
@click.option('--task', default='TakeLidOffSaucepan')
@click.option('--model', default='Qwen2.5-Coder-14B-Instruct')
@click.option('--endpoint', required=True)
@click.option('--endpoint2', default=None, help='Second vLLM server (suite.sbatch LLM2); requests for --repair-planner-model go there.')
@click.option('--repair-planner-model', default=None, help='--verify repair: planner re-queries use this model (verify channel iv); all other LMPs keep --model.')
@click.option('--seed', default=0, type=int)
@click.option('--instruction', default=None, help='Explicit prompt for a separate matched-scene experiment.')
@click.option('--paraphrase', default=None, type=int, help='Use RLBench description number i of the sampled variation as the instruction.')
@click.option('--map-refresh-waypoints', default=0, type=int, help='Separate closed-loop baseline: refresh maps after this many waypoints; zero preserves demo config.')
@click.option('--target-drift', is_flag=True, help='ReachTarget intervention, triggered by 5cm actual arm progress; evaluator-only event.')
@click.option('--target-drift-count', default=1, type=int, help='Number of repeated progress-triggered target shifts in the separate challenge protocol.')
@click.option('--stale-target-map', is_flag=True, help='Matched-budget baseline: freeze the first affordance map per execute call.')
@click.option('--event-target-map', is_flag=True, help='ReachTarget prototype: rebuild target map only after perceived displacement >2cm.')
@click.option('--view-pilot', type=click.Choice(['front', 'switch']), default=None, help='Separate occlusion experiment at a natively planned observation pose.')
@click.option('--view-target-shift', default=0.0, type=float, help='Separate view challenge: move hidden target along world Y before first task observation, in meters.')
@click.option('--view-occluder-size', default=0.06, type=float, help='Side length in meters for the separate view challenge.')
@click.option('--timeout-s', default=600, type=int, help='Wall-clock backstop for language program + execution (EVAL_PROTOCOL.md).')
@click.option('--sim-time-limit-s', default=120., type=float, help='Episode limit in simulated seconds from the start of the language program (EVAL_PROTOCOL.md).')
@click.option('--h2', 'use_h2', is_flag=True, help='T2 of --method uses h2_decision.H2 over the evaluator obstacles (default: recovery.NoH2).')
@click.option('--obstacle-above-target', default=0.0, type=float, help='ReachTarget T2 routing test: static cube of this side (m), 8 cm above the target, on the approach path; invisible to the cameras and to the arm planner, seen only by H2 (oracle boxes); no contact scoring.')
@click.option('--deterministic-planning', is_flag=True, help="Seeded, count-bounded IK sampling in RLBench's nonlinear-path fallback + OMPL seeded from --seed (arm_action.py, decisions.md 42).")
@click.option('--exclusive-object-ids', 'exclusive_object_ids_flag', is_flag=True, help="An exposed object's point cloud excludes the subtrees of other exposed objects nested in it (lid not part of saucepan; decisions.md 30).")
@click.option('--rlbench-early-break', is_flag=True, help="Keep RLBench's stop-on-success inside arm path traversal (E1 as first run); default off (decisions.md 26).")
@click.option('--self-occlusion', type=click.Choice(['target', 'radius']), default='target', help='--method: expected self-occlusion rule (decisions.md 25): current affordance target + held objects (default), or SPARK 12 cm self-radius (sensitivity check).')
@click.option('--settle-s', default=0.0, type=float, help='Diagnostic: simulate this many seconds with no action after the program ends, before final scoring (default 0 = EVAL_PROTOCOL).')
@click.option('--step-log', is_flag=True, help='Per simulator step: gripper open amount, grasped objects, task-object positions (trajectory.json).')
@click.option('--gif', is_flag=True, help='Render an RGB frame every 3 simulator steps into execution.gif (demo episodes only).')
@click.option('--method', type=click.Choice(['b1', 'b2', 'b3', 'b4a', 'b4b', 'ours', 'ours_boundary']), default=None,
              help='Recovery method (recovery.py); needs --map-refresh-waypoints 5. Default: plain plan_ui.')
@click.option('--perturb', default=None, help='Evaluator-only after-grasp event (perturbations.py): slip | move:<obj>:<dx>:<dy>[:<scene obj>...].')
@click.option('--map-log', is_flag=True, help='Diagnostic (decisions 46): per planner call, affordance-target centroid, path end, first gripper-close waypoint and object positions -> map_log.json.')
@click.option('--family', default=None, help='E2 paired perturbation family (perturbations.FamilyInjector): <name>:<A|B>, e.g. phase:B.')
@click.option('--family-oracle', is_flag=True, help='With --family: a scripted oracle takes over after the last event (solvability check).')
@click.option('--corrected-object-names', is_flag=True, help='Benchmark object names (decisions.md 21): MeatOffGrill exposes chicken and steak by name instead of meat -> chicken.')
@click.option('--replay', default=None, type=click.Path(exists=True, file_okay=False, path_type=Path), help='Episode dir whose llm_cache/ is replayed; no LLM server is contacted.')
@click.option('--replay-live-misses', is_flag=True, help='With --replay: a request the bank does not hold goes to --endpoint and is stored (verify repair / self-refine).')
@click.option('--verify', 'verify_mode', type=click.Choice(['check', 'abort', 'repair', 'selfrefine', 'subtask', 'edit']), default=None,
              help='Pre-execution verification (verify.py): check = dry run + checks, no execution; abort = do not execute a flagged program; repair (planner) / subtask (composer of the flagged sub-task) / edit (no LLM) / selfrefine = then execute.')
@click.option('--output', required=True, type=click.Path(path_type=Path))
def main(task, model, endpoint, endpoint2, repair_planner_model, seed, instruction, paraphrase, map_refresh_waypoints, target_drift, target_drift_count, stale_target_map, event_target_map, view_pilot, view_target_shift, view_occluder_size, timeout_s, sim_time_limit_s, deterministic_planning, exclusive_object_ids_flag, rlbench_early_break, self_occlusion, use_h2, obstacle_above_target, settle_s, step_log, gif, method, perturb, map_log, family, family_oracle, corrected_object_names, replay, replay_live_misses, verify_mode, output):
    script_start = time.monotonic()
    import openai
    from arguments import get_config
    from envs.rlbench_env import VoxPoserRLBench
    from interfaces import setup_LMP
    from utils import set_lmp_objects
    from rlbench import tasks
    from path_adapter import install
    from PIL import Image
    from LLM_cache import DiskCache
    from pyrep.backend import sim
    from pyrep.objects.object import Object

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(SOURCE)
    np.random.seed(seed)
    openai.api_key = os.environ.get('OPENAI_API_KEY', 'EMPTY')
    openai.api_base = endpoint
    original_create = openai.ChatCompletion.create
    calls = []
    connection_errors = []

    def recorded_create(**kwargs):
        called_at = time.monotonic()
        try:
            if kwargs['model'] == repair_planner_model:
                response = original_create(api_base=endpoint2, **kwargs)
            else:
                response = original_create(**kwargs)
        except openai.error.APIConnectionError as error:  # LMP retries these forever
            connection_errors.append(repr(error))
            raise
        calls.append(dict(model=response['model'], elapsed_s=time.monotonic()-called_at,
                          usage=dict(response['usage']),
                          generated_code=response['choices'][0]['message']['content']))
        (output / 'language_calls.json').write_text(json.dumps(calls, indent=2))
        return response

    def replay_miss(**kwargs):
        raise ReplayCacheMiss('request not in the replayed llm_cache')

    if replay_live_misses and replay is None:
        raise ValueError('--replay-live-misses needs --replay')
    openai.ChatCompletion.create = recorded_create if replay is None or replay_live_misses else replay_miss
    # Program bank: every LLM response of this episode is stored in <output>/llm_cache
    # (VoxPoser's DiskCache, keyed on the full request). --replay copies another episode's
    # cache here and serves every request from it.
    cache_dir = output/'llm_cache'
    shutil.rmtree(cache_dir, ignore_errors=True)
    if replay is not None:
        shutil.copytree(replay.resolve()/'llm_cache', cache_dir)
    requests = []

    class LoggedCache(DiskCache):
        def __init__(self, lmp_name):
            super().__init__(cache_dir=str(cache_dir), load_cache=replay is not None)
            self.lmp_name = lmp_name

        def __contains__(self, key):
            hit = super().__contains__(key)
            requests.append(dict(lmp=self.lmp_name, key_sha1=hashlib.sha1(json.dumps(key).encode()).hexdigest(),
                                 cached=hit, step=len(states)))
            return hit
    config = get_config('rlbench')
    config['lmp_config']['env']['visualize'] = False
    config['lmp_config']['env']['freeze_affordance_map'] = stale_target_map
    config['lmp_config']['env']['log_target_map_hash'] = True
    if map_refresh_waypoints:
        config['lmp_config']['env']['num_waypoints_per_plan'] = map_refresh_waypoints
        config['lmp_config']['env']['max_plan_iter'] = 20
    for cfg in config['lmp_config']['lmps'].values():
        cfg['model'] = model
        cfg['load_cache'] = False
    if method is not None and map_refresh_waypoints != 5:
        raise ValueError('--method needs --map-refresh-waypoints 5 (shared config, scout/baselines.md 0.2)')
    install()
    if deterministic_planning:   # before the simulator (and its OMPL plugin) starts
        from arm_action import seed_ompl
        seed_ompl(seed)
    env = VoxPoserRLBench()
    perturbation = injector = None
    if perturb is not None and family is not None:
        raise ValueError('--perturb and --family are exclusive')
    if family_oracle and family is None:
        raise ValueError('--family-oracle needs --family')
    if perturb is not None:
        from perturbations import AfterGraspPerturbation
        perturbation = AfterGraspPerturbation(perturb, env, output, sim.simGetSimulationTime)
    view_switches = []
    if view_target_shift and not view_pilot:
        raise ValueError('--view-target-shift requires --view-pilot')
    if view_pilot:
        if task != 'ReachTarget' or target_drift:
            raise ValueError('View pilot requires ReachTarget without target drift')
        sensor_config = env.rlbench_env._scene._obs_config
        def select_view(name):
            for camera in ['front', 'wrist', 'left_shoulder', 'right_shoulder', 'overhead']:
                settings = getattr(sensor_config, camera+'_camera')
                settings.rgb = settings.depth = settings.point_cloud = settings.mask = camera == name
            env.camera_names = [name]
        select_view('front')
        def switch_view():
            if env.camera_names != ['front']:
                return False
            select_view('wrist')
            env.lookat_vectors['wrist'] = env.rlbench_env._scene._cam_wrist.get_matrix()[:3, 2]
            acquired = env.task.get_observation()
            if acquired.front_rgb is not None or acquired.wrist_rgb is None:
                raise RuntimeError('Selective wrist acquisition protocol violated')
            env.latest_obs = env._process_obs(acquired)
            view_switches.append(dict(reason='queried object absent in current point cloud', to='wrist'))
            (output/'view_switches.json').write_text(json.dumps(view_switches, indent=2))
            return True
        if view_pilot == 'switch':
            env.reobserve = switch_view
    if event_target_map:
        if task != 'ReachTarget' or stale_target_map:
            raise ValueError('Event target map requires ReachTarget and cannot be combined with frozen maps')
        def observe_target():
            points = []
            for camera in env.camera_names:
                mask = getattr(env.latest_obs, f'{camera}_mask').reshape(-1)
                cloud = getattr(env.latest_obs, f'{camera}_point_cloud').reshape(-1, 3)
                points.append(cloud[np.isin(mask, env.name2ids['target sphere'])])
            points = np.concatenate(points)
            if len(points) == 0:
                raise ValueError('Target not observed; event-map prototype cannot perform active reobservation')
            return np.median(points, axis=0)
        config['lmp_config']['env']['event_target_map'] = True
        config['lmp_config']['env']['target_observer'] = observe_target
    # ReachTarget is an added diagnostic task with the same oracle object-mask
    # perception protocol as the official RLBench demo.
    if task == 'ReachTarget':
        env.task_object_names['reach_target'] = [['target sphere', 'target']]
    if corrected_object_names:
        env.task_object_names.update(CORRECTED_OBJECT_NAMES)
    if target_drift and task != 'ReachTarget':
        raise ValueError('--target-drift requires ReachTarget')
    # Upstream VoxPoser (envs/rlbench_env.py CustomMoveArmThenGripper): a failed arm action is
    # ignored and the gripper action still runs. Each failure is recorded (EVAL_PROTOCOL.md).
    mode = env.rlbench_env._action_mode
    if not rlbench_early_break:
        from arm_action import install as install_arm_action
        install_arm_action(mode.arm_action_mode)
    failed_actions = []

    def upstream_action(scene, action):
        count = int(np.prod(mode.arm_action_mode.action_shape(scene)))
        arm_action = np.array(action[:count])
        if mode._prev_arm_action is None or not np.allclose(arm_action, mode._prev_arm_action):
            try:
                mode.arm_action_mode.action(scene, arm_action)
            except Exception as error:
                failed_actions.append(dict(subtask_index=len(subtasks)-1,
                                           subtask=subtasks[-1]['query'] if subtasks else None,
                                           step=len(states), sim_time_s=sim_time(),
                                           error_type=type(error).__name__, error=str(error),
                                           cause=repr(error.__cause__) if error.__cause__ else None,
                                           target_pose=arm_action.tolist()))
        if injector is not None:
            injector.before_gripper(np.array(action[count:]), len(states))
        mode.gripper_action_mode.action(scene, np.array(action[count:]))
        mode._prev_arm_action = arm_action.copy()
        # RLBench's discrete gripper advances PyRep directly, bypassing the
        # scene-step callback. Check its final state before the next action.
        observe()

    mode.action = upstream_action
    states, frames, subtasks = [], [], []
    sim_start = None

    def sim_time():
        return sim.simGetSimulationTime() - sim_start if sim_start is not None else 0.

    start = time.monotonic()
    intervention = None
    interventions = []
    timers = dict(planner_s=0., execution_s=0., evaluator_s=0.)
    gripper_names, obstacle_names, respondable = set(), set(), {}
    obstacles, box_obs, h2, ik_sampler = [], dict(previous=None, latest=None), None, None
    obstacle_size = {}   # handle -> cube side (m) of each H2 evaluator obstacle
    map_records = []     # --map-log

    def observe():
        nonlocal intervention, drift_anchor
        started = time.monotonic()
        # The actor uses simulator state solely to apply the benchmark event.
        # No event flag, target pose or event time is passed to the LLM/maps.
        if target_drift and len(interventions) < target_drift_count and np.linalg.norm(env.task._robot.arm.get_tip().get_position()-drift_anchor) > .05:
            from pyrep.objects.shape import Shape
            sphere = Shape('target')
            before = sphere.get_position()
            after = before.copy()
            after[1] += -.1 if before[1] > 0 else .1
            sphere.set_position(after)
            intervention = dict(step=len(states), before=before.tolist(), after=after.tolist(),
                                trigger='actual tip progress greater than5cm; evaluator only')
            interventions.append(intervention)
            drift_anchor = env.task._robot.arm.get_tip().get_position().copy()
            (output/'intervention.json').write_text(json.dumps(intervention, indent=2))
            (output/'interventions.json').write_text(json.dumps(interventions, indent=2))
        if perturbation is not None:
            perturbation(len(states))
        if injector is not None:
            injector.on_step(len(states))
        # timestamped oracle boxes for H2 (evaluator obstacles only); observe() also runs after discrete gripper
        # actions at an unchanged sim time, and two observations with equal time break the velocity forecast
        if obstacles and (box_obs['latest'] is None or sim.simGetSimulationTime() > box_obs['latest']['time_s']):
            box_obs['previous'] = box_obs['latest']
            box_obs['latest'] = dict(time_s=sim.simGetSimulationTime(), boxes=[
                dict(position=o.get_position().tolist(), size=obstacle_size[o.get_handle()]) for o in obstacles])
        success, terminate = env.task._task.success()
        tip = env.task._robot.arm.get_tip().get_position()
        joints = env.task._robot.arm.get_joint_positions()
        if not np.isfinite(tip).all() or not np.isfinite(joints).all():
            raise NonFiniteState('Simulator produced non-finite robot state')
        contacts = [(link.get_name(), obj.get_name()) for link in robot_shapes
                    for obj in scene_shapes if obj.get_handle() not in robot_ids
                    and link.is_collidable() and obj.is_collidable() and link.check_collision(obj)]
        states.append(dict(step=len(states), time_s=time.monotonic()-start, sim_time_s=sim_time(),
                           subtask=len(subtasks)-1,
                           success=bool(success), terminate=bool(terminate),
                           contacts=contacts,
                           active_views=env.camera_names.copy(),
                           joints=joints, tip=tip.tolist()))
        if step_log:
            gripper = env.task._robot.gripper
            states[-1].update(gripper_open_amount=list(gripper.get_open_amount()),
                              grasped=[o.get_name() for o in gripper.get_grasped_objects()],
                              objects=object_positions(), last_action=None if env.latest_action is None
                              else np.asarray(env.latest_action).tolist())
        if gif and (terminate or len(states) % 3 == 0):
            frames.append(Image.fromarray(getattr(env.task.get_observation(), env.camera_names[0]+'_rgb')))
        # No early stop on RLBench `terminate`: success is scored on the final state.
        timers['evaluator_s'] += time.monotonic()-started
        if sim_time() > sim_time_limit_s:
            raise SimTimeLimit()

    result = dict(task=task, model=model, seed=seed, dtype='bfloat16',
                  map_refresh_waypoints=map_refresh_waypoints, target_drift=target_drift,
                  target_drift_count=target_drift_count if target_drift else 0,
                  stale_target_map=stale_target_map,
                  event_target_map=event_target_map,
                  view_pilot=view_pilot,
                  view_target_shift_m=view_target_shift,
                  view_occluder_size_m=view_occluder_size if view_pilot else None,
                  view_case_valid=None,
                  perception='RLBench ground-truth object masks; not visual detector validation',
                  path_adapter='exact consecutive duplicate removal; zero-length no-op',
                  dtype_source='server launch configuration',
                  instruction=None, reached_language_program=False, timeout_s=timeout_s,
                  sim_time_limit_s=sim_time_limit_s, motion_mode='upstream non-strict (failed arm action ignored, recorded)',
                  gif=gif, settle_s=settle_s, rlbench_early_break=rlbench_early_break,
                  exclusive_object_ids=exclusive_object_ids_flag, deterministic_planning=deterministic_planning,
                  self_occlusion=self_occlusion if method else None, method=method, perturb=perturb, corrected_object_names=corrected_object_names, family=family, family_oracle=family_oracle, map_log=map_log, replayed_from=str(replay.resolve()) if replay is not None else None,
                  replay_live_misses=replay_live_misses, verify=verify_mode, repair_planner_model=repair_planner_model)
    program_start = None

    def object_positions():
        return {name: Object.get_object(ids[0]).get_position().tolist() for name, ids in env.name2ids.items()}

    def on_alarm(signum, frame):
        raise EpisodeTimeout()
    signal.signal(signal.SIGALRM, on_alarm)
    try:
        env.load_task(getattr(tasks, task))
        if exclusive_object_ids_flag:
            result['object_ids_upstream'] = {n: list(ids) for n, ids in env.name2ids.items()}
            env.name2ids = exclusive_object_ids(env.name2ids)
            env.id2name = {h: n for n, ids in env.name2ids.items() for h in ids}
            result['object_ids'] = env.name2ids
        if deterministic_planning:
            from arm_action import install_deterministic_planning
            ik_sampler = install_deterministic_planning(env.rlbench_env._pyrep, env.task._robot.arm, seed)
        descriptions, _ = env.reset()
        if view_pilot:
            from pyrep.objects.shape import Shape
            from pyrep.const import PrimitiveShape
            sphere = Shape('target')
            arm = env.task._robot.arm
            path = arm.get_path(sphere.get_position()+[0, 0, .3], quaternion=arm.get_tip().get_quaternion())
            for _ in range(300):
                done = path.step()
                env.rlbench_env._scene.step()
                if done:
                    break
            if not done:
                raise RuntimeError('Observation-pose setup did not finish')
            center = sphere.get_position()
            front = env.rlbench_env._scene._cam_front.get_position()
            box = Shape.create(PrimitiveShape.CUBOID, [view_occluder_size]*3, static=True, respondable=True,
                               position=center+.25*(front-center), color=[.4]*3)
            box.set_collidable(True)
            if view_target_shift:
                before = sphere.get_position()
                sphere.set_position(before + [0, view_target_shift, 0])
                result['evaluator_hidden_shift'] = dict(before=before.tolist(), after=sphere.get_position().tolist(),
                                                       timing='after occluder placement, before first task observation')
            env.latest_obs = env._process_obs(env.task.get_observation())
            target_ids = env.name2ids['target sphere']
            visible = int(np.isin(env.latest_obs.front_mask, target_ids).sum())
            result['evaluator_front_target_pixels'] = visible
            result['view_case_valid'] = visible == 0
            if visible:
                raise RuntimeError('Occlusion case invalid: target visible from front')
            result['evaluator_occluder_position'] = box.get_position().tolist()
            result['evaluator_occluder_name'] = box.get_name()
            obstacle_names.add(box.get_name())
        initial_tip = env.task._robot.arm.get_tip().get_position().copy()
        drift_anchor = initial_tip.copy()
        if obstacle_above_target:
            if task != 'ReachTarget':
                raise ValueError('--obstacle-above-target requires ReachTarget')
            from pyrep.objects.shape import Shape
            from pyrep.const import PrimitiveShape
            box = Shape.create(PrimitiveShape.CUBOID, [obstacle_above_target]*3, static=True, respondable=False,
                               position=Shape('target').get_position() + [0, 0, .08], color=[.9, .1, .1])
            box.set_collidable(False)   # not an obstacle for RLBench's arm planner (and not contact-scored)
            box.set_renderable(False)   # not in the cameras: VoxPoser's maps do not avoid it; only H2 sees it
            obstacles.append(box)
            obstacle_size[box.get_handle()] = obstacle_above_target
            result['evaluator_obstacle'] = dict(name=box.get_name(), size=obstacle_above_target,
                                                position=box.get_position().tolist())
        result['initial_joints'] = env.task._robot.arm.get_joint_positions()
        result['initial_tip'] = initial_tip.tolist()
        if task == 'ReachTarget':
            from pyrep.objects.shape import Shape
            result['evaluator_initial_target'] = Shape('target').get_position().tolist()
        Image.fromarray(env.latest_obs.front_rgb).save(output/'initial_front.png')
        result['variation'] = env.task._variation_number
        result['descriptions'] = list(descriptions)
        result['initial_object_positions'] = object_positions()
        if family is not None:
            import perturbations as families

            def add_shape(shape, obstacle):     # evaluator-added shape: contact-checked from now on
                scene_shapes.append(shape)
                respondable[shape.get_name()] = bool(shape.is_respondable())
                if obstacle:                     # family obstacles are cubes; H2 reads them as oracle boxes (E4b)
                    obstacle_names.add(shape.get_name())
                    b = shape.get_bounding_box()
                    assert np.allclose([b[1] - b[0], b[3] - b[2]], b[5] - b[4]), 'H2 boxes are cubes'
                    obstacles.append(shape)
                    obstacle_size[shape.get_handle()] = float(b[1] - b[0])

            def remove_shape(shape):
                scene_shapes[:] = [s for s in scene_shapes if s.get_handle() != shape.get_handle()]
                obstacles[:] = [o for o in obstacles if o.get_handle() != shape.get_handle()]
            injector = families.FamilyInjector(family, task, env, subtasks, sim_time, output, add_shape, remove_shape,
                                         family_oracle, None if replay is None else replay.resolve())
        from pyrep.const import ObjectType
        # exclude_base=False: the hand 'Panda_gripper' is the gripper's base object, so the default
        # tree omits it and hand contacts were counted as arm-link contacts.
        gripper_shapes = env.task._robot.gripper.get_objects_in_tree(object_type=ObjectType.SHAPE, exclude_base=False)
        gripper_names.update(obj.get_name() for obj in gripper_shapes)
        robot_shapes = list({obj.get_handle(): obj for obj in
                             env.task._robot.arm.get_objects_in_tree(object_type=ObjectType.SHAPE) + gripper_shapes}.values())
        robot_ids = {obj.get_handle() for obj in robot_shapes}
        scene_shapes = env.rlbench_env._pyrep.get_objects_in_tree(object_type=ObjectType.SHAPE)
        # decisions.md 19: only respondable scene shapes count as collisions (flags read once, at setup).
        respondable.update({obj.get_name(): bool(obj.is_respondable()) for obj in scene_shapes})
        if injector is not None:
            injector.prepare()
        # Consume the same selection draw even when overriding the prompt so
        # downstream randomized motion control retains the same seed stream.
        sampled_instruction = str(np.random.choice(descriptions))
        result['sampled_instruction'] = sampled_instruction
        if instruction is not None and paraphrase is not None:
            raise ValueError('--instruction and --paraphrase are exclusive')
        if paraphrase is not None:
            instruction_used = descriptions[paraphrase]
        else:
            instruction_used = sampled_instruction if instruction is None else instruction
        result['instruction'] = instruction_used
        result['paraphrase'] = paraphrase
        result['instruction_override'] = instruction is not None
        lmps, lmp_env = setup_LMP(env, config, debug=False)
        for name, lmp in lmps.items():
            lmp._cache = LoggedCache(name)
        set_lmp_objects(lmps, env.get_object_names())
        # Sub-task recorder: the planner program calls composer("...") through this shared dict
        # (setup_LMP variable_vars); the keys, hence the prompts, are unchanged.
        variable_vars = lmps['plan_ui']._variable_vars
        composer = variable_vars['composer']

        def recorded_composer(query, **kwargs):
            subtasks.append(dict(index=len(subtasks), query=query, start_step=len(states), start_sim_time_s=sim_time()))
            try:
                return composer(query, **kwargs)
            finally:
                subtasks[-1].update(end_step=len(states), end_sim_time_s=sim_time())
        variable_vars['composer'] = recorded_composer

        def timed(name, function):
            def wrapper(*args, **kwargs):
                started = time.monotonic()
                try:
                    return function(*args, **kwargs)
                finally:
                    timers[name] += time.monotonic()-started
            return wrapper
        lmp_env._planner.optimize = timed('planner_s', lmp_env._planner.optimize)
        if map_log:
            optimize, path2traj = lmp_env._planner.optimize, lmp_env._path2traj

            def logged_optimize(start_pos, target_map, *args, **kwargs):
                path, info = optimize(start_pos, target_map, *args, **kwargs)
                targets = lmp_env._voxel_to_world(info['targets_voxel'])
                map_records.append(dict(step=len(states), sim_time_s=sim_time(), subtask=len(subtasks) - 1,
                                        start=lmp_env._voxel_to_world(np.asarray(start_pos)).tolist(),
                                        target_centroid=targets.mean(0).tolist(), n_targets=len(targets),
                                        path_end=lmp_env._voxel_to_world(np.asarray(path[-1])).tolist(),
                                        objects=object_positions()))
                return path, info

            def logged_path2traj(path, rotation_map, velocity_map, gripper_map):
                traj = path2traj(path, rotation_map, velocity_map, gripper_map)
                # annotate only the record of the planner call this conversion belongs to (program_trace dry runs
                # also call _path2traj, with no planner call before it)
                if not map_records or 'first_close_waypoint' in map_records[-1]:
                    return traj
                closing = next((w for w in traj if w[3] == 0), None)
                map_records[-1].update(first_close_waypoint=None if closing is None else np.asarray(closing[0]).tolist(),
                                       gripper_map_close_voxels=int((gripper_map == 0).sum()))
                return traj
            lmp_env._planner.optimize = logged_optimize
            lmp_env._path2traj = logged_path2traj
        env.apply_action = timed('execution_s', env.apply_action)
        env.rlbench_env._scene.register_step_callback(observe)
        result['reached_language_program'] = True
        program_start = time.monotonic()
        sim_start = sim.simGetSimulationTime()
        signal.alarm(timeout_s)
        if verify_mode is not None:
            import verify
            from effect_model import goal
            from program_trace import ProgramTrace
            trace = ProgramTrace(lmps, lmp_env, env, sim.simGetSimulationTime)
            rounds = verify.run(trace, env, result['instruction'], goal(task, env.task._variation_number, corrected_object_names), verify_mode,
                                repair_planner_model)
            (output/'verify.json').write_text(json.dumps(rounds, indent=1))
            flagged = bool(rounds[0]['flags'])
            result['verify_summary'] = dict(mode=verify_mode, rounds=len(rounds), flagged_initial=flagged,
                                            checks_initial=sorted({f['check'] for f in rounds[0]['flags']}),
                                            flagged_final=bool(rounds[-1]['flags']), program_initial=rounds[0]['program'],
                                            program_final=rounds[-1]['program'], changed=rounds[-1]['program'] != rounds[0]['program'])
            for name, function in trace.original.items():   # execution runs on VoxPoser's own entries (B0 path)
                variable_vars[name] = function
            execute_program = verify_mode in ('repair', 'selfrefine', 'subtask', 'edit') or (verify_mode == 'abort' and not flagged)
            if execute_program and rounds[-1]['facts']['error'] is not None and rounds[-1]['facts']['error']['stage'] == 'planner':
                lmps['plan_ui'](rounds[-1]['query'])  # the cached planner output raises its error again, as in B0
            elif execute_program and method is None:
                for text in rounds[-1]['program']:
                    variable_vars['composer'](text)
            elif execute_program:   # E2: the verified/repaired program, executed by the recovery method (same program)
                from recovery import Episode, NoH2
                from effect_model import goal
                episode = Episode(method, lmps, lmp_env, env, goal(task, env.task._variation_number, corrected_object_names),
                                  result['instruction'], output,
                                  sim.simGetSimulationTime, sim_time_limit_s, NoH2(), self_occlusion,
                                  program=rounds[-1]['program'])
                result['recovery'] = episode.run()
        elif method is None:
            lmps['plan_ui'](result['instruction'])
        else:
            from recovery import Episode, NoH2
            h2 = NoH2()
            if use_h2:
                from h2_decision import H2
                h2 = H2(env.rlbench_env._pyrep, env.task._robot.arm,
                        observations=lambda: (box_obs['previous'], box_obs['latest']), hide=lambda: list(obstacles),
                        step=env.rlbench_env._scene.step, dt=env.rlbench_env._pyrep.get_simulation_timestep())
            from effect_model import goal
            episode = Episode(method, lmps, lmp_env, env, goal(task, env.task._variation_number, corrected_object_names),
                              result['instruction'], output,
                              sim.simGetSimulationTime, sim_time_limit_s, h2, self_occlusion)
            result['recovery'] = episode.run()
        for _ in range(round(settle_s / env.rlbench_env._pyrep.get_simulation_timestep())):
            env.rlbench_env._scene.step()   # evaluator-only settling, recorded by the step callback
        signal.alarm(0)
        result['status'] = 'program_finished'
    except BaseException as error:
        signal.alarm(0)
        if injector is not None and isinstance(error, families.OracleTakeover):
            signal.alarm(timeout_s)
            result['oracle'] = injector.oracle()
            signal.alarm(0)
            result.update(status='oracle', error_outcome='oracle', error_detail='scripted oracle after the last event')
        else:
            outcome, detail = classify_exception(error) if result['reached_language_program'] else ('setup_error', 'before language program')
            result.update(status='error', error=repr(error), error_outcome=outcome, error_detail=detail,
                          error_traceback=traceback.format_exc())
            traceback.print_exc()
    finally:
        try:
            success = env.task._task.success()[0] if env.task is not None else None
            pairs = sorted({tuple(pair) for state in states for pair in state['contacts']})
            contacts = score_contacts(pairs, gripper_names, respondable, obstacle_names)
            collision = contacts['collision']
            first_success = next((state for state in states if state['success']), None)
            final = None if success is None else bool(success)
            llm_s = sum(call['elapsed_s'] for call in calls)
            program_s = time.monotonic()-program_start if program_start is not None else 0.
            result.update(final_success=final,
                          success_ever=first_success is not None,
                          undo=first_success is not None and final is False,
                          first_success_time_s=first_success['time_s'] if first_success else None,
                          first_success_sim_time_s=first_success['sim_time_s'] if first_success else None,
                          first_success_subtask=first_success['subtask'] if first_success else None,
                          sim_time_s=sim_time(), trajectory_states=len(states),
                          subtasks=subtasks, failed_arm_actions=failed_actions,
                          n_failed_arm_actions=len(failed_actions),
                          final_object_positions=object_positions() if env.task is not None and env.name2ids else None,
                          llm_requests=len(requests), llm_requests_cached=sum(r['cached'] for r in requests),
                          arm_link_contacts=contacts['arm_link_contacts'],
                          physical_arm_link_contacts=contacts['physical_arm_link_contacts'],
                          nonphysical_arm_link_contacts=contacts['nonphysical_arm_link_contacts'],
                          gripper_contacts=contacts['gripper_contacts'], collision_rule='respondable scene shapes only (decisions.md 19)',
                          evaluator_obstacles=sorted(obstacle_names), collision=collision,
                          llm_connection_errors=len(connection_errors),
                          outcome=episode_outcome(result['reached_language_program'], result.get('error_outcome'),
                                                  final, collision, len(connection_errors)),
                          completed_interventions=len(interventions),
                          ik_sampling_calls=None if ik_sampler is None else ik_sampler.calls,
                          perturbations=perturbation.records if perturbation is not None else injector.records if injector is not None else None,
                          h2_log=h2.log if use_h2 and h2 is not None else None,
                          h2_box_observation=box_obs['latest'],
                          active_view_switches=len(view_switches),
                          elapsed_s=time.monotonic()-start,
                          timing_s=dict(launch=start-script_start, program=program_s, llm=llm_s, llm_calls=len(calls),
                                        voxposer_planner=timers['planner_s'],
                                        execution_incl_evaluator=timers['execution_s'],
                                        evaluator_checks_and_frames=timers['evaluator_s'],
                                        other=program_s-llm_s-timers['planner_s']-timers['execution_s']))
            (output/'trajectory.json').write_text(json.dumps(states, indent=2))
            if map_log:
                (output/'map_log.json').write_text(json.dumps(map_records, indent=1))
            (output/'llm_requests.json').write_text(json.dumps(requests, indent=2))
            # result.json last and atomically: the suite runner treats its existence as "episode done".
            (output/'result.json.tmp').write_text(json.dumps(result, indent=2))
            os.replace(output/'result.json.tmp', output/'result.json')
            if frames:
                frames[0].save(output/'execution.gif', save_all=True, append_images=frames[1:], duration=150, loop=0)
        finally:
            env.rlbench_env.shutdown()


if __name__ == '__main__':
    main()
