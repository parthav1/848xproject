"""Episode outcome taxonomy (see EVAL_PROTOCOL.md). Pure functions, no simulator imports."""
import traceback

# Order = precedence when several apply; one primary outcome per episode.
OUTCOMES = ['setup_error', 'llm_error', 'perception_error', 'motion_error', 'unclassified_error', 'infra_error',
            'timeout', 'collision', 'success', 'task_failure']


class EpisodeTimeout(BaseException):
    """Wall-clock backstop, raised by SIGALRM. BaseException so `except Exception` in generated code cannot swallow it."""


class SimTimeLimit(BaseException):
    """Simulated-time episode limit reached (raised from the step callback)."""


class NonFiniteState(BaseException):
    """Non-finite robot state; BaseException so the upstream "ignore failed arm action" catch cannot swallow it."""


class ReplayCacheMiss(BaseException):
    """Program-bank replay issued a request that the replayed llm_cache does not hold."""


def classify_exception(error):
    """Return (outcome, detail) for an exception raised after the language program started."""
    if isinstance(error, SimTimeLimit):
        return 'timeout', 'sim-time limit'
    if isinstance(error, EpisodeTimeout):
        return 'infra_error', 'wall-clock backstop'
    if isinstance(error, ReplayCacheMiss):
        return 'infra_error', 'replay cache miss'
    if isinstance(error, NonFiniteState):
        return 'motion_error', 'non-finite simulator state'
    if isinstance(error, SyntaxError):
        return 'llm_error', 'syntax error in generated code'
    # envs/rlbench_env.py get_3d_obs_by_name: an unknown name fails the assert; a known object
    # with zero mask pixels in every active camera raises ValueError (oracle-mask perception).
    if isinstance(error, AssertionError) and str(error).startswith('Unknown object name'):
        return 'llm_error', 'generated code queried an object name that is not in the scene'
    if isinstance(error, ValueError) and 'not found in the scene' in str(error):
        return 'perception_error', 'known object has no visible points in any active camera'
    files = [frame.filename for frame in traceback.extract_tb(error.__traceback__)]
    simulator = [f for f in files if '/rlbench/' in f or '/pyrep/' in f]
    if simulator:
        return 'motion_error', f'raised in {simulator[-1]}'
    if files and files[-1] == '<string>':
        return 'llm_error', 'runtime error raised directly in generated code'
    return 'unclassified_error', f'raised in {files[-1] if files else "unknown"}'


def score_contacts(pairs, gripper_names, respondable, obstacle_names):
    """Collision rule (decisions.md 19). pairs: (robot shape, scene shape) overlaps; respondable: scene shape
    name -> respondable flag. Only respondable (physical) scene shapes count; overlaps with non-respondable
    meshes (lampshade, scales_body, peppers_boundary, ...) are returned as a diagnostic."""
    arm = [pair for pair in pairs if pair[0] not in gripper_names]
    gripper = [pair for pair in pairs if pair[0] in gripper_names]
    physical = [pair for pair in arm if respondable[pair[1]]]
    nonphysical = [pair for pair in arm if not respondable[pair[1]]]
    collision = bool(physical) or any(pair[1] in obstacle_names for pair in gripper)
    return dict(arm_link_contacts=arm, physical_arm_link_contacts=physical,
                nonphysical_arm_link_contacts=nonphysical, gripper_contacts=gripper, collision=collision)


def episode_outcome(reached_program, error_outcome, final_success, collision, llm_connection_errors):
    """Primary outcome. error_outcome is classify_exception(...)[0] or None if the program finished."""
    if not reached_program:
        return 'setup_error'
    if error_outcome == 'timeout' and llm_connection_errors:
        return 'infra_error'
    if error_outcome is not None:
        return error_outcome
    if collision:
        return 'collision'
    return 'success' if final_success else 'task_failure'
