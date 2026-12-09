"""Enable PyRep's collision-aware waypoint planner while permitting intended button contact."""

from functools import wraps

from pyrep.const import ObjectType


def install_collision_planner(env) -> dict:
    """Keep native execution and reward. Mask only button shapes during path search."""
    arm = env.rlbench_env._scene.robot.arm
    button_shapes = env.task._task.get_base().get_objects_in_tree(object_type=ObjectType.SHAPE)
    get_path = arm.get_path
    stats = dict(method="PyRep linear IK then RRTConnect", calls=0, failures=0,
                 allowed_task_shapes=[shape.get_name() for shape in button_shapes])

    @wraps(get_path)
    def collision_path(position, **options):
        stats["calls"] += 1
        enabled = [shape for shape in button_shapes if shape.is_collidable()]
        try:
            for shape in enabled:
                shape.set_collidable(False)
            options["ignore_collisions"] = False
            return get_path(position, **options)
        except Exception:
            stats["failures"] += 1
            raise
        finally:
            for shape in enabled:
                shape.set_collidable(True)

    arm.get_path = collision_path
    return stats
