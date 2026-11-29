"""Offline execution bounds for actual seven-dimensional targets, without label mapping."""

import numpy as np
from .safety import step_within_limit
from .workspace import workspace_pose_allowed


def check_execution_target(observation, target, safety, *, last_gripper_target=None):
    from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh

    encoded = np.asarray(target, dtype=np.float32).astype(float).tolist()
    observation = list(observation)
    if (
        len(encoded) not in (6, 7)
        or len(observation) != 7
        or not np.isfinite([*encoded, *observation]).all()
    ):
        raise ValueError(
            "execution requires finite physical feedback and matching arm or arm-and-gripper targets"
        )
    joint_only = len(encoded) == 6
    q = encoded[:6]
    g = observation[6] if joint_only else encoded[6]
    for i, (value, lo, hi, step, old) in enumerate(
        zip(
            q,
            safety.joint_lower,
            safety.joint_upper,
            safety.max_joint_step,
            observation[:6],
            strict=True,
        )
    ):
        if not lo <= value <= hi:
            raise ValueError(f"candidate J{i + 1} outside joint bounds: {value}")
        if not step_within_limit(value, old, step):
            raise ValueError(f"candidate J{i + 1} exceeds execution step")
    if not safety.gripper_lower <= g <= safety.gripper_upper:
        raise ValueError(f"candidate gripper outside bounds: {g}")
    # Match robot._validate_gripper_target: only the exact already-dispatched
    # command may be retained across feedback drift/contact. Compare before
    # float32 conversion so a changed target cannot become an apparent hold.
    retained_gripper = joint_only or (
        last_gripper_target is not None and float(target[6]) == last_gripper_target
    )
    if not retained_gripper and not step_within_limit(g, observation[6], safety.max_gripper_step):
        raise ValueError("candidate gripper exceeds execution step")
    mdh = list(get_mdh("piper"))
    current_pose = fk_from_mdh(mdh, observation[:6])
    target_pose = fk_from_mdh(mdh, q)
    if not workspace_pose_allowed(current_pose, target_pose, observation[6], g, safety):
        raise ValueError("candidate target outside configured workspace/table clearance")
