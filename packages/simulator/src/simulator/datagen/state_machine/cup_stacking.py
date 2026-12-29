"""State machine for the Franka cup-stacking task."""

from __future__ import annotations

import math
import os

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
_BLUE_CUP_NAME = "blue_cup"
_PINK_CUP_NAME = "pink_cup"
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
_IK_DLS_LAMBDA = 0.01

_HOVER_Z_OFFSET = 0.15
_GRASP_Z_OFFSET = 0.08
# Descend only once the hand is centred over the cup. Without this gate the hand, still
# ~2 cm off at the far edge of the eval area (where the stretched arm tracks slowly), came
# down on the cup rim and the grasp closed on air.
_APPROACH_XY_GATE = 0.008
_LIFT_Z_OFFSET = 0.25
# Hold the transport phase until the hand is over the pink cup. With the cups far apart
# (blue at the left edge of the eval area) the 120-step transport ended ~3-5 cm short and the
# cup was lowered and released beside the pink cup. Extra steps come out of MAX_STEPS slack.
_PLACE_XY_GATE = 0.004
_PLACE_MAX_EXTRA_STEPS = 90
# Align the blue cup itself (not the hand) over the pink cup: the cup sits ~0.3-0.7 cm off the
# hand centre after the grasp, and releasing with the cups >1.2 cm apart tips the blue cup over.
# Phase 5 is held (bounded) until the cups are within _RELEASE_XY_GATE.
_RELEASE_XY_GATE = 0.004
_RELEASE_MAX_EXTRA_STEPS = 0  # holding while pressed on the pink cup pushed it 2-3 cm sideways
_RELEASE_Z_OFFSET = 0.09
# Slow placement (SM_SLOW_PLACE=1, off by default). Models trained on the demos above aligned the cups well
# but ~1/3 of the stacks that reached the success pose fell within 0.25 s of the release, and those came down
# faster (3.0 vs 2.5 cm in the last 0.25 s). The base demo drops 16 cm in ~9 steps (1.8 cm/step) and opens
# at once. With SM_SLOW_PLACE phase 5 goes fast to _SLOW_Z_OFFSET above the release height, then lowers at
# _SLOW_LOWER_SPEED, holds the cup on the pink cup before opening, and phase 7 first lifts straight up slowly.
# The hand target above (+0.09 m) lies ~7 cm below where the hand stops once the cup is seated (hand ~0.16-0.18 m
# above the pink cup root), so the base demo keeps pressing down while opening. In slow mode the moved cup's own
# height is controlled: fast to _SLOW_Z_OFFSET above the seat, then down at _SLOW_LOWER_SPEED per step; once the
# cup is seated (dz <= _SLOW_SEAT_DZ + 1.5 mm) the hand z is frozen there (no pressing) for opening and the lift.
# (v1 held the cup pressed for 20 steps -> 2/40 kept; v2 opened while pressing -> fingers slid down, 29/40.)
# Hand height above the base cup root at the short point (S6). 0.21 was too low: the moved cup hit the side of the
# base cup while sliding over and stopped 6.5-7 cm away (one cup diameter), 0/16 kept (12/25). SM_PLACE_DART_Z overrides.
_PLACE_DART_Z = float(os.environ.get("SM_PLACE_DART_Z", "0.25"))
_PLACE_DART_STEPS = 80  # of the 120 transport steps spent at the short point before sliding over the target
_SLOW_SEAT_DZ = 0.092  # moved-cup root above the other cup's root when stacked (measured 9.16-9.30 cm)
_SLOW_Z_OFFSET = 0.03
_SLOW_FAST_STEPS = 15
_SLOW_LOWER_SPEED = 0.0015
_SLOW_PLACE_STEPS = 48  # 15 fast + 20 lowering + settle (the cup lags the ramp ~5 steps)
_SLOW_LATCH_STEP = 30  # from here (cup < 1 cm above the seat) the hand xy target is frozen: no chasing on contact
_SLOW_LIFT_SPEED = 0.003
_GRIPPER_DOWN_ROLL_W = math.pi
_GRIPPER_DOWN_PITCH_W = 0.0
_GRIPPER_DOWN_YAW_OFFSET_RANGE = (-0.15, 0.15)

_SUCCESS_X_RANGE = (-0.05, 0.05)
_SUCCESS_Y_RANGE = (-0.05, 0.05)
_SUCCESS_Z_RANGE = (0.08, 0.10)

_FRANKA_REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}


def _constant_gripper(num_envs: int, device: torch.device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


def _clamp_delta(delta: torch.Tensor, max_norm: float = _MAX_CARTESIAN_DELTA) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return delta * scale


def _shortest_quat(quat: torch.Tensor) -> torch.Tensor:
    return torch.where(quat[:, 0:1] < 0.0, -quat, quat)


def _find_body_index(robot, body_name: str) -> int:
    if hasattr(robot, "find_bodies"):
        body_ids, _ = robot.find_bodies(body_name)
        if len(body_ids) > 0:
            return int(body_ids[0])

    body_names = getattr(robot.data, "body_names", None)
    if body_names is not None and body_name in body_names:
        return body_names.index(body_name)

    return -1

# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class CupStackingStateMachine(StateMachineBase):
    """Scripted Franka policy for placing the blue cup on the pink cup.

    The cup-stacking environment inherits ``SingleArmFrankaTaskEnvCfg``.  When
    configured with the Franka keyboard/gamepad action setup, the action vector
    is:

    ``[panda_joint1, ..., panda_joint7, gripper]``.

    This state machine therefore tracks world-space waypoints internally and
    converts clipped end-effector pose errors into joint-position targets before
    returning actions.
    """

    MAX_STEPS: int = 830  # 660 scripted steps + up to 90 + 45 gate steps + slack

    def __init__(self) -> None:
        self._step_count: int = 0
        self._episode_done: bool = False
        self._ee_body_idx: int = -1
        self._jacobi_body_idx: int = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._initial_ee_pos_w: torch.Tensor | None = None
        self._rest_ee_pos_w: torch.Tensor | None = None
        self._rest_joint_pos: torch.Tensor | None = None
        self._home_start_pos: torch.Tensor | None = None
        self._blue_lift_target_w: torch.Tensor | None = None
        self._pink_above_target_w: torch.Tensor | None = None
        self._pink_stack_target_w: torch.Tensor | None = None
        self._pink_retreat_target_w: torch.Tensor | None = None
        self._gripper_down_yaw_w: torch.Tensor | None = None
        self._gripper_down_yaw_offset_w: torch.Tensor | None = None
        self._event: int = 0
        self._centred: torch.Tensor | None = None
        self._over_pink: bool = True
        self._place_extra: int = 0
        self._aligned: bool = True
        self._release_extra: int = 0
        self._grasp_off: torch.Tensor | None = None
        self._events_dt = [
            160,  # Phase 0: Move above the blue cup
            110,  # Phase 1: Approach down to the blue cup (centre first, then descend)
            20,  # Phase 2: Close gripper to grasp
            100,  # Phase 3: Lift blue cup upward
            120,  # Phase 4: Move blue cup above the pink cup
            40,  # Phase 5: Lower/place
            30,  # Phase 6: Open the gripper in place (the cup settles on the pink cup before the hand moves)
            80,  # Phase 7: Move up and away
        ]
        self._slow_place = os.environ.get("SM_SLOW_PLACE", "0") == "1"
        self._slow_xy: torch.Tensor | None = None
        self._slow_z: torch.Tensor | None = None
        if self._slow_place:
            self._events_dt[5] = _SLOW_PLACE_STEPS

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        """Record the Franka rest-pose joint state and end-effector position."""
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        joint_names = list(robot.data.joint_names)
        missing_joint_names = [
            joint_name for joint_name in _FRANKA_ARM_JOINT_NAMES if joint_name not in joint_names
        ]
        if missing_joint_names:
            raise ValueError(f"Could not find required Franka joints {missing_joint_names} in joints: {joint_names}")
        self._arm_joint_ids = [joint_names.index(joint_name) for joint_name in _FRANKA_ARM_JOINT_NAMES]

        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find required body '{_EE_BODY_NAME}' in Franka bodies.")
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [joint_id + 6 for joint_id in self._arm_joint_ids]

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                self._rest_joint_pos[:, idx] = _FRANKA_REST_JOINT_POS[name]

        robot.write_joint_state_to_sim(
            position=self._rest_joint_pos,
            velocity=torch.zeros_like(self._rest_joint_pos),
        )
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        self._rest_ee_pos_w = self._ee_pos_w(robot).clone()

    def _cup_positions_w(self, env) -> tuple[torch.Tensor, torch.Tensor]:
        """World positions (copies) of the cup to pick up and the cup to stack it on, per env.

        The base task always moves the blue cup onto the pink cup. Subclasses can swap the roles per
        env (CupStackingInstructStateMachine). Below, ``blue_cup_*`` means the cup being moved and
        ``pink_cup_*`` the cup it is stacked on."""
        return (env.scene[_BLUE_CUP_NAME].data.root_pos_w.clone(),
                env.scene[_PINK_CUP_NAME].data.root_pos_w.clone())

    def success_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: which envs have the moved cup centered over and above the other cup."""
        blue_cup_pos, pink_cup_pos = self._cup_positions_w(env)
        blue_cup_pos = blue_cup_pos - env.scene.env_origins
        pink_cup_pos = pink_cup_pos - env.scene.env_origins

        done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        done = torch.logical_and(done, blue_cup_pos[:, 0] < pink_cup_pos[:, 0] + _SUCCESS_X_RANGE[1])
        done = torch.logical_and(done, blue_cup_pos[:, 0] > pink_cup_pos[:, 0] + _SUCCESS_X_RANGE[0])
        done = torch.logical_and(done, blue_cup_pos[:, 1] < pink_cup_pos[:, 1] + _SUCCESS_Y_RANGE[1])
        done = torch.logical_and(done, blue_cup_pos[:, 1] > pink_cup_pos[:, 1] + _SUCCESS_Y_RANGE[0])
        # Keep only demos that end with the blue cup resting on the pink cup (not toppled beside it).
        dz = blue_cup_pos[:, 2] - pink_cup_pos[:, 2]
        done = torch.logical_and(done, (dz > _SUCCESS_Z_RANGE[0]) & (dz < _SUCCESS_Z_RANGE[1]))
        return done

    def check_success(self, env) -> bool:
        """True when every env completed the task."""
        return bool(self.success_mask(env).all().item())

    def pre_step(self, env) -> None:
        """No direct joint override is needed for the cup-stacking phases."""

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]

        blue_cup_pos_w, pink_cup_pos_w = self._cup_positions_w(env)  # moved cup, cup to stack on
        target_cup_root_w = pink_cup_pos_w.clone()

        device = env.device
        num_envs = env.num_envs
        step = self._step_count

        if step == 0:
            if self._event == 0:
                self._initial_ee_pos_w = self._ee_pos_w(robot).clone()

        target_quat_w = self._gripper_down_quat_w(robot, num_envs, device, robot.data.root_quat_w.dtype)
        if self._event == 3 and step == self._events_dt[3] - 1:  # end of the lift: cup hangs still in the hand
            self._grasp_off = self._ee_pos_w(robot)[:, :2] - blue_cup_pos_w[:, :2]
        if self._event >= 4 and self._grasp_off is not None:
            pink_cup_pos_w[:, :2] += self._grasp_off  # hand target that puts the blue cup over the pink cup
        cup_err = torch.linalg.norm(blue_cup_pos_w[:, :2] - target_cup_root_w[:, :2], dim=-1)
        if self._event == 0:
            target_pos_w, gripper_cmd = self._phase_move_above_target(blue_cup_pos_w, num_envs, device)
        elif self._event == 1:
            target_pos_w, gripper_cmd = self._phase_approach_blue(blue_cup_pos_w, num_envs, device)
            xy_err = torch.linalg.norm(self._ee_pos_w(robot)[:, :2] - blue_cup_pos_w[:, :2], dim=-1)
            hover_z = blue_cup_pos_w[:, 2] + _HOVER_Z_OFFSET
            if self._centred is None or self._centred.shape[0] != num_envs:
                self._centred = torch.zeros(num_envs, dtype=torch.bool, device=device)
            self._centred |= xy_err <= _APPROACH_XY_GATE  # latch: once centred, keep descending
            target_pos_w[:, 2] = torch.where(self._centred, target_pos_w[:, 2], hover_z)
        elif self._event == 2:
            target_pos_w, gripper_cmd = self._phase_grasp_blue(blue_cup_pos_w, num_envs, device)
        elif self._event == 3:
            target_pos_w, gripper_cmd = self._phase_lift_blue(blue_cup_pos_w, num_envs, device)
        elif self._event == 4:
            target_pos_w, gripper_cmd = self._phase_move_above_pink(pink_cup_pos_w, num_envs, device)
            self._over_pink = bool((cup_err <= _PLACE_XY_GATE).all())  # envs share one timeline
        elif self._event == 5:
            target_pos_w, gripper_cmd = self._phase_lower_to_release(pink_cup_pos_w, num_envs, device)
            self._aligned = bool((cup_err <= _RELEASE_XY_GATE).all())
            if self._slow_place and os.environ.get("SM_DEBUG") and step in (0, 15, 30, 35, 38, 41):
                dz = (blue_cup_pos_w[:, 2] - target_cup_root_w[:, 2]) * 100
                print(f"[SM_DEBUG] phase5 step {step}: cup-cup xy cm {[round(v * 100, 2) for v in cup_err.tolist()]} "
                      f"dz cm {[round(v, 2) for v in dz.tolist()]}", flush=True)
        elif self._event == 6:
            target_pos_w, gripper_cmd = self._phase_open_in_place(pink_cup_pos_w, num_envs, device)
            if step == 0 and os.environ.get("SM_DEBUG"):
                print(f"[SM_DEBUG] release cup-cup xy cm: {[round(v * 100, 2) for v in cup_err.tolist()]} "
                      f"off={[round(v * 100, 2) for v in self._grasp_off.norm(dim=-1).tolist()]} "
                      f"hand-pink={[round(v * 100, 2) for v in (self._ee_pos_w(robot)[:, :2] - target_cup_root_w[:, :2]).norm(dim=-1).tolist()]} "
                      f"extra4={self._place_extra} extra5={self._release_extra} "
                      f"forms={getattr(env, 'object_reference_forms', None)} "
                      f"target_xy={[[round(v, 3) for v in r] for r in (target_cup_root_w[:, :2] - env.scene.env_origins[:, :2]).tolist()]} "
                      f"moved_xy={[[round(v, 3) for v in r] for r in (blue_cup_pos_w[:, :2] - env.scene.env_origins[:, :2]).tolist()]}", flush=True)
        else:
            target_pos_w, gripper_cmd = self._phase_lift_away(pink_cup_pos_w, num_envs, device)
        if self._slow_place and self._event >= 5:
            ee_z = self._ee_pos_w(robot)[:, 2]
            if self._event == 5:
                dz = blue_cup_pos_w[:, 2] - target_cup_root_w[:, 2]
                want = _SLOW_SEAT_DZ + max(0.0, _SLOW_Z_OFFSET - _SLOW_LOWER_SPEED * max(0, step - _SLOW_FAST_STEPS))
                if step == 0 or self._slow_z is None:
                    self._slow_z = torch.full_like(ee_z, float("nan"))
                seated = torch.isnan(self._slow_z) & (dz <= _SLOW_SEAT_DZ + 0.0015) & (want <= _SLOW_SEAT_DZ + 1e-6)
                self._slow_z = torch.where(seated, ee_z, self._slow_z)
                target_pos_w[:, 2] = torch.where(torch.isnan(self._slow_z), ee_z + (want - dz), self._slow_z)
            elif self._event == 6:
                if step == 0:  # not seated (cup on the rim): hold where the hand is, do not press
                    self._slow_z = torch.where(torch.isnan(self._slow_z), ee_z, self._slow_z)
                target_pos_w[:, 2] = self._slow_z
            else:
                target_pos_w[:, 2] = torch.minimum(self._slow_z + _SLOW_LIFT_SPEED * step, target_pos_w[:, 2])
        if (self._slow_place and os.environ.get("SM_DEBUG") and
                (self._event, step) in ((6, 5), (6, 15), (6, 29), (7, 5), (7, 15), (7, 30), (7, 79))):
            dz = (blue_cup_pos_w[:, 2] - target_cup_root_w[:, 2]) * 100
            hz = (self._ee_pos_w(robot)[:, 2] - target_cup_root_w[:, 2]) * 100
            print(f"[SM_DEBUG] phase{self._event} step {step}: cup-cup xy cm {[round(v * 100, 2) for v in cup_err.tolist()]} "
                  f"dz cm {[round(v, 2) for v in dz.tolist()]} hand z cm {[round(v, 1) for v in hz.tolist()]}", flush=True)

        return self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)

    def _phase_move_above_target(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += _HOVER_Z_OFFSET
        if self._initial_ee_pos_w is not None:
            denom = max(self._events_dt[0] - 1, 1)
            alpha = min(self._step_count / denom, 1.0)
            target_pos_w = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target_pos_w
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_approach_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += _GRASP_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_grasp_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lift_blue(self, blue_cup_pos_w, num_envs, device):
        target_pos_w = blue_cup_pos_w.clone()
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_move_above_pink(self, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        #target_pos_w[:, 1] += 0.01 # +y 1cm
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lower_to_release(self, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, 2] += _RELEASE_Z_OFFSET
        if self._slow_place:
            if self._step_count >= _SLOW_LATCH_STEP and self._slow_xy is None:
                self._slow_xy = target_pos_w[:, :2].clone()
            if self._slow_xy is not None:
                target_pos_w[:, :2] = self._slow_xy
        #target_pos_w[:, 1] += 0.01 # +y 1cm
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_open_in_place(self, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, 2] += _RELEASE_Z_OFFSET
        if self._slow_place and self._slow_xy is not None:
            target_pos_w[:, :2] = self._slow_xy
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_lift_away(self, pink_cup_pos_w, num_envs, device):
        target_pos_w = pink_cup_pos_w.clone()
        target_pos_w[:, 2] += _LIFT_Z_OFFSET
        if self._slow_place:
            if self._slow_xy is not None:
                target_pos_w[:, :2] = self._slow_xy  # straight up
        return target_pos_w, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def advance(self) -> None:
        """Advance the scripted timeline."""
        if self._episode_done:
            return

        if (self._event == 4 and not self._over_pink
                and self._step_count >= self._events_dt[4] - 1
                and self._place_extra < _PLACE_MAX_EXTRA_STEPS):
            self._place_extra += 1  # stay in phase 4 until over the pink cup (bounded)
            return
        if (self._event == 5 and not self._aligned
                and self._step_count >= self._events_dt[5] - 1
                and self._release_extra < _RELEASE_MAX_EXTRA_STEPS):
            self._release_extra += 1  # keep correcting before opening the gripper (bounded)
            return

        self._step_count += 1
        if self._step_count < self._events_dt[self._event]:
            return

        self._event += 1
        self._step_count = 0
        if self._event >= len(self._events_dt):
            self._episode_done = True

    def reset(self) -> None:
        """Reset per-episode state while keeping setup-time Franka calibration."""
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._initial_ee_pos_w = None
        self._home_start_pos = None
        self._blue_lift_target_w = None
        self._pink_above_target_w = None
        self._pink_stack_target_w = None
        self._pink_retreat_target_w = None
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None
        self._centred = None
        self._over_pink = True
        self._place_extra = 0
        self._aligned = True
        self._release_extra = 0
        self._grasp_off = None
        self._slow_xy = None
        self._slow_z = None

    # ------------------------------------------------------------------
    def _ee_pos_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_pos_w[:, body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_quat_w[:, body_idx, :]

    def _joint_position_franka_action(
        self,
        env,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        gripper_cmd: torch.Tensor,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w
        root_quat_inv = quat_inv(root_quat_w)

        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root)

        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_w = axis_angle_from_quat(delta_quat_w)
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, delta_rot_w), _MAX_ROT_DELTA)

        pose_delta_root = torch.cat([delta_pos_root, delta_rot_root], dim=-1)
        joint_pos_target = self._arm_joint_pos(robot) + self._compute_delta_joint_pos(
            pose_delta_root, self._ee_jacobian_root(robot)
        )
        joint_pos_target = self._clamp_arm_joint_pos(robot, joint_pos_target)
        return torch.cat([joint_pos_target, gripper_cmd], dim=-1)

    def _arm_joint_pos(self, robot) -> torch.Tensor:
        if not self._arm_joint_ids:
            raise RuntimeError("CupStackingStateMachine.setup() must run before requesting actions.")
        return robot.data.joint_pos[:, self._arm_joint_ids]

    def _ee_jacobian_root(self, robot) -> torch.Tensor:
        if self._jacobi_body_idx < 0 or not self._jacobi_joint_ids:
            raise RuntimeError("CupStackingStateMachine.setup() must run before requesting actions.")

        jacobian = robot.root_physx_view.get_jacobians()[
            :, self._jacobi_body_idx, :, self._jacobi_joint_ids
        ].clone()
        root_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(root_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(root_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_delta_joint_pos(self, pose_delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        jacobian_t = torch.transpose(jacobian, dim0=1, dim1=2)
        lambda_matrix = (_IK_DLS_LAMBDA**2) * torch.eye(
            jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype
        )
        delta_joint_pos = (
            jacobian_t @ torch.inverse(jacobian @ jacobian_t + lambda_matrix) @ pose_delta.unsqueeze(-1)
        )
        return delta_joint_pos.squeeze(-1)

    def _clamp_arm_joint_pos(self, robot, joint_pos: torch.Tensor) -> torch.Tensor:
        joint_pos_limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if joint_pos_limits is None:
            joint_pos_limits = getattr(robot.data, "joint_pos_limits", None)
        if joint_pos_limits is None:
            return joint_pos

        arm_joint_pos_limits = joint_pos_limits[:, self._arm_joint_ids, :]
        return torch.clamp(joint_pos, arm_joint_pos_limits[..., 0], arm_joint_pos_limits[..., 1])

    def _gripper_down_quat_w(
        self, robot, num_envs: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs:
            base_yaw = self._current_hand_heading_yaw_w(robot).to(device=device, dtype=dtype)
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[0],
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[1],
            )
            self._gripper_down_yaw_w = (base_yaw + self._gripper_down_yaw_offset_w).clone()

        roll = torch.full((num_envs,), _GRIPPER_DOWN_ROLL_W, device=device, dtype=dtype)
        pitch = torch.full((num_envs,), _GRIPPER_DOWN_PITCH_W, device=device, dtype=dtype)
        yaw = self._gripper_down_yaw_w.to(device=device, dtype=dtype)
        return quat_from_euler_xyz(roll, pitch, yaw)

    def _current_hand_heading_yaw_w(self, robot) -> torch.Tensor:
        quat_w = self._ee_quat_w(robot)
        local_x = torch.zeros(quat_w.shape[0], 3, device=quat_w.device, dtype=quat_w.dtype)
        local_y = torch.zeros_like(local_x)
        local_x[:, 0] = 1.0
        local_y[:, 1] = 1.0

        hand_x_w = quat_apply(quat_w, local_x)
        hand_y_w = quat_apply(quat_w, local_y)
        yaw_from_x = torch.atan2(hand_x_w[:, 1], hand_x_w[:, 0])
        yaw_from_y = torch.atan2(hand_y_w[:, 0], -hand_y_w[:, 1])

        x_is_horizontal = torch.linalg.norm(hand_x_w[:, :2], dim=-1) > 1e-4
        return torch.where(x_is_horizontal, yaw_from_x, yaw_from_y)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count


class CupStackingInstructStateMachine(CupStackingStateMachine):
    """Instruction-conditioned cup stacking (advanced task): each env's task text says which cup goes on top.

    The episode's direction is read from its reference form (``env.object_reference_forms``): forms
    ending in ``_rev`` mean "pick up the pink cup and place it on the blue cup", the others the base
    direction. Everything else (phases, gates, release fixes) is the base state machine."""

    def _cup_positions_w(self, env) -> tuple[torch.Tensor, torch.Tensor]:
        blue = env.scene[_BLUE_CUP_NAME].data.root_pos_w.clone()
        pink = env.scene[_PINK_CUP_NAME].data.root_pos_w.clone()
        forms = getattr(env, "object_reference_forms", None) or ["name"] * env.num_envs
        rev = torch.tensor([f.endswith("_rev") for f in forms], dtype=torch.bool, device=blue.device).unsqueeze(-1)
        return torch.where(rev, pink, blue), torch.where(rev, blue, pink)

    # DART-style recovery demos (off by default). SmolVLA learned the clean demos well offline but in closed loop
    # came down 2-5 cm off the cup centre and grasped air: the demos never show a hand that is off and corrects.
    # With probability SM_DART_PROB per env, phase 0 aims the hover point 1.5-4 cm off the cup in a random
    # direction; phase 1 then has to centre the hand at hover height (the _APPROACH_XY_GATE) before descending.
    _dart_off: torch.Tensor | None = None
    # Transport-phase recovery demos (SM_DART_PLACE_PROB, off by default; S6). S4's remaining failures were mostly
    # pink-on-blue with the cups far apart: the hand stopped ~6 cm short of the base cup and lowered there. With
    # probability SM_DART_PLACE_PROB per env, phase 4 first goes to a point 4-8 cm short of the target (along the
    # carry direction) with the hand _PLACE_DART_Z above the base cup, holds there, then slides over the target at
    # that height; the phase-4 gate keeps it until the cups line up. A lower point (0.21, moved cup ~2-5 cm above the
    # rim) was planned but hit the base cup, so S6 used 0.25, the normal transport height: the short point is only
    # horizontal, not low like S4's failures.
    _start_xy: torch.Tensor | None = None
    _place_dart: torch.Tensor | None = None

    def reset(self) -> None:
        super().reset()
        self._dart_off = None
        self._start_xy = None
        self._place_dart = None

    def _phase_move_above_target(self, blue_cup_pos_w, num_envs, device):
        target_pos_w, gripper_cmd = super()._phase_move_above_target(blue_cup_pos_w, num_envs, device)
        if self._start_xy is None or self._start_xy.shape[0] != num_envs:
            self._start_xy = blue_cup_pos_w[:, :2].clone()  # where the moved cup starts (carry direction for S6)
        prob = float(os.environ.get("SM_DART_PROB", "0"))
        if prob <= 0.0:
            return target_pos_w, gripper_cmd
        if self._dart_off is None or self._dart_off.shape[0] != num_envs:
            angle = torch.rand(num_envs, device=device) * 2.0 * math.pi
            radius = 0.015 + 0.025 * torch.rand(num_envs, device=device)
            on = (torch.rand(num_envs, device=device) < prob).float()
            self._dart_off = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1) * (radius * on).unsqueeze(-1)
        target_pos_w[:, :2] += self._dart_off
        return target_pos_w, gripper_cmd

    def _phase_move_above_pink(self, pink_cup_pos_w, num_envs, device):
        target_pos_w, gripper_cmd = super()._phase_move_above_pink(pink_cup_pos_w, num_envs, device)
        prob = float(os.environ.get("SM_DART_PLACE_PROB", "0"))
        if prob <= 0.0 or self._start_xy is None:
            return target_pos_w, gripper_cmd
        if self._place_dart is None or self._place_dart.shape[0] != num_envs:
            carry = target_pos_w[:, :2] - self._start_xy
            carry = carry / carry.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            radius = 0.04 + 0.04 * torch.rand(num_envs, device=device)
            self._place_dart = (torch.rand(num_envs, device=device) < prob)
            self._place_short = -carry * radius.unsqueeze(-1)
        on = self._place_dart
        low_z = pink_cup_pos_w[:, 2] + _PLACE_DART_Z
        target_pos_w[:, 2] = torch.where(on, low_z, target_pos_w[:, 2])
        if self._step_count < _PLACE_DART_STEPS:
            target_pos_w[:, :2] += self._place_short * on.float().unsqueeze(-1)
        if os.environ.get("SM_DEBUG") and self._step_count in (0, _PLACE_DART_STEPS - 1, _PLACE_DART_STEPS + 30):
            print(f"[SM_DEBUG] phase4 step {self._step_count}: place-dart {on.int().tolist()} "
                  f"short cm {[round(v * 100, 1) for v in self._place_short.norm(dim=-1).tolist()]}", flush=True)
        return target_pos_w, gripper_cmd

