"""Contact-aware side-step postprocessor for the flat-ground S10 experiment."""

import math

import mujoco
import numpy as np


WHEEL_NAMES = ("fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel")
LEG_INDEX = np.array([[0, 1, 2], [4, 5, 6], [8, 9, 10], [12, 13, 14]])
WHEEL_INDEX = np.array([3, 7, 11, 15])
HIP_ORIGINS = np.array([
    [0.2277, 0.0574, 0.0], [0.2277, -0.0574, 0.0],
    [-0.2277, 0.0574, 0.0], [-0.2277, -0.0574, 0.0],
])
HIP_OFFSET = np.array([1., -1., 1., -1.]) * (0.0779 + 0.045891)
KNEE_SIGN = np.array([1., 1., -1., -1.])
LINK_LENGTH = 0.18
WHEEL_RADIUS = 0.081


def smoothstep(value):
    s = np.clip(value, 0.0, 1.0)
    return s**3 * (10.0 - 15.0*s + 6.0*s*s)


def yaw_rotation(yaw):
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def wheel_center_ik(centers):
    """Map four wheel centers in the level body frame to the model joint axes."""
    x, y, z = (centers - HIP_ORIGINS).T
    link_z = -np.sqrt(np.maximum(y*y + z*z - HIP_OFFSET**2, 0.0))
    hipx = np.arctan2(link_z, HIP_OFFSET) - np.arctan2(z, y)
    hipx = (hipx + np.pi) % (2 * np.pi) - np.pi
    cosine = (x*x + link_z*link_z) / (2 * LINK_LENGTH**2) - 1.0
    knee = KNEE_SIGN * np.arccos(np.clip(cosine, -0.99, 0.98))
    hipy = np.arctan2(x, -link_z) - 0.5*knee
    return np.column_stack((hipx, hipy, knee))


def project_to_support_triangle(point, triangle, margin, lateral_weight):
    """Move a point inside the inward-offset edges, with lateral weighting."""
    center = triangle.mean(axis=0)
    relative = triangle - center
    order = np.argsort(np.arctan2(relative[:, 1], relative[:, 0]))
    corners = triangle[order]
    edges = np.roll(corners, -1, axis=0) - corners
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    directions = normals / np.array([1.0, lateral_weight])
    directions /= np.sum(normals * directions, axis=1, keepdims=True)
    candidate = point.copy()
    for _ in range(12):
        for corner, normal, direction in zip(corners, normals, directions):
            deficit = margin - (candidate - corner) @ normal
            candidate += max(deficit, 0.0) * direction
    return candidate


class LateralCoordinator:
    """Blend PPO with a slow single-leg crawl in a fixed flat-ground frame."""

    settle_duration = 1.20
    step_duration = 0.90
    transfer_duration = 0.52
    lift_height = 0.055
    body_height = 0.380
    support_margin = 0.027
    explicit_weight = 0.99
    wheel_anchor_gain = 3.5
    lateral_weight = 5.0
    leg_feedback = np.array([0.15, 1.50, 0.15])
    yaw_feedback = 0.0
    yaw_rate_feedback = 0.0
    landing_lead_cycles = 0.50
    swing_order = (0, 3, 2, 1)

    def __init__(self, model, data):
        self.model = model
        self.base = model.body("base_link").id
        self.wheel_bodies = np.array([model.body(name).id for name in WHEEL_NAMES])
        self.wheel_joint_ids = np.array([model.joint(name + "_joint").id for name in WHEEL_NAMES])
        self.wheel_dofs = model.jnt_dofadr[self.wheel_joint_ids]
        self.leg_dofs = LEG_INDEX + 6
        self.leg_limits = model.jnt_range[model.dof_jntid[self.leg_dofs]]
        self.floor = model.geom("floor").id
        self.wheel_for_body = {body: i for i, body in enumerate(self.wheel_bodies)}
        base_rotation = data.xmat[self.base].reshape(3, 3)
        yaw = math.atan2(base_rotation[1, 0], base_rotation[0, 0])
        self.rotation = yaw_rotation(yaw)
        self.origin = data.xpos[self.base].copy()
        self.origin[2] = 0.0
        self.anchors = (data.xpos[self.wheel_bodies] - self.origin) @ self.rotation
        self.anchors[:, 2] = WHEEL_RADIUS
        self.neutral = self.anchors.copy()
        self.com_offset = (data.subtree_com[self.base] - data.xpos[self.base]) @ self.rotation
        self.last_slot = -1
        self.swing_leg = None
        self.swing_active = False
        self.swing_end = None
        self.previous_time = 0.0
        self.body_target = np.array([0.0, 0.0, self.body_height])
        self.body_start = self.body_target.copy()
        self.previous_angles = data.qpos[7:][LEG_INDEX].copy()
        self.filtered_leg_velocity = np.zeros((4, 3))
        self.filtered_wheel_velocity = np.zeros(4)
        self.rolling_velocity = np.zeros(3)
        self.filtered_yaw_rate = float(data.sensordata[9])
        self.jacobian = np.empty((3, model.nv))
        self.center_jacobian = np.empty((3, model.nv))
        self.contact_force = np.empty(6)

    @staticmethod
    def motion_command(command):
        if 0.0 < command[1] <= 0.075 and abs(command[0]) < 1e-6 and abs(command[2]) < 1e-6:
            return command[1]
        return 0.0

    @staticmethod
    def _nominal_translation(time, speed):
        return np.array([0.0, speed*time])

    @staticmethod
    def _nominal_yaw(time, speed):
        return 0.0

    def _start_slot(self, slot, speed):
        if self.swing_leg is not None:
            self.anchors[self.swing_leg] = self.swing_end
        self.swing_leg = self.swing_order[slot % len(self.swing_order)]
        midpoint_time = (slot + 0.5) * self.step_duration
        landing_time = midpoint_time + self.landing_lead_cycles*len(self.swing_order)*self.step_duration
        self.swing_end = yaw_rotation(self._nominal_yaw(landing_time, speed)) @ self.neutral[self.swing_leg]
        self.swing_end[:2] += self._nominal_translation(landing_time, speed)
        stance = self.anchors[np.arange(4) != self.swing_leg, :2]
        nominal = self._nominal_translation(midpoint_time, speed)
        com_offset = yaw_rotation(self._nominal_yaw(midpoint_time, speed)) @ self.com_offset
        com_ref = project_to_support_triangle(nominal + com_offset[:2], stance, self.support_margin, self.lateral_weight)
        self.body_start = self.body_target.copy()
        self.body_target[:2] = com_ref - com_offset[:2] - nominal
        self.last_slot = slot

    def _trajectory(self, time, speed):
        if time < self.settle_duration:
            self.swing_active = False
            return self.body_target.copy(), self.anchors.copy()

        gait_time = time - self.settle_duration
        slot = int((gait_time + 1e-9) / self.step_duration)
        phase = gait_time - slot*self.step_duration
        if slot != self.last_slot:
            self._start_slot(slot, speed)

        wheel_ref = self.anchors.copy()
        i = self.swing_leg
        body_ref = self.body_start + smoothstep(phase / self.transfer_duration)*(self.body_target - self.body_start)
        body_ref[:2] += self._nominal_translation(gait_time, speed)
        swing_phase = (phase - self.transfer_duration) / (self.step_duration - self.transfer_duration)
        self.swing_active = swing_phase > 0.0
        # Transfer support before moving the wheel to its next world anchor.
        progress = smoothstep((swing_phase - 0.12) / 0.75)
        wheel_ref[i] += progress * (self.swing_end - self.anchors[i])
        lift = np.sin(np.pi*np.clip(swing_phase, 0.0, 1.0))**2
        wheel_ref[i, 2] += self.lift_height * lift
        return body_ref, wheel_ref

    def _wheel_loads(self, data):
        loads = np.zeros(4)
        for j in range(data.ncon):
            contact = data.contact[j]
            if contact.geom1 == self.floor:
                other = contact.geom2
            elif contact.geom2 == self.floor:
                other = contact.geom1
            else:
                continue
            i = self.wheel_for_body.get(self.model.geom_bodyid[other])
            if i is not None:
                mujoco.mj_contactForce(self.model, data, j, self.contact_force)
                loads[i] += self.contact_force[0]
        return loads

    def _wheel_targets(self, data):
        vertical = np.array([0.0, 0.0, 1.0])
        load = self._wheel_loads(data)
        wheel_ref = np.zeros(4)
        for i, body in enumerate(self.wheel_bodies):
            axle = data.xaxis[self.wheel_joint_ids[i]]
            downward = vertical - (vertical @ axle)*axle
            point = data.xpos[body] - WHEEL_RADIUS*downward / np.linalg.norm(downward)
            mujoco.mj_jac(self.model, data, self.jacobian, None, point, body)
            mujoco.mj_jacBody(self.model, data, self.center_jacobian, None, body)
            spin = self.jacobian[:, self.wheel_dofs[i]]
            rolling_direction = spin / np.linalg.norm(spin)
            leg_columns = self.leg_dofs[i]
            carrier = (self.jacobian - self.center_jacobian)[:, leg_columns] @ self.filtered_leg_velocity[i]
            anchor = self.origin + self.rotation @ self.anchors[i]
            wheel_center_velocity = self.rolling_velocity + self.wheel_anchor_gain*(anchor - data.xpos[body])
            wheel_center_velocity[2] = 0.0
            contact_motion = wheel_center_velocity + carrier
            wheel_ref[i] = -(rolling_direction @ contact_motion) / np.linalg.norm(spin)
        return np.clip(wheel_ref, -7.0, 7.0) * smoothstep(load / 10.0)

    def apply(self, data, elapsed, command, q_des, dq_des, kp, kd):
        speed = self.motion_command(command)
        if speed == 0.0:
            return q_des, dq_des, kp, kd

        dt = max(elapsed - self.previous_time, 0.02)
        body_ref, wheel_ref = self._trajectory(elapsed, speed)
        body = (data.xpos[self.base] - self.origin) @ self.rotation
        desired_centers = wheel_ref - (body_ref + self.leg_feedback*(body_ref - body))
        gait_time = max(elapsed - self.settle_duration, 0.0)
        yaw_ref = self._nominal_yaw(gait_time, speed)
        yaw_target = yaw_ref
        if self.yaw_feedback > 0.0:
            body_rotation = self.rotation.T @ data.xmat[self.base].reshape(3, 3)
            yaw = math.atan2(body_rotation[1, 0], body_rotation[0, 0])
            yaw_error = math.atan2(math.sin(yaw_ref - yaw), math.cos(yaw_ref - yaw))
            yaw_target += self.yaw_feedback*yaw_error
        if self.yaw_rate_feedback > 0.0:
            previous_yaw_ref = self._nominal_yaw(max(gait_time - dt, 0.0), speed)
            desired_rate = (yaw_ref - previous_yaw_ref)/dt
            self.filtered_yaw_rate += dt / (0.12 + dt) * (data.sensordata[9] - self.filtered_yaw_rate)
            yaw_target += self.yaw_rate_feedback * (desired_rate - self.filtered_yaw_rate)
        if yaw_target != 0.0:
            desired_centers = desired_centers @ yaw_rotation(yaw_target)
        angles = wheel_center_ik(desired_centers)
        angles = np.clip(angles, self.leg_limits[:, :, 0], self.leg_limits[:, :, 1])
        leg_velocity = (angles - self.previous_angles) / dt
        self.filtered_leg_velocity += 0.70 * (np.clip(leg_velocity, -7.0, 7.0) - self.filtered_leg_velocity)
        wheel_velocity = self._wheel_targets(data)
        self.filtered_wheel_velocity += 0.65 * (wheel_velocity - self.filtered_wheel_velocity)
        self.previous_angles = angles
        self.previous_time = elapsed

        weight = self.explicit_weight * smoothstep(elapsed / self.settle_duration)
        position = q_des.copy()
        velocity = dq_des.copy()
        position[LEG_INDEX] = (1 - weight)*q_des[LEG_INDEX] + weight*angles
        velocity[LEG_INDEX] = (1 - weight)*dq_des[LEG_INDEX] + weight*self.filtered_leg_velocity
        velocity[WHEEL_INDEX] = (1 - weight)*dq_des[WHEEL_INDEX] + weight*self.filtered_wheel_velocity
        return position, velocity, kp, kd


class YawCoordinator(LateralCoordinator):
    """Rotate the touchdown anchors about the initial body center on flat ground."""

    settle_duration = 0.68
    lift_height = 0.054
    support_margin = 0.032
    wheel_anchor_gain = 4.5
    lateral_weight = 1.5
    leg_feedback = np.array([1.25, 1.25, 0.15])
    yaw_feedback = 1.0
    yaw_rate_feedback = 0.72
    landing_lead_cycles = 0.46

    @staticmethod
    def motion_command(command):
        if 0.0 < command[2] <= 0.075 and abs(command[0]) < 1e-6 and abs(command[1]) < 1e-6:
            return command[2]
        return 0.0

    @staticmethod
    def _nominal_translation(time, speed):
        return np.zeros(2)

    @staticmethod
    def _nominal_yaw(time, speed):
        return time*speed


class ForwardCoordinator(LateralCoordinator):
    """Drive four rolling contacts forward while keeping a level stance."""

    settle_duration = 0.65
    body_height = 0.414
    wheel_anchor_gain = 2.5
    leg_feedback = np.array([0.0, 1.0, 0.15])
    yaw_feedback = 0.35
    yaw_rate_feedback = 0.10

    @staticmethod
    def motion_command(command):
        if 0.0 < command[0] <= 0.075 and abs(command[1]) < 1e-6 and abs(command[2]) < 1e-6:
            return command[0]
        return 0.0

    def _trajectory(self, time, speed):
        # Move all four anchors along +X. Integrate the speed ramp so position
        # feedback sees the same trajectory as the rolling feedforward term.
        s = min(time / self.settle_duration, 1.0)
        ramp_distance = speed*self.settle_duration*s**4*(2.5 - 3.0*s + s*s)
        distance = ramp_distance + speed*max(time - self.settle_duration, 0.0)
        translation = np.array([distance, 0.0, 0.0])
        self.anchors[:] = self.neutral + translation
        self.rolling_velocity[:] = speed*smoothstep(s)*self.rotation[:, 0]
        return self.body_target + translation, self.anchors
