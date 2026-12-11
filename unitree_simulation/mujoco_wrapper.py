import mujoco
import mujoco.viewer

import numpy as np
from unitree_simulation.abstract_wrapper import AbstractSimulatorWrapper


class MujocoWrapper(AbstractSimulatorWrapper):
    def __init__(self, robot_config):
        # Load robot
        spec = mujoco.MjSpec.from_file(robot_config.mjcf_path)

        # Lock the pelvis in place until unlock command
        anchor_pos = spec.body(robot_config.anchor_link).pos
        anchor_quat = spec.body(robot_config.anchor_link).quat

        spec.worldbody.add_body(name="lock_link", pos=anchor_pos, quat=anchor_quat)
        lock_eq = spec.add_equality(
            name="eq_start_lock",
            type=mujoco.mjtEq.mjEQ_WELD,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1="lock_link",
            name2=robot_config.anchor_link,
            active=True,
            solref=[robot_config.sim_dt * 2, 1.0],  # TODO tune time parameter so that it's at least x2 on simu dt
        )

        self.lock_eq_id = lock_eq.id

        self.r_model = spec.compile()
        self.r_data = mujoco.MjData(self.r_model)
        self.viewer = mujoco.viewer.launch_passive(self.r_model, self.r_data)

        self.nu = self.r_model.nu

        # Set time step
        self.r_model.opt.timestep = robot_config.sim_dt

        # Default configuration
        self.q_start = robot_config.q_start

        # Get imu sensors names, addresses and dimension
        self.imu_adrs, self.imu_dims = self.get_sensors_info(robot_config.imu_sensors_names)

        # Finite differences to compute acceleration
        self.dt = robot_config.sim_dt
        self.v_last = None

        # Robot to initial state
        self.reset()  # ! check if needed

    # def update_sim(self):
    #     # self.viewer.sync()
    #     pass

    def reset(self):
        # Set robot initial config on the ground
        mujoco.mj_resetData(self.r_model, self.r_data)

        return 0

    def unlock_base(self):
        self.r_model.eq_active0[self.lock_eq_id] = False

    def step(self, tau_cmd):
        # Set actuation
        self.r_data.ctrl = tau_cmd

        # Advance simulation by one step
        mujoco.mj_step(self.r_model, self.r_data)

        # Update the viewer

        # Get new state
        # Following the MJCF order in the <sensor> tag: q (jointpos), dq (jointvel), tau (jointactuatorfrc)
        joint_position = self.r_data.sensordata[: self.nu]
        joint_velocity = self.r_data.sensordata[self.nu : self.nu * 2]
        joint_torque = self.r_data.sensordata[self.nu * 2 : self.nu * 3]

        imu_current = [None for i in range(len(self.imu_adrs))]
        for i in range(len(self.imu_adrs)):
            imu_current[i] = self.r_data.sensordata[self.imu_adrs[i] : self.imu_adrs[i] + self.imu_dims[i]]

        q_current = joint_position

        v_current = joint_velocity
        a_current = ((v_current - self.v_last) / self.dt) if self.v_last is not None else np.zeros_like(v_current)
        f_current = joint_torque  # np.zeros(len(self.feet_idx))

        self.v_last = v_current

        # TODO
        # Get feet contact
        # for i, (joint_idx, link_name) in enumerate(self.feet_idx):
        #     # Check contact point with any obstacle (ground included)
        #     contact_points = []
        #     for id in self.env_ids:
        #         contact_points += pybullet.getClosestPoints(self.robot, id, 0.005, joint_idx)
        #     if len(contact_points) > 0:  # If contact
        #         f_current[i] = 39.4  # roughly 1/4 of the robot mass (0th order approx)

        return q_current, v_current, a_current, f_current, imu_current

    def get_sensors_info(self, sensor_names: list):
        sensors_address = []
        sensors_dim = []
        for sensor_name in sensor_names:
            sid = mujoco.mj_name2id(self.r_model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
            if sid != -1:
                sensors_address.append(self.r_model.sensor_adr[sid])
                sensors_dim.append(self.r_model.sensor_dim[sid])
            else:
                raise ValueError(f"Sensor {sensor_name} could not be found in mujoco's model")
        return sensors_address, sensors_dim
