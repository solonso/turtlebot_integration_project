import rospy
import numpy as np
import os
import py_trees

from src.int_tp_manipulator import TaskPriority
from src.int_mobilemanipulator import MobileManipulator
from src.int_subtasks import *


class MoveToHome(py_trees.behaviour.Behaviour):
    def __init__(self, name, goals=[np.array([0.3272562135696976, -0.002613269784558674, -0.282578729362354])]):
        super().__init__(name)
        self.goals = goals
        self.tolerance = 0.01
        self.current_idx = 0
        self.robot = MobileManipulator()
        self.tp = None
        self.error_log = []  # Will store [time, err1, err2, ...]

    def setup(self):
        goal = self.goals[self.current_idx].reshape(3, 1)
        self.tasks = [
            # JointLimits("Joint 1 limit", np.array([[0.0]]), np.array([1.5708, 0.01, -1.5708, 0.01]), 0),
            # JointLimits("Joint 2 limit", np.array([[0.0]]), np.array([0.05, 0.005, -1.5708, 0.005]), 1),
            # JointLimits("Joint 3 limit", np.array([[0.0]]), np.array([0.05, 0.005, -1.5708, 0.005]), 2),
            # JointLimits("Joint 4 limit", np.array([[0.0]]), np.array([1.5708, 0.01, -1.5708, 0.01]), 3),

            # JointLimits("Joint 1 limit", np.array([[0.0]]), np.array([1.5708, 0.001, -1.5708, 0.001]), 0),
            # JointLimits("Joint 2 limit", np.array([[0.0]]), np.array([0.5, 0.001, -0.70, 0.001]), 1),
            # JointLimits("Joint 3 limit", np.array([[0.0]]), np.array([0.05, 0.001, -0.60, 0.001]), 2),
            # JointLimits("Joint 4 limit", np.array([[0.0]]), np.array([1.5708, 0.001, -1.5708, 0.001]), 3),

            # JointPosition("Joint 1 Position", np.array([-0.5]), self.robot, joint=1),
            # JointPosition("Joint 2 Position", np.array([-0.5]), self.robot, joint=2),
            Position3D("EE Position", goal, self.robot, link=6)
        ]
        self.tp = TaskPriority(
            robot=self.robot,
            goals=self.goals,
            tasks=self.tasks,
            tolerance=self.tolerance,
            use_timer=False,
            weight=[100000000.0, 100000000.0, 1.0, 1.0, 1.0, 1.0],
            caller="MoveToHome"
        )
        return True

    def update(self):
        dq, err_norm = self.tp.run_control_step()
        self.tp.send_velocity(dq)
        T = self.tp.robot.getEETransform()

        rospy.loginfo(f"[MoveToHome] EE Position: x={T[0, 3]:.3f}, y={T[1, 3]:.3f}, z={T[2, 3]:.3f}")
        rospy.loginfo(f"[MoveToHome] Error norm: {err_norm:.6f}")

        # Timestamped task error loggingself.tasks[-1].getError()
        task_errors = [np.linalg.norm(task.getError()) for task in self.tp.tasks]
        timestamp = rospy.get_time()
        self.error_log.append(task_errors)

        if err_norm < self.tolerance:
            self.current_idx = (self.current_idx + 1) % len(self.goals)

            self.blackboard = py_trees.blackboard.Client(name="MoveToHome", namespace=None)
            self.blackboard.register_key("start_pos", access=py_trees.common.Access.WRITE)

            adjusted_goal = self.goals[0].copy()
            adjusted_goal[0] -= 0.3272562135696976 * 2
            self.blackboard.start_pos = adjusted_goal.tolist()

            rospy.loginfo(f"[MoveToHome] start_pos saved: {self.blackboard.start_pos}")

            return py_trees.common.Status.SUCCESS
        else:
            return py_trees.common.Status.RUNNING
    
    def terminate(self, new_status):
        if new_status == py_trees.common.Status.SUCCESS:
            self.tp.save_error_log("MoveToHome")
    # def terminate(self, new_status):
    # rospy.loginfo(f"[MoveToHome] Terminate called with status: {new_status}")

    # if new_status == py_trees.common.Status.SUCCESS:
    #     if self.tp.tasks_log is None:
    #         rospy.logwarn("[MoveToHome] No task log data to save.")
    #         return

    #     # Ensure the error_logs directory exists
    #     log_dir = "error_logs"
    #     if not os.path.exists(log_dir):
    #         os.makedirs(log_dir)

    #     # Flatten nested arrays to scalars
    #     clean_logs = []
    #     for log in self.tp.tasks_log:
    #         cleaned = [float(np.array(x).item()) if isinstance(x, (list, np.ndarray)) else float(x) for x in log]
    #         clean_logs.append(cleaned)

    #     max_len = max(len(log) for log in clean_logs)
    #     padded_logs = [log + [0.0] * (max_len - len(log)) for log in clean_logs]
    #     tasks_array = np.array(padded_logs).T 
    #     header = ",".join(self.tp.task_names)

    #     error_log_path = os.path.join(log_dir, "MoveToHome_error_log.csv")
    #     np.savetxt(
    #         error_log_path,
    #         tasks_array,
    #         delimiter=",",
    #         header=header,
    #         comments=''
    #     )

    #     if self.tp.task_limits is not None:
    #         limits_log_path = os.path.join(log_dir, "MoveToHome_task_limits.csv")
    #         np.savetxt(
    #             limits_log_path,
    #             np.array(self.tp.task_limits),
    #             delimiter=",",
    #             header="upper,upper_activation,lower,lower_activation",
    #             comments=''
    #         )

    #     rospy.loginfo(f"[MoveToHome] Error log saved to {error_log_path}")