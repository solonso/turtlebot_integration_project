import numpy as np
import py_trees
from src.int_tp_manipulator import TaskPriority
from src.int_mobilemanipulator import MobileManipulator
from src.int_subtasks import *
import rospy

class Orient(py_trees.behaviour.Behaviour):
    def __init__(self, name="Orient", tolerance=0.05, damping=0.07):
        super().__init__(name)
        self.tolerance = tolerance
        self.damping = damping
        self.robot = MobileManipulator()
        self.tp = None
        self.goal = None
        self.desired_yaw = None
        
        self.blackboard = py_trees.blackboard.Client(name="OrientBB")
        self.blackboard.register_key("aruco_goal", access=py_trees.common.Access.READ)

    def initialise(self):
        self.tp = None
        self.goal = None
        self.desired_yaw = None

        # Read ArUco goal from blackboard
        try:
            aruco_goal = np.array(getattr(self.blackboard, "aruco_goal"))
            if aruco_goal.size != 3:
                self.logger.warning(f"[Orient] Invalid aruco_goal: {aruco_goal}")
                return
            self.goal = aruco_goal.reshape(3, 1)
        except Exception as e:
            self.logger.warning(f"[Orient] Error reading aruco_goal: {e}")
            return

        # Compute desired yaw to face the ArUco marker (similar to MoveBase)
        robot_pose = self.robot.state.flatten()  # [x_r, y_r, theta_r]
        goal_pos = self.goal[:2].flatten()       # [x_g, y_g]
        dx = goal_pos[0] - robot_pose[0]
        dy = goal_pos[1] - robot_pose[1]
        self.desired_yaw = np.arctan2(dy, dx)

        # Create tasks for orientation only (no position control)
        self.tasks = [
            JointLimits("Joint 1 limit", np.array([[0.0]]), np.array([1.5708, 0.001, -1.5708, 0.001]), 0),
            JointLimits("Joint 2 limit", np.array([[0.0]]), np.array([0.5, 0.001, -0.70, 0.001]), 1),
            JointLimits("Joint 3 limit", np.array([[0.0]]), np.array([0.05, 0.001, -0.60, 0.001]), 2),
            JointLimits("Joint 4 limit", np.array([[0.0]]), np.array([1.5708, 0.001, -1.5708, 0.001]), 3),
            BaseOrientation("BaseOrientation", np.array([[self.desired_yaw]]), self.robot, link=6)
        ]

        # Initialize TaskPriority with high weight on base orientation
        self.tp = TaskPriority(
            robot=self.robot,
            goals=[self.goal],
            tasks=self.tasks,
            tolerance=self.tolerance,
            use_timer=False,
            weight=[10000, 1, 1, 1, 1, 1],  # High priority on base orientation
            caller="Orient",
            damping=self.damping
        )
        
        rospy.loginfo(f"[Orient] Orienting to face ArUco at angle {np.degrees(self.desired_yaw):.1f}°")

    def update(self):
        if self.tp is None:
            self.initialise()
            if self.tp is None:
                return py_trees.common.Status.FAILURE

        dq, err_norm = self.tp.run_control_step()
        self.tp.send_velocity(dq)
        
        # Check if orientation is achieved
        current_yaw = self.robot.state[2, 0]
        yaw_error = abs(self.desired_yaw - current_yaw)
        
        # Handle angle wrapping
        if yaw_error > np.pi:
            yaw_error = 2 * np.pi - yaw_error
            
        rospy.loginfo_throttle(1.0, f"[Orient] Yaw error: {np.degrees(yaw_error):.1f}°")
        
        if yaw_error < np.radians(5):  # 5 degree tolerance
            rospy.loginfo("[Orient] Orientation achieved!")
            return py_trees.common.Status.SUCCESS
            
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        if new_status == py_trees.common.Status.SUCCESS:
            if self.tp:
                self.tp.save_error_log("Orient")