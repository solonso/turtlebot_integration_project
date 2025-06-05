import numpy as np
import py_trees
import rospy
from std_srvs.srv import SetBool
from src.int_tp_manipulator import TaskPriority
from src.int_mobilemanipulator import MobileManipulator
from src.int_subtasks import *

class MoveArm(py_trees.behaviour.Behaviour):
    def __init__(self, name, suction_on=True, z_offset=-0.1, z_lift=-0.03, goal_key="goal"):
        super().__init__(name)
        self.tolerance = 0.01
        self.z_offset = z_offset       # approach offset
        self.z_lift = z_lift           # lift offset after suction
        self.suction_on = suction_on
        self.goal_key = goal_key

        self.robot = MobileManipulator()
        self.tp = None
        self.goal = None

        self.phase = "approach"

        self.blackboard = py_trees.blackboard.Client(name="blackboard")
        self.blackboard.register_key(key=self.goal_key, access=py_trees.common.Access.READ)

    def initialise(self):
        self.tp = None
        self.phase = "approach"

        try:
            goal = np.array(getattr(self.blackboard, self.goal_key))
            if goal.size != 3:
                self.logger.warning(f"[MoveArm] Invalid goal: {goal}")
                return
            self.goal = goal.reshape(3, 1)
        except Exception as e:
            self.logger.warning(f"[MoveArm] Failed to read goal: {e}")
            return

        approach_goal = self.goal.copy()
        approach_goal[2, 0] += self.z_offset

        self.tasks = [
                JointLimits("Joint 1 limit", np.array([[0.0]]), np.array([1.5708, 0.005, -1.5708, 0.005]), 0),
                JointLimits("Joint 2 limit", np.array([[0.0]]), np.array([0.05, 0.01, -1.5708, 0.01]), 1),
                JointLimits("Joint 3 limit", np.array([[0.0]]), np.array([0.05, 0.01, -1.5708, 0.01]), 2),
                JointLimits("Joint 4 limit", np.array([[0.0]]), np.array([1.5708, 0.01, -1.5708, 0.01]), 3),
                Position3D("Approach", approach_goal, self.robot, link=6)]
        self.tp = TaskPriority(robot=self.robot, goals=[approach_goal], tasks=self.tasks,
                               tolerance=self.tolerance, use_timer=False,
                               weight=[100000, 100000, 1, 1, 1, 1], caller="MoveArm")
        self.logger.info("[MoveArm] TaskPriority initialized for approach.")


    def update(self):
        if self.tp is None:
            self.initialise()
            if self.tp is None:
                return py_trees.common.Status.FAILURE

        dq, err_norm = self.tp.run_control_step()
        self.tp.send_velocity(dq)

        if err_norm < self.tolerance:
            if self.phase == "approach":
                # Engage suction
                try:
                    rospy.wait_for_service('/turtlebot/swiftpro/vacuum_gripper/set_pump', timeout=2)
                    pump = rospy.ServiceProxy('/turtlebot/swiftpro/vacuum_gripper/set_pump', SetBool)
                    result = pump(self.suction_on)
                    if result.success:
                        rospy.loginfo("[MoveArm] Suction ON")
                    else:
                        rospy.logwarn("[MoveArm] Suction activation failed")
                except (rospy.ServiceException, rospy.ROSException) as e:
                    rospy.logerr(f"[MoveArm] Suction call failed: {e}")
                    return py_trees.common.Status.FAILURE

                # Transition to lift
                lift_goal = self.goal.copy()
                # lift_goal[2, 0] += self.z_offset + self.z_lift
                lift_goal[2, 0] -= self.z_offset
                lift_goal[2, 0] -= self.z_lift
                self.tasks = [
                    JointLimits("Joint 1 limit", np.array([[0.0]]), np.array([1.5708, 0.005, -1.5708, 0.005]), 0),
                    JointLimits("Joint 2 limit", np.array([[0.0]]), np.array([0.05, 0.01, -1.5708, 0.01]), 1),
                    JointLimits("Joint 3 limit", np.array([[0.0]]), np.array([0.05, 0.01, -1.5708, 0.01]), 2),
                    JointLimits("Joint 4 limit", np.array([[0.0]]), np.array([1.5708, 0.01, -1.5708, 0.01]), 3),
                    Position3D("EE Position", lift_goal, self.robot, link=6)]
                    # Position3D("Lift", lift_goal, self.robot, link=6)]
                self.tp = TaskPriority(robot=self.robot, goals=[lift_goal], tasks=self.tasks,
                                       tolerance=self.tolerance, use_timer=False,
                                       weight=[100000, 100000, 1, 1, 1, 1], caller="MoveArm")
                self.phase = "lift"
                rospy.loginfo("[MoveArm] Switching to lift phase.")
                return py_trees.common.Status.RUNNING

            # elif self.phase == "lift":
            #     # Clear both goals from blackboard
            #     self.blackboard.register_key("aruco_goal", access=py_trees.common.Access.WRITE)
            #     self.blackboard.register_key("goal", access=py_trees.common.Access.WRITE)
            #     self.blackboard.aruco_goal = []
            #     self.blackboard.goal = []
            #     rospy.loginfo("[MoveArm] Cleared aruco_goal and goal after lift.")
            #     return py_trees.common.Status.SUCCESS

            elif self.phase == "lift":
                # Store lifted pose for MoveToBack
                lift_pose = self.goal.copy()
                lift_pose[2, 0] += self.z_offset + self.z_lift
                self.blackboard.register_key("lifted_pos", access=py_trees.common.Access.WRITE)
                self.blackboard.lifted_pos = lift_pose.flatten().tolist()

                rospy.loginfo("[MoveArm] Stored lifted_pos to blackboard.")
                return py_trees.common.Status.SUCCESS


        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        if new_status == py_trees.common.Status.SUCCESS:
            self.tp.save_error_log("MoveArm")

    # def update(self):
    #     if self.tp is None:
    #         self.initialise()
    #         if self.tp is None:
    #             return py_trees.common.Status.FAILURE

    #     dq, err_norm = self.tp.run_control_step()
    #     self.tp.send_velocity(dq)

    #     if err_norm < self.tolerance:
    #         if self.phase == "approach":
    #             # Engage suction
    #             try:
    #                 rospy.wait_for_service('/turtlebot/swiftpro/vacuum_gripper/set_pump', timeout=2)
    #                 pump = rospy.ServiceProxy('/turtlebot/swiftpro/vacuum_gripper/set_pump', SetBool)
    #                 result = pump(self.suction_on)
    #                 if result.success:
    #                     rospy.loginfo("[MoveArm] Suction ON")
    #                 else:
    #                     rospy.logwarn("[MoveArm] Suction activation failed")
    #             except (rospy.ServiceException, rospy.ROSException) as e:
    #                 rospy.logerr(f"[MoveArm] Suction call failed: {e}")
    #                 return py_trees.common.Status.FAILURE

    #             # Transition to lift
    #             lift_goal = self.goal.copy()
    #             lift_goal[2, 0] += self.z_offset + self.z_lift
    #             self.tasks = [Position3D("Lift", lift_goal, self.robot, link=6)]
    #             self.tp = TaskPriority(robot=self.robot, goals=[lift_goal], tasks=self.tasks,
    #                                    tolerance=self.tolerance, use_timer=False,
    #                                    weight=[100000, 100000, 1, 1, 1, 1])
    #             self.phase = "lift"
    #             rospy.loginfo("[MoveArm] Switching to lift phase.")
    #             return py_trees.common.Status.RUNNING

    #         elif self.phase == "lift":
    #             return py_trees.common.Status.SUCCESS

    #     return py_trees.common.Status.RUNNING