import numpy as np
import py_trees
from tp_manipulator import TaskPriority
from mobilemanipulator import MobileManipulator
from subtasks import *
import rospy

class MoveBase(py_trees.behaviour.Behaviour):
    def __init__(self, name="MoveBase"):
        super().__init__(name)
        self.tolerance = 0.01
        self.robot = MobileManipulator()
        self.tp = None
        self.goal = None

        self.blackboard = py_trees.blackboard.Client(name="MoveBaseBB")
        self.blackboard.register_key("aruco_goal", access=py_trees.common.Access.READ)
        self.blackboard.register_key("goal", access=py_trees.common.Access.READ)
        self.blackboard.register_key("start_pos", access=py_trees.common.Access.READ)

    def initialise(self):
        self.tp = None
        self.goal = None

        # Priority order
        for key in ["aruco_goal", "goal", "start_pos"]:
            try:
                val = np.array(getattr(self.blackboard, key))
                if val.size == 3:
                    self.goal = val.reshape(3, 1)
                    # Save drop goal to blackboard
                    if self.name == "MoveToDropLocation":
                        try:
                            from py_trees.blackboard import Client
                            drop_bb = Client(name="DropGoalWriter")
                            drop_bb.register_key("drop_goal", access=py_trees.common.Access.WRITE)
                            drop_bb.drop_goal = val.tolist()
                            rospy.loginfo(f"[MoveToDropLocation] Saved drop_goal: {drop_bb.drop_goal}")
                        except Exception as e:
                            rospy.logwarn(f"[MoveToDropLocation] Could not save drop_goal: {e}")

                    self.logger.info(f"[MoveBase] Using {key}: {val}")
                    break
            except Exception as e:
                self.logger.warn(f"[MoveBase] Error reading {key}: {e}")

        if self.goal is None:
            self.logger.warning("[MoveBase] No valid goal found in blackboard.")
            return

        self.tasks = [
            # JointPosition("Back1", np.array([-0.5]), self.robot, joint=1),
            # JointPosition("Back1", np.array([-0.5]), self.robot, joint=2),
            JointLimits("Joint 1 limit", np.array([[0.0]]), np.array([1.5708, 0.001, -1.5708, 0.001]), 0),
            JointLimits("Joint 2 limit", np.array([[0.0]]), np.array([0.5, 0.001, -0.70, 0.001]), 1),
            JointLimits("Joint 3 limit", np.array([[0.0]]), np.array([0.05, 0.001, -0.60, 0.001]), 2),
            JointLimits("Joint 4 limit", np.array([[0.0]]), np.array([1.5708, 0.001, -1.5708, 0.001]), 3),
            Position3D("EE Position", self.goal, self.robot, link=6)]
        self.tp = TaskPriority(robot=self.robot, goals=[self.goal], tasks=self.tasks,
                               tolerance=self.tolerance, use_timer=False,
                               weight=[100, 100, 1000, 1000, 1000, 1000], caller="MoveBase")
        self.logger.info("[MoveBase] TaskPriority initialized.")

    def update(self):
        if self.tp is None:
            self.initialise()
            if self.tp is None:
                return py_trees.common.Status.FAILURE

        dq, err_norm = self.tp.run_control_step()
        self.tp.send_velocity(dq)

        if err_norm < self.tolerance:
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        if new_status == py_trees.common.Status.SUCCESS:
            self.tp.save_error_log("MoveBase")

# import numpy as np
# import py_trees
# from tp_manipulator import TaskPriority
# from mobilemanipulator import MobileManipulator
# from subtasks import Position3D

# class MoveBase(py_trees.behaviour.Behaviour):
#     def __init__(self, name):
#         super().__init__(name) 
#         self.tolerance = 0.01
#         self.current_idx = 0
#         self.robot = MobileManipulator()
#         self.tp = None
#         self.blackboard = py_trees.blackboard.Client(name="blackboard")
#         self.blackboard.register_key(key="goal", access=py_trees.common.Access.READ)

#     def initialise(self):
#         if self.tp is not None:
#             return  # already initialized

#         try:
#             goal = np.array(self.blackboard.goal)
#             if goal.size != 3:
#                 self.logger.warning(f"MoveBase: Invalid goal shape or empty goal: {goal}")
#                 return
#             goal = goal.reshape(3, 1)
#         except (AttributeError, ValueError, TypeError) as e:
#             self.logger.warning(f"MoveBase: Goal not properly set on blackboard: {e}")
#             return

#         self.tasks = [Position3D("EE Position", goal, self.robot, link=6)]
#         self.tp = TaskPriority(robot=self.robot, goals=[goal], tasks=self.tasks,
#                             tolerance=self.tolerance, use_timer=False,
#                             weight=[100, 100, 1000, 1000, 1000, 1000])
#         self.logger.info("MoveBase: TaskPriority initialized.")



#     def update(self):
#         if self.tp is None:
#             self.logger.warn("[MoveBase] TP not initialized. Calling initialise()")
#             self.initialise()
#             if self.tp is None:
#                 return py_trees.common.Status.FAILURE

#         dq, err_norm = self.tp.run_control_step()
#         self.tp.send_velocity(dq)
#         if err_norm < self.tolerance:
#             return py_trees.common.Status.SUCCESS
#         else:
#             return py_trees.common.Status.RUNNING

