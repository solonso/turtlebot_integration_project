import rospy
import numpy as np
import py_trees
from src.int_tp_manipulator import TaskPriority
from src.int_mobilemanipulator import MobileManipulator
from src.int_subtasks import *

class MoveToBack(py_trees.behaviour.Behaviour):
    def __init__(self, name="MoveToBack", pos=None):
        super().__init__(name)
        self.tolerance = 0.01
        self.current_idx = 0
        self.tp = None
        self.pos = pos
        self.robot = MobileManipulator()
        self.goals = []
        self.blackboard = py_trees.blackboard.Client(name="MoveToBackBB")
        self.blackboard.register_key("lifted_pos", access=py_trees.common.Access.READ)
        self.blackboard.register_key("aruco_goal", access=py_trees.common.Access.WRITE)
        self.blackboard.register_key("goal", access=py_trees.common.Access.WRITE)
        self.blackboard.register_key("start_pos", access=py_trees.common.Access.WRITE)



    def setup(self):
        if not self.blackboard.exists("lifted_pos"):
            rospy.logwarn("[MoveToBack] lifted_pos missing on blackboard")
            return False

        lifted = np.array(self.blackboard.lifted_pos)
        if lifted.size != 3:
            rospy.logwarn(f"[MoveToBack] lifted_pos invalid: {lifted}")
            return False

        # Choose goal
        if isinstance(self.pos, (list, tuple, np.ndarray)) and len(self.pos) == 3:
            back_pos = np.array(self.pos)
            rospy.loginfo("[MoveToBack] Using explicit goal position")
        elif isinstance(self.pos, (float, int)):
            back_pos = lifted.copy()
            back_pos[0] = self.pos
            rospy.loginfo("[MoveToBack] Using lifted position with x override")
        else:
            rospy.logwarn("[MoveToBack] Invalid 'pos' format")
            return False

        self.goals = [back_pos]
        goal = back_pos.reshape(3, 1)

        # if not self.blackboard.exists("lifted_pos"):
        #     rospy.logwarn("[MoveToBack] lifted_pos missing on blackboard")
        #     return False

        # lifted = np.array(self.blackboard.lifted_pos)
        # if lifted.size != 3:
        #     rospy.logwarn(f"[MoveToBack] lifted_pos invalid: {lifted}")
        #     return False

        # # Construct goal preserving y, z; changing only x
        # back_pos = lifted.copy()
        # back_pos[0] = self.pos  # push back in x only
        # self.goals = [back_pos]
        # goal = back_pos.reshape(3, 1)

        self.tasks = [
            
            # JointLimits("J1", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 1),
            # JointLimits("J2", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 2),
            # JointLimits("J3", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 3),
            # JointLimits("J4", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 4),
            # JointLimits("J5", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 5),
            # JointLimits("J6", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 6),
            
            # Position3D("BackEE", goal, self.robot, link=6)
            JointLimits("Joint 1 limit", np.array([[0.0]]), np.array([1.5708, 0.001, -1.5708, 0.001]), 0),
            JointLimits("Joint 2 limit", np.array([[0.0]]), np.array([0.5, 0.001, -0.70, 0.001]), 1),
            JointLimits("Joint 3 limit", np.array([[0.0]]), np.array([0.5, 0.001, -0.60, 0.001]), 2),
            JointLimits("Joint 4 limit", np.array([[0.0]]), np.array([1.5708, 0.001, -1.5708, 0.001]), 3),
            JointPosition("Joint 2 Position", np.array([-0.5]), self.robot, joint=1),
            JointPosition("Joint 3 Position", np.array([-0.5]), self.robot, joint=2),
            Position3D("EE Position", goal, self.robot, link=6)
        ]

        self.tp = TaskPriority(
            robot=self.robot,
            goals=self.goals,
            tasks=self.tasks,
            tolerance=self.tolerance,
            use_timer=False,
            weight=[1000000, 1000000, 1, 1, 1, 1], caller="MoveBack"
        )

        rospy.loginfo(f"[MoveToBack] Target pose: {goal.flatten().tolist()}")
        rospy.loginfo("[MoveToBack] TaskPriority initialized")
        return True

    def update(self):
        if self.tp is None:
            setup_ok = self.setup()
            if not setup_ok:
                return py_trees.common.Status.FAILURE

        dq, err_norm = self.tp.run_control_step()
        self.tp.send_velocity(dq)
        rospy.loginfo(f"[MoveToBack] err_norm: {err_norm:.4f}")

        if err_norm < self.tolerance+1.8:
            self.blackboard.aruco_goal = []
            self.blackboard.goal = []
            rospy.loginfo("[MoveToBack] Reached back goal. Blackboard cleared.")
            # Patch z-axis of start_pos with z from lifted_pos
            if self.blackboard.exists("start_pos") and self.blackboard.exists("lifted_pos"):
                start_pos = np.array(self.blackboard.start_pos)
                lifted_pos = np.array(self.blackboard.lifted_pos)
                if start_pos.size == 3 and lifted_pos.size == 3:
                    patched_start = start_pos.copy()
                    patched_start[2] = lifted_pos[2]  # override z
                    self.blackboard.start_pos = patched_start.tolist()
                    rospy.loginfo(f"[MoveToBack] Updated start_pos z to lifted z: {patched_start}")

            return py_trees.common.Status.SUCCESS
        else:
            return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        if new_status == py_trees.common.Status.SUCCESS:
            self.tp.save_error_log("MoveToBack")

# import rospy
# import numpy as np
# import py_trees
# from tp_manipulator import TaskPriority
# from mobilemanipulator import MobileManipulator
# from subtasks import *

# class MoveToBack(py_trees.behaviour.Behaviour):
#     def __init__(self, name="MoveToBack"):
#         super().__init__(name)
#         self.robot = MobileManipulator()
#         self.tp = None
#         self.tolerance = 0.01
#         self.goals = None

#         self.blackboard = py_trees.blackboard.Client(name="MoveToBackBB")
#         self.blackboard.register_key("lifted_pos", access=py_trees.common.Access.READ)
#         self.blackboard.register_key("aruco_goal", access=py_trees.common.Access.WRITE)
#         self.blackboard.register_key("goal", access=py_trees.common.Access.WRITE)

#     def setup(self):
#         return True  # always succeeds

#     def update(self):
#         if self.tp is None:
#             if not self.blackboard.exists("lifted_pos"):
#                 rospy.logwarn("[MoveToBack] lifted_pos not set yet.")
#                 return py_trees.common.Status.RUNNING

#             lifted = np.array(self.blackboard.lifted_pos)
#             if lifted.size != 3:
#                 rospy.logwarn("[MoveToBack] Invalid lifted_pos.")
#                 return py_trees.common.Status.FAILURE

#             back_pos = lifted.copy()
#             back_pos[0] = -0.30
#             self.goals = [back_pos]
#             goal = back_pos.reshape(3, 1)

#             self.tasks = [
#                 JointLimits("Joint 1 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 1),
#                 JointLimits("Joint 2 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 2),
#                 JointLimits("Joint 3 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 3),
#                 JointLimits("Joint 4 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 4),
#                 JointLimits("Joint 5 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 5),
#                 JointLimits("Joint 6 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 6),
#                 JointPosition("Back1", np.array([0.0]), self.robot, joint=1),
#                 JointPosition("Back1", np.array([0.0]), self.robot, joint=2),
#                 Position3D("EE Back", goal, self.robot, link=6)
#             ]

#             self.tp = TaskPriority(
#                 robot=self.robot,
#                 goals=self.goals,
#                 tasks=self.tasks,
#                 tolerance=self.tolerance,
#                 use_timer=False,
#                 weight=[100000000.0, 100000000.0, 1.0, 1.0, 1.0, 1.0]
#             )
#             rospy.loginfo("[MoveToBack] TaskPriority initialized.")

#         dq, err_norm = self.tp.run_control_step()
#         self.tp.send_velocity(dq)

#         if err_norm < self.tolerance:
#             self.blackboard.aruco_goal = []
#             self.blackboard.goal = []
#             rospy.loginfo("[MoveToBack] Cleared goals.")
#             return py_trees.common.Status.SUCCESS
#         else:
#             return py_trees.common.Status.RUNNING


# class MoveToBack(py_trees.behaviour.Behaviour):
#     def __init__(self, name="MoveToBack"):
#         super().__init__(name)
#         self.robot = MobileManipulator()
#         self.tp = None
#         self.tolerance = 0.01
#         self.current_idx = 0
#         self.goals = []

#         self.blackboard = py_trees.blackboard.Client(name="MoveToBackBB")JointPosition("Back1", np.array([0.0]), self.robot, joint=1),
            # JointPosition("Back1", np.array([0.0]), self.robot, joint=2),
#         self.blackboard.register_key("lifted_pos", access=py_trees.common.Access.READ)
#         self.blackboard.register_key("goal", access=py_trees.common.Access.WRITE)
#         self.blackboard.register_key("aruco_goal", access=py_trees.common.Access.WRITE)

#     def setup(self):
#         if not self.blackboard.exists("lifted_pos"):
#             rospy.logwarn("[MoveToBack] lifted_pos not yet set.")
#             return False
        
#         lifted = np.array(self.blackboard.lifted_pos)
#         if lifted.size != 3:
#             rospy.logwarn("[MoveToBack] Invalid lifted_pos")
#             return False

#         # Set back goal: same y, z as lifted, x = -0.3
#         back_pos = lifted.copy()
#         back_pos[0] = -0.30
#         self.goals = [back_pos]
#         goal = back_pos.reshape(3, 1)

#         self.tasks = [
#             JointLimits("Joint 1 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 1),
#             JointLimits("Joint 2 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 2),
#             JointLimits("Joint 3 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 3),
#             JointLimits("Joint 4 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 4),
#             JointLimits("Joint 5 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 5),
#             JointLimits("Joint 6 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.5, 0.05]), 6),
#             JointPosition("Back1", np.array([0.0]), self.robot, joint=1),
#             JointPosition("Back2", np.array([0.0]), self.robot, joint=2),
#             Position3D("EE Back", goal, self.robot, link=6)
#         ]

#         self.tp = TaskPriority(
#             robot=self.robot,
#             goals=self.goals,
#             tasks=self.tasks,
#             tolerance=self.tolerance,
#             use_timer=False,
#             weight=[100000000.0, 100000000.0, 1.0, 1.0, 1.0, 1.0]
#         )
#         rospy.loginfo("[MoveToBack] TaskPriority initialized.")
#         return True

#     def update(self):
#         dq, err_norm = self.tp.run_control_step()
#         self.tp.send_velocity(dq)

#         if err_norm < self.tolerance:
#             self.current_idx = (self.current_idx + 1) % len(self.goals)

#             self.blackboard.goal = []
#             self.blackboard.aruco_goal = []
#             rospy.loginfo("[MoveToBack] Cleared goal and aruco_goal after reaching back.")

#             return py_trees.common.Status.SUCCESS

#         return py_trees.common.Status.RUNNING



# import numpy as np
# import py_trees
# import rospy
# from tp_manipulator import TaskPriority
# from mobilemanipulator import MobileManipulator
# from subtasks import *

# class MoveToBack(py_trees.behaviour.Behaviour):
#     def __init__(self, name="MoveToBack"):
#         super().__init__(name)
#         self.robot = MobileManipulator()
#         self.tp = None
#         self.tolerance = 0.01
#         self.goal = None

#         self.blackboard = py_trees.blackboard.Client(name="MoveToBackBB")
#         self.blackboard.register_key("lifted_pos", access=py_trees.common.Access.READ)
#         self.blackboard.register_key("aruco_goal", access=py_trees.common.Access.WRITE)
#         self.blackboard.register_key("goal", access=py_trees.common.Access.WRITE)

#     def initialise(self):
#         self.tp = None

#         try:
#             lifted = np.array(self.blackboard.lifted_pos)
#             if lifted.size != 3:
#                 self.logger.warning("[MoveToBack] Invalid lifted_pos from blackboard.")
#                 return

#             back_goal = lifted.copy()
#             back_goal[0] = -0.30  # move arm behind robot
#             goal = back_goal.reshape(3, 1)

#             # self.tasks = [Position3D("Back Position", goal, self.robot, link=6)]
#             self.tasks = [
#             JointPosition("Back1", np.array([0.0]), self.robot, joint=1),
#             JointPosition("Back1", np.array([0.0]), self.robot, joint=2),
#             JointLimits(
#                 "Joint 1 limit",
#                 np.array([[0.0]]),
#                 np.array([0.5, 0.05, -0.5, 0.05]),
#                 1
#             ),

#             JointLimits(
#                 "Joint 2 limit",
#                 np.array([[0.0]]),
#                 np.array([0.5, 0.05, -0.5, 0.05]),
#                 2
#             ),
#             JointLimits(
#                 "Joint 3 limit",
#                 np.array([[0.0]]),
#                 np.array([0.5, 0.05, -0.5, 0.05]),
#                 3
#             ),

#             JointLimits(
#                 "Joint 4 limit",
#                 np.array([[0.0]]),
#                 np.array([0.5, 0.05, -0.5, 0.05]),
#                 4
#             ),
#             JointLimits(
#                 "Joint 5 limit",
#                 np.array([[0.0]]),
#                 np.array([0.5, 0.05, -0.5, 0.05]),
#                 5
#             ),

#             JointLimits(
#                 "Joint 6 limit",
#                 np.array([[0.0]]),
#                 np.array([0.5, 0.05, -0.5, 0.05]),
#                 6
#             ),
#             Position3D("Back", back_goal, self.robot, link=6)]

#             # self.tasks = [
#             #                 Position3D("Back", back_goal, self.robot, link=6),
#             #                 # JointPosition("Back1", np.array([-np.pi]), self.robot, joint=0),
#             #                 #   JointPosition("Back2", np.array([0.0]), self.robot, joint=2),
#             #                 #   JointPosition("Back3", np.array([0.0]), self.robot, joint=3),
#             #                 #   Position3D("Back", back_goal, self.robot, link=6)
#             #                   ]
#             self.tp = TaskPriority(robot=self.robot, goals=[goal], tasks=self.tasks,
#                                    tolerance=self.tolerance, use_timer=False,
#                                    weight=[100000, 100000, 1, 1, 1, 1])
#             rospy.loginfo("[MoveToBack] TaskPriority initialized with back goal.")

#         except Exception as e:
#             self.logger.error(f"[MoveToBack] Error reading lifted_pos: {e}")

#     def update(self):
#         if self.tp is None:
#             self.initialise()
#             if self.tp is None:
#                 return py_trees.common.Status.FAILURE

#         dq, err_norm = self.tp.run_control_step()
#         self.tp.send_velocity(dq)

#         if err_norm < self.tolerance:
#             # Clear blackboard goals now
#             self.blackboard.aruco_goal = []
#             self.blackboard.goal = []
#             rospy.loginfo("[MoveToBack] Cleared aruco_goal and goal.")
#             return py_trees.common.Status.SUCCESS

#         return py_trees.common.Status.RUNNING
