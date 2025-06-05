#!/usr/bin/env python3

import rospy
import rospkg
import py_trees
import time
import numpy as np
import operator
import py_trees.blackboard as bb
from py_trees.behaviours import CheckBlackboardVariableValue

from behaviors.pp_Explore import Explore
from behaviors.pp_FindNBV import FindNBV
from behaviors.pp_PlanPath import PlanPath
from behaviors.pp_FollowPath import FollowPath
from behaviors.int_Aruco import ArucoDetector
from behaviors.int_MoveArm import MoveArm
from behaviors.int_MoveToBack import MoveToBack
from behaviors.int_MoveBase import MoveBase
from behaviors.int_MoveToHome import MoveToHome


class RetryUntilSuccess(py_trees.decorators.Decorator):
    def __init__(self, child, name="RetryUntilSuccess"):
        super(RetryUntilSuccess, self).__init__(child=child, name=name)

    def update(self):
        child_status = self.decorated.status
        if child_status == py_trees.common.Status.SUCCESS:
            return py_trees.common.Status.SUCCESS
        elif child_status == py_trees.common.Status.FAILURE:
            self.decorated.stop(py_trees.common.Status.INVALID)
            return py_trees.common.Status.RUNNING
        else:
            return py_trees.common.Status.RUNNING

class WaitForDropGoal(py_trees.decorators.Decorator):
    def __init__(self, child, name="WaitForDropGoal"):
        super().__init__(name=name, child=child)
        self.blackboard = py_trees.blackboard.Client(name="DropGoalChecker")
        self.blackboard.register_key(key="drop_goal", access=py_trees.common.Access.READ)

    def update(self):
        goal = self.blackboard.drop_goal
        if isinstance(goal, (list, np.ndarray)) and len(goal) == 3:
            return self.decorated.status
        else:
            self.logger.warning(f"[WaitForDropGoal] drop_goal not ready: {goal}")
            return py_trees.common.Status.FAILURE


if __name__ == "__main__":

    py_trees.logging.level = py_trees.logging.Level.DEBUG
    rospy.init_node("behavior_trees")

    # Blackboard setup
    blackboard = bb.Client(name="blackboard")
    blackboard.register_key("goal", access=py_trees.common.Access.WRITE)
    blackboard.register_key("aruco_goal", access=py_trees.common.Access.WRITE)
    blackboard.set("goal", [])
    blackboard.set("aruco_goal", [])

    ###################### SHARED BEHAVIORS ######################
    scan = Explore("Scan")
    find_nbv = FindNBV("FindNBV")
    plan = PlanPath("PlanPath", blackboard)
    follow = FollowPath("FollowPath")
    aruco = ArucoDetector("ArucoDetector")
    blackboard.register_key("goal", access=py_trees.common.Access.READ)
    blackboard.set("goal", [])
    moveBase = MoveBase(name="MoveToArucoObject",damping=0.1,tolerance=0.05,weights=[100,100,10000,10000,10000,10000],use_baseOr=False)
    moveArm = MoveArm("PickObject", suction_on=True, z_offset=0.1374864875238509, z_lift=-0.20, goal_key="aruco_goal")
    moveToBack1 = MoveToBack("RetreatWithObject", pos=-0.3272562135696976)
    dropArm = MoveArm("DropObject", suction_on=False, z_offset=0.13, z_lift=-0.20, goal_key="drop_goal")
    moveBase2 = MoveBase(name="MoveToDropLocation",damping=0.07,tolerance=0.2,weights=[100, 100, 1000, 1000, 1000, 1000],use_baseOr=False)

    ###################### EXPLORE SEQUENCE ######################
    # home_explore = MoveToHome("MoveHomeExplore", goals=[np.array([0.17, 0.004, -0.22])])
    # retry_home_explore = RetryUntilSuccess(home_explore, name="RetryHomeExplore")

    # scan_n_detect = py_trees.composites.Parallel(
    #     name="Scan+Detect",
    #     policy=py_trees.common.ParallelPolicy.SuccessOnSelected(children=[scan])
    # )
    # scan_n_detect.add_children([scan, aruco])

    # nbv_and_plan = py_trees.composites.Sequence("NBV+Plan", memory=True)
    # nbv_and_plan.add_children([find_nbv, plan])
    # retry_nbv_and_plan = RetryUntilSuccess(nbv_and_plan, name="RetryUntilPlanSuccess")

    # explore_sequence = py_trees.composites.Sequence("ExploreSequence", memory=True)
    # explore_sequence.add_children([
    #     retry_home_explore,
    #     scan_n_detect,
    #     retry_nbv_and_plan,
    #     follow
    # ])

    # repeat_explore = py_trees.decorators.Repeat(
    #     name="RepeatExplore",
    #     num_success=20,
    #     child=explore_sequence
    # )

    ###################### INTERVENTION SEQUENCE ######################
    home_intervention = MoveToHome("MoveHomeIntervention", goals=[np.array([0.3272562135696976, -0.002613269784558674, -0.282578729362354])])
    retry_home_intervention = RetryUntilSuccess(home_intervention, name="RetryHomeIntervention")
    retry_moveBack1 = RetryUntilSuccess(moveToBack1)
    retry_dropArm = RetryUntilSuccess(WaitForDropGoal(dropArm))
    retry_moveBase_2 = RetryUntilSuccess(child=moveBase2)

    root = py_trees.composites.Sequence("Intervention", memory=True)
    root.add_children([
        retry_home_intervention,
        aruco,
        moveBase,
        moveArm,
        retry_moveBack1
    ])
     
    ###################### GATING CONDITIONS ######################
    # aruco_exists = CheckBlackboardVariableValue(
    #     name="CheckArucoSet",
    #     check=py_trees.common.ComparisonExpression(
    #             variable="aruco_goal",
    #             value=[],
    #             operator=operator.ne
    #         )
    #     )

    # aruco_not_set = CheckBlackboardVariableValue(
    #     name="CheckNoAruco",
    #     check=py_trees.common.ComparisonExpression(
    #         variable="aruco_goal",
    #         value=[],
    #         operator=operator.eq
    #     )
    # )

    # explore_branch = py_trees.composites.Sequence("ExploreBranch", memory=False)
    # explore_branch.add_children([aruco_not_set, repeat_explore])

    # intervention_branch = py_trees.composites.Sequence("InterventionBranch", memory=False)
    # intervention_branch.add_children([aruco_exists, intervention_sequence])

    ###################### ROOT SELECTOR ######################
    # root = py_trees.composites.Selector("RootSelector", memory=False)
    # root.add_children([ explore_branch,intervention_branch])

    ###################### BEHAVIOR TREE INIT ######################
    behavior_tree = py_trees.trees.BehaviourTree(root=root)
    behavior_tree.setup(timeout=15)

    # Save tree diagram
    rospack = rospkg.RosPack()
    filepath = rospack.get_path("integration_project")
    py_trees.display.render_dot_tree(root=root, target_directory=filepath)

    ###################### TICK LOOP ######################
    try:
        while not rospy.is_shutdown():
            behavior_tree.tick()
            if behavior_tree.root.status == py_trees.common.Status.SUCCESS:
                rospy.loginfo("Behavior tree succeeded. Exiting.")
                break
            elif behavior_tree.root.status == py_trees.common.Status.FAILURE:
                rospy.logwarn("Behavior tree failed. Exiting.")
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass




































#!/usr/bin/env python

# import numpy as np
# import rospy
# import rospkg
# import py_trees
# import time
# import py_trees.blackboard as bb
 

# class RetryUntilSuccess(py_trees.decorators.Decorator):
#     def __init__(self, child, name="RetryUntilSuccess"):
#         super(RetryUntilSuccess, self).__init__(child=child, name=name)

#     def update(self):
#         child_status = self.decorated.status
#         if child_status == py_trees.common.Status.SUCCESS:
#             return py_trees.common.Status.SUCCESS
#         elif child_status == py_trees.common.Status.FAILURE:
#             self.decorated.stop(py_trees.common.Status.INVALID)
#             return py_trees.common.Status.RUNNING
#         else:
#             return py_trees.common.Status.RUNNING

# class WaitForDropGoal(py_trees.decorators.Decorator):
#     def __init__(self, child, name="WaitForDropGoal"):
#         super().__init__(name=name, child=child)
#         self.blackboard = py_trees.blackboard.Client(name="DropGoalChecker")
#         self.blackboard.register_key(key="drop_goal", access=py_trees.common.Access.READ)

#     def update(self):
#         goal = self.blackboard.drop_goal
#         if isinstance(goal, (list, np.ndarray)) and len(goal) == 3:
#             return self.decorated.status
#         else:
#             self.logger.warning(f"[WaitForDropGoal] drop_goal not ready: {goal}")
#             return py_trees.common.Status.FAILURE

# class GoalIsSet(py_trees.decorators.Decorator):
#     def __init__(self, child, name="GoalIsSet"):
#         super().__init__(name=name, child=child)
#         self.blackboard = py_trees.blackboard.Client(name="GoalCheck")
#         self.blackboard.register_key(key="goal", access=py_trees.common.Access.READ)

#     def update(self):
#         goal = self.blackboard.goal
#         if isinstance(goal, (list, np.ndarray)) and len(goal) == 3:
#             return self.decorated.status
#         else:
#             self.logger.warning(f"[GoalIsSet] No valid goal found on blackboard: {goal}")
#             return py_trees.common.Status.FAILURE

# class SaveStartPosition(py_trees.behaviour.Behaviour):
#     def __init__(self, name="SaveStartPos"):
#         super().__init__(name)
#         self.blackboard = py_trees.blackboard.Client(name="StartPosSaver")
#         self.blackboard.register_key("start_pos", access=py_trees.common.Access.WRITE)
#         import tf
#         self.tf_listener = tf.TransformListener()

#     def update(self):
#         try:
#             self.tf_listener.waitForTransform("world_ned", "ee_link", rospy.Time(0), rospy.Duration(2))
#             (trans, _) = self.tf_listener.lookupTransform("world_ned", "ee_link", rospy.Time(0))
#             self.blackboard.start_pos = list(trans)
#             rospy.loginfo(f"[SaveStartPos] start_pos set to: {trans}")
#             return py_trees.common.Status.SUCCESS
#         except Exception as e:
#             rospy.logwarn(f"[SaveStartPos] TF error: {e}")
#             return py_trees.common.Status.FAILURE

# if __name__ == "__main__":
#     py_trees.logging.level = py_trees.logging.Level.DEBUG
#     rospy.init_node("behavior_trees")

#     blackboard = bb.Client(name="blackboard")
#     blackboard.register_key("goal", access=py_trees.common.Access.WRITE)
#     blackboard.register_key("aruco_goal", access=py_trees.common.Access.WRITE)
#     blackboard.register_key("start_pos", access=py_trees.common.Access.WRITE)
#     blackboard.register_key("drop_goal", access=py_trees.common.Access.WRITE)
#     blackboard.set("goal", [])
#     blackboard.set("aruco_goal", [])
#     blackboard.set("start_pos", [])
#     blackboard.set("drop_goal", [])

#     home = MoveToHome("MoveArmToHomeStart", goals=[np.array([0.3272562135696976, -0.002613269784558674, -0.282578729362354])])
#     home_arm = MoveToHome("MoveArmToHomeEnd", [np.array([0.2267455111029498, 0.015836483246103858, -0.2822840067648479])])

#     aruco = ArucoDetector("DetectObjectWithAruco")
#     moveBase1 = MoveBase("MoveToArucoObject")
#     moveBase2 = MoveBase("MoveToDropLocation")

#     moveArm = MoveArm("PickObject", suction_on=True, z_offset=0.1374864875238509, z_lift=-0.20, goal_key="aruco_goal")
#     dropArm = MoveArm("DropObject", suction_on=False, z_offset=0.13, z_lift=-0.20, goal_key="drop_goal")

#     moveToBack1 = MoveToBack("RetreatWithObject", pos=-0.3272562135696976)

#     retry_home = RetryUntilSuccess(child=home)
#     retry_home_arm = RetryUntilSuccess(child=home_arm)
#     retry_moveBase_1 = RetryUntilSuccess(child=moveBase1)
#     retry_moveBase_2 = RetryUntilSuccess(child=moveBase2)
#     retry_moveArm = RetryUntilSuccess(child=moveArm)
#     retry_dropArm = RetryUntilSuccess(WaitForDropGoal(dropArm))
#     retry_moveBack1 = RetryUntilSuccess(child=moveToBack1)

#     root = py_trees.composites.Sequence("Root", memory=True)
#     root.add_children([
#         retry_home,
#         aruco,
#         retry_moveBase_1,
#         retry_moveArm,
#         retry_moveBack1,
#         retry_moveBase_2,
#         retry_dropArm,
#         retry_home_arm
#     ])

#     behavior_tree = py_trees.trees.BehaviourTree(root=root)
#     behavior_tree.setup(timeout=15)

#     rospack = rospkg.RosPack()
#     filepath = rospack.get_path("intervention_project")
#     py_trees.display.render_dot_tree(root=root, target_directory=filepath)

#     try:
#         while not rospy.is_shutdown():
#             behavior_tree.tick()
#             rospy.loginfo(f"[BB] goal: {blackboard.get('goal')}")
#             rospy.loginfo(f"[BB] aruco_goal: {blackboard.get('aruco_goal')}")
#             rospy.loginfo(f"[BB] start_pos: {blackboard.get('start_pos')}")
#             rospy.loginfo(f"[BB] drop_goal: {blackboard.get('drop_goal')}")

#             if behavior_tree.root.status == py_trees.common.Status.SUCCESS:
#                 break
#             time.sleep(0.5)
#     except KeyboardInterrupt:
#         pass


