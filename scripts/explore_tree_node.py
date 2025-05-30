#!/usr/bin/env python3

import rospy
import rospkg
import py_trees
import time
import numpy as np
import py_trees.blackboard as bb
from behaviors.pp_Explore import Explore
from behaviors.pp_FindNBV import FindNBV
from behaviors.pp_PlanPath import PlanPath
from behaviors.pp_FollowPath import FollowPath
from behaviors.int_Aruco import ArucoDetector
from behaviors.int_MoveArm import MoveArm
from behaviors.int_MoveToBack import MoveToBack
from behaviors.int_MoveBase import MoveBase
from behaviors.int_MoveToHome import MoveToHome 

# from planners import CheckPathService

class RetryUntilSuccess(py_trees.decorators.Decorator):
    def __init__(self, child, name="RetryUntilSuccess"):
        super(RetryUntilSuccess, self).__init__(child=child, name=name)

    def update(self):
        child_status = self.decorated.status

        if child_status == py_trees.common.Status.SUCCESS:
            return py_trees.common.Status.SUCCESS
        elif child_status == py_trees.common.Status.FAILURE:
            # If failure, reset the child and retry
            self.decorated.stop(py_trees.common.Status.INVALID)
            return py_trees.common.Status.RUNNING
        else:
            # If running, continue running without stopping/resetting
            return py_trees.common.Status.RUNNING

if __name__ == "__main__":

    py_trees.logging.level = py_trees.logging.Level.DEBUG
    rospy.init_node("behavior_trees")
    # root = py_trees.composites.Sequence("RootSequence", memory=True)

    # Set up the blackboard
    blackboard = bb.Client(name="blackboard")
    blackboard.register_key("goals", access=py_trees.common.Access.WRITE)
    blackboard.register_key("aruco_goal", access=py_trees.common.Access.WRITE)
    blackboard.set("goals", [])
    blackboard.set("aruco_goal", [])
    
    ############################PLAN########################
    scan = Explore("Scan")
    find_nbv = FindNBV("FindNBV")
    plan = PlanPath("PlanPath", blackboard)
    follow = FollowPath("FollowPath")
    ############################INTERVENTION#################
    home = MoveToHome("MoveArmToHomeStart", goals=[np.array([0.17, 0.004, -0.22])])
    moveToBack1 = MoveToBack("RetreatWithObject", pos=-0.3272562135696976)

    retry_home = RetryUntilSuccess(child=home)
    retry_moveBack1 = RetryUntilSuccess(child=moveToBack1)
    aruco = ArucoDetector("ArucoDetector")
    
    
    #########################################################
    # root = py_trees.composites.Sequence("Root", memory=True)
    # root.add_children([
    #     retry_home,
    #     # retry_moveBack1
    # ])
    
    # # Sequence of FindNBV -> PlanPath
    nbv_and_plan = py_trees.composites.Sequence("FindNBV+PlanPath", memory=True)
    nbv_and_plan.add_children([find_nbv, plan])

    # Retry until PlanPath succeeds
    retry_nbv_and_plan = RetryUntilSuccess(nbv_and_plan, name="RetryUntilPlanSuccess")

    # Full explore sequence: Scan -> Retry(FindNBV+PlanPath) -> FollowPath
    explore = py_trees.composites.Sequence("Explore", memory=True)
    scan_n_detect = py_trees.composites.Parallel(
                        name="scan_n_detect",
                        policy=py_trees.common.ParallelPolicy.SuccessOnSelected(children=[scan])
                    )


    scan_n_detect.add_children([scan,aruco])

    explore.add_children([
                          retry_home,
                          scan_n_detect, 
                          retry_nbv_and_plan, 
                          follow
                          ])

    # Optionally repeat whole explore loop
    repeat_explore = py_trees.decorators.Repeat(
        name="Loop",
        num_success=20,
        child=explore
    )

    # Root
    root = py_trees.composites.Sequence("Root", memory=True)
    root.add_child(repeat_explore)

    # Create and setup the behavior tree.
    behavior_tree = py_trees.trees.BehaviourTree(root=root)
    behavior_tree.setup(timeout=15)
    
    # Optionally, save the tree as an image.
    rospack = rospkg.RosPack()
    filepath = rospack.get_path("integration_project")
    py_trees.display.render_dot_tree(root=root, target_directory=filepath)
    
    # Tick the tree until completion.
    try:
        while not rospy.is_shutdown():
            behavior_tree.tick()
            if behavior_tree.root.status == py_trees.common.Status.SUCCESS:
                rospy.loginfo("Behavior tree succeeded. Exiting.")
                break
            elif behavior_tree.root.status == py_trees.common.Status.FAILURE:
                rospy.logwarn("Behavior tree failed. Exiting.")
                break
            elif behavior_tree.root.status == py_trees.common.Status.FAILURE:
                rospy.logwarn("Behavior tree failed. Exiting.")
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass