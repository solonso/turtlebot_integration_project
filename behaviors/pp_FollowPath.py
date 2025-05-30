# #!/usr/bin/env python
# import rospy
# import py_trees
# import tf
# import numpy as np
# from nav_msgs.msg import Path
# from controllers.PurePursuitController import PurePursuitController
# from controllers.PidController import PidController
# from hands_on_planning_project.srv import CheckPath, CheckPathResponse
# from hands_on_planning_project.msg import PathPoint

# class FollowPath(py_trees.behaviour.Behaviour):
#     def __init__(self, name="FollowPlannedPath"):
#         super(FollowPath, self).__init__(name)
#         self.controller = PidController(
#             odom_topic="/turtlebot/odom_ground_truth",
#             cmd_vel_topic="/turtlebot/kobuki/commands/velocity"
#         )
#         self.timer = None
#         self.path_received = False
        
        
#     def initialise(self):
#         try:
#             rospy.loginfo("[FollowPlannedPath] Waiting for path...")
#             msg = rospy.wait_for_message("/turtlebot/planned_path", Path, timeout=5.0)
#             self.controller.path = [np.array([p.pose.position.x, p.pose.position.y]) for p in msg.poses]

#             # 🔸🔸 QUI VERIFICA IL PATH 🔸🔸
#             if not self.check_path_validity_client(self.controller.path):
#                 rospy.logwarn("[FollowPlannedPath] Received path is invalid.")
#                 self.path_received = False
#                 return

#             self.path_received = True
#             rospy.loginfo("[FollowPlannedPath] Path received and valid with {} waypoints.".format(len(self.controller.path)))
#             self.timer = rospy.Timer(rospy.Duration(0.1), self.controller_callback)
#         except Exception as e:
#             rospy.logerr(f"[FollowPlannedPath] Failed to receive path: {e}")
#             self.path_received = False

#     def controller_callback(self, event):
#         self.controller.update()

#     def update(self):
#         if not self.path_received:
#             return py_trees.common.Status.FAILURE
#         if not self.check_path_validity_client(self.controller.path):
#             rospy.logwarn("[FollowPlannedPath] Path became invalid during execution.")
#             self.cleanup()
#             return py_trees.common.Status.FAILURE
#         if self.controller.goal_reached:
#             rospy.loginfo("[FollowPlannedPath] Goal reached.")
#             self.cleanup()
#             return py_trees.common.Status.SUCCESS
#         return py_trees.common.Status.RUNNING


#     def terminate(self, new_status):
#         self.cleanup()

#     def cleanup(self):
#         if self.timer:
#             self.timer.shutdown()
#         self.controller.send_command(0.0, 0.0)
#         self.controller.goal_reached = False
#         self.controller.path = []

#     def check_path_validity_client(self,path):
#         rospy.wait_for_service('/check_path_service') # wait until the service is available
#         try:
#             check_path_validity = rospy.ServiceProxy('/check_path_service', CheckPath) #create proxy
#             path_msg = [PathPoint(x=float(p[0]), y=float(p[1]), z=0.0) for p in path]
#             response = check_path_validity(path_msg)
            
#             return response.is_valid
#         except rospy.ServiceException as e:
#             rospy.logerr("Service call failed: %s", e)

#!/usr/bin/env python
import rospy
import py_trees
import tf
import numpy as np
from nav_msgs.msg import Path
from controllers.PurePursuitController import PurePursuitController
from controllers.PidController import PidController
from visualization_msgs.msg import Marker,MarkerArray


class FollowPath(py_trees.behaviour.Behaviour):
    def __init__(self, name="FollowPlannedPath"):
        super(FollowPath, self).__init__(name)
        self.controller = PidController(
            odom_topic="/turtlebot/kobuki/odom_ground_truth",
            cmd_vel_topic="/turtlebot/kobuki/commands/velocity"
        )
        self.timer = None
        self.path_received = False

        # Add publishers for clearing RViz visuals
        self.tree_pub = rospy.Publisher("/turtlebot/rrt_tree", MarkerArray, queue_size=1, latch=True)
        self.path_pub = rospy.Publisher("/turtlebot/planning_path", Path, queue_size=1, latch=True)
        
    def initialise(self):
        try:
            rospy.loginfo("[FollowPlannedPath] Waiting for path...")
            msg = rospy.wait_for_message("/turtlebot/planned_path", Path, timeout=5.0)
            self.controller.path = [np.array([p.pose.position.x, p.pose.position.y]) for p in msg.poses]
            self.path_received = True
            rospy.loginfo("[FollowPlannedPath] Path received with {} waypoints.".format(len(self.controller.path)))
            self.timer = rospy.Timer(rospy.Duration(0.1), self.controller_callback)
        except Exception as e:
            rospy.logerr(f"[FollowPlannedPath] Failed to receive path: {e}")
            self.path_received = False

    def controller_callback(self, event):
        self.controller.update()

    def update(self):
        if not self.path_received:
            return py_trees.common.Status.FAILURE
        if self.controller.goal_reached:
            rospy.loginfo("[FollowPlannedPath] Goal reached.")
            self.cleanup()
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        self.cleanup()

    def cleanup(self):
        if self.timer:
            self.timer.shutdown()
        self.controller.send_command(0.0, 0.0)
        self.controller.goal_reached = False
        self.controller.path = []

        # Clear RRT tree markers
        delete_marker_array = MarkerArray()
        delete_marker = Marker()
        delete_marker.action = Marker.DELETEALL
        delete_marker.ns = "rrt_tree"
        delete_marker.header.frame_id = "odom"
        delete_marker.header.stamp = rospy.Time.now()
        delete_marker_array.markers.append(delete_marker)
        self.tree_pub.publish(delete_marker_array)

        # Clear path
        empty_path = Path()
        empty_path.header.frame_id = "odom"
        empty_path.header.stamp = rospy.Time.now()
        self.path_pub.publish(empty_path)

        rospy.loginfo("[FollowPlannedPath] Cleared RRT and Path from RViz")
