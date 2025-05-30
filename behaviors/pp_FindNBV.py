#!/usr/bin/env python
import rospy
import py_trees
import numpy as np
import tf
from nav_msgs.msg import Odometry, OccupancyGrid
from geometry_msgs.msg import PoseStamped
from planners.NextBestView import compute_NBV
from scripts.turtlebot_online_path_planning_node import OnlinePlanner
from geometry_msgs.msg import PoseArray, Pose,Point,Quaternion
from visualization_msgs.msg import Marker,MarkerArray
from nav_msgs.msg import Path

class FindNBV(py_trees.behaviour.Behaviour):
    def __init__(self, name, nb_samples=100):
        super(FindNBV, self).__init__(name)
        self.blackboard = py_trees.blackboard.Client(name=self.name)
        self.blackboard.register_key("goals", access=py_trees.common.Access.WRITE) 
        self.blackboard.register_key("aruco_goal", access=py_trees.common.Access.READ)
        self.blackboard.register_key("aruco_goal", access=py_trees.common.Access.WRITE)

        self.goal_pub = None
        # self.bridge_pub = None
        self.map = None
        self.current_pose = None
        self.planner = None

        self.nb_samples = nb_samples
        self.max_blacklist = max(8, int(0.25 * self.nb_samples))
        self.bad_counter   = 0
        self.candidate_data_pub = None
        self.candidates_pub = rospy.Publisher("/nbv_candidates_data", PoseArray, queue_size=10)
        self.pose_pub = rospy.Publisher("/nbv_selected_pose", PoseStamped, queue_size=10)
        self.tree_pub = rospy.Publisher("/turtlebot/rrt_tree", MarkerArray, queue_size=1, latch=True)
        self.path_pub = rospy.Publisher("/turtlebot/planning_path", Path, queue_size=1, latch=True)

    def setup(self):
        # self.bridge_pub = rospy.Publisher("/bridge_activation", Bool, queue_size=1, latch=True)
        self.goal_pub = rospy.Publisher("/next_best_view_goal", PoseStamped, queue_size=1) # TODO
        self.grid_map_sub = rospy.Subscriber("/projected_map", OccupancyGrid, self._cbk_grid_map)
        self.odom_sub = rospy.Subscriber("/turtlebot/kobuki/odom_ground_truth", Odometry, self._cbk_odom)
         
        # one shared online–RRT instance
        self.planner = OnlinePlanner(
           gridmap_topic='/projected_map',
           odom_topic='/turtlebot/kobuki/odom_ground_truth',
           cmd_vel_topic='/turtlebot/kobuki/commands/velocity',
           dominion=np.array([-10.0, 10.0, -10.0, 10.0]),
           robo_radius=0.22
       )
        return True

    def initialise(self):
        # self.bridge_pub.publish(Bool(True))  # Enable pointcloud update to receive map
        rospy.loginfo(f"{self.name}: Waiting for map and odom...")
        # rospy.wait_for_message("/turtlebot/odom_ground_truth", Odometry)
        # rospy.sleep(0.2)
 
    def update(self):
        # self.bridge_pub.publish(Bool(True))
        # rospy.sleep(2)
        # rospy.wait_for_message("/projected_map", OccupancyGrid)
        if self.blackboard.get("aruco_goal") is not None:
            x,y,z = self.blackboard.get("aruco_goal")
            self.blackboard.set("goals", [[x, y-0.2,0]])  
            self.blackboard.set("aruco_goal", None) 
            rospy.logwarn(f"{self.name}: Aruco goal found. Skippinf FindNBV...")
            return py_trees.common.Status.SUCCESS
        
        if self.map is None or self.current_pose is None:
            rospy.logwarn(f"{self.name}: Map or pose not ready.")
            return py_trees.common.Status.RUNNING
        # self.bridge_pub.publish(Bool(False))  # Disable pointcloud update during NBV selection
        
        pose,candidates = compute_NBV(
            map_msg=self.map,
            odom_pose=self.current_pose,
            nb_samples=self.nb_samples,          # ← use the stored value
            occupancy_radius=0.2,
            max_sample_radius=10,
            weights=(0.1, 0.55, 0.35) # w_d, w_f, w_ct weights for distance, field of view, and coverage.
        )

        pose_array_msg = PoseArray()
        pose_array_msg.header.stamp = rospy.Time.now()
        pose_array_msg.header.frame_id = self.map.header.frame_id
        pose_array_msg.poses = [
                Pose(
                    position=Point(x=c[0], y=c[1], z=0),  # c[0], c[1] are x and y positions
                    orientation=Quaternion(*tf.transformations.quaternion_from_euler(0, 0, c[2]))  # c[2] is the yaw
                ) 
                for c in candidates
                    ]
        self.candidates_pub.publish(pose_array_msg)


        if pose is not None:
            # ========== ADD THIS BLOCK ==========
            best_pose = pose.position
            # from MyBehaviours.turtlebot_online_path_planning_node_conti import OnlinePlanner
            # online_planner = OnlinePlanner(gridmap_topic='/projected_map',
            #                             odom_topic='/turtlebot/odom_ground_truth',
            #                             cmd_vel_topic='/turtlebot/kobuki/commands/velocity',
            #                             dominion=np.array([-10.0, 10.0, -10.0, 10.0]),
            #                             distance_threshold=1)

            # planner was initialised in setup(); make sure it already has a map
            if not self.planner.svc.there_is_map:
                rospy.logwarn(f"{self.name}: quick‑check skipped, map not ready.")
                return py_trees.common.Status.RUNNING
            
            rospy.loginfo(f"Checking NBV goal at: ({best_pose.x:.2f}, {best_pose.y:.2f})")

            # use only (x, y) for the probe
            # probe_ok = self.planner.quick_check(
            #     start=self.current_pose[0:2],
            #     goal=[best_pose.x, best_pose.y],
            #     max_iter=150    # can change to 150
            # )

            #===========================================TO WORK ON
            # if not probe_ok:
            #     rospy.logwarn(f"{self.name}: NBV path not valid, blacklisting.")
            #     if not hasattr(self, "blacklist"):
            #         self.blacklist = []
            #     self.blacklist.append(best_pose)
                
            #     self.bad_counter += 1
            #     if self.bad_counter >= self.max_blacklist:
            #         self.bad_counter = 0
            #         return py_trees.common.Status.FAILURE   # <‑‑ tell BT to re‑explore
            #     return py_trees.common.Status.RUNNING
            # else:
            #     self.bad_counter = 0        # ← reset on success
            #     self.blacklist = []     # start fresh
            # =====================================

            x_w, y_w = best_pose.x, best_pose.y
            yaw = tf.transformations.euler_from_quaternion(
                [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w])[2]  # yaw is the 3rd element (roll, pitch, yaw)
            self.blackboard.set("goals", [[x_w, y_w,yaw]])   # one‑goal list
            pose_msg = PoseStamped()
            pose_msg.header.stamp = rospy.Time.now()
            pose_msg.header.frame_id = self.map.header.frame_id
            pose_msg.pose = pose
            self.pose_pub.publish(pose_msg)

            # pose_stamped = PoseStamped()
            # pose_stamped.header.stamp = rospy.Time.now()
            # pose_stamped.header.frame_id = self.map.header.frame_id
            # pose_stamped.pose = pose
            # self.goal_pub.publish(pose_stamped)
            rospy.loginfo(f"{self.name}: Published NBV pose.")
            return py_trees.common.Status.SUCCESS

        else:
            rospy.logwarn(f"{self.name}: Failed to compute NBV.")
            return py_trees.common.Status.FAILURE


    def terminate(self, new_status):
        # rospy.loginfo(f"{self.name}: Terminating.")

        # re‑enable the point‑cloud bridge for the next Explore action
        # self.bridge_pub.publish(Bool(True))
        self.cleanup()
        rospy.loginfo(f"{self.name}: Terminating.")

    # ================ ROS Callbacks =================

    def _cbk_grid_map(self, msg):
        self.map = msg

    def _cbk_odom(self, msg):
        _, _, yaw = tf.transformations.euler_from_quaternion([
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w
        ])
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        self.current_pose = (x, y, yaw)
        
    def cleanup(self): 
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
