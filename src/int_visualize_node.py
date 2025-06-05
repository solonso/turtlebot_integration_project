#!/usr/bin/env python

import rospy
from geometry_msgs.msg import Point,Pose
from visualization_msgs.msg import Marker
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float64MultiArray
from scipy.spatial.transform import Rotation as R
import numpy as np

class Visualizer:
    def __init__(self):
        rospy.init_node('trajectory_visualizer', anonymous=True)

        self.traj_marker_pub = rospy.Publisher("/ee_trajectory_marker", Marker, queue_size=1)
        self.ee_marker_pub = rospy.Publisher("/ee_marker", Marker, queue_size=1)
        self.goal_marker_pub = rospy.Publisher("/goal_marker", Marker, queue_size=1)
        self.axes_pub = rospy.Publisher("/ee_axes", PoseStamped, queue_size=1)

        self.traj_points = []
        rospy.Subscriber("/vis_goal_n_pose", Float64MultiArray, self.vis_cb, queue_size=1)

        self.base_frame = "world_ned"#rospy.get_param("~base_frame", "swiftpro/manipulator_base_link")


    def vis_cb(self, msg):
        data = np.array(msg.data)
        if len(data) < 19:
            return

        goal = data[0:3]
        T = data[3:19].reshape(4, 4)
        ee_pos = T[:3, 3]

        self.visualize_goal(goal)
        self.plot_ee_sphere(ee_pos)
        self.update_trajectory(ee_pos)
        self.publish_ee_pose(T)

    def visualize_goal(self, goal):
        goal = np.array(goal).flatten()
        # Marker goal
        marker = Marker()
        marker.header.frame_id = self.base_frame
        marker.header.stamp = rospy.Time.now()
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = goal[0]
        marker.pose.position.y = goal[1]
        marker.pose.position.z = goal[2]
        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = 0.0
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.01
        marker.scale.y = 0.01
        marker.scale.z = 0.01
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0
        marker.lifetime = rospy.Duration(0)
        self.goal_marker_pub.publish(marker)

    def plot_ee_sphere(self, ee_pos):
        m = Marker()
        m.header.frame_id = self.base_frame
        m.header.stamp = rospy.Time.now()
        m.ns = "ee_point"
        m.id = 1
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = ee_pos[0]
        m.pose.position.y = ee_pos[1]
        m.pose.position.z = ee_pos[2]
        m.pose.orientation.w = 1.0
        m.color.r = 0.0
        m.color.g = 0.0
        m.color.b = 1.0
        m.color.a = 1.0
        self.ee_marker_pub.publish(m)

    def update_trajectory(self, ee_pos):
        p = Point(x=ee_pos[0], y=ee_pos[1], z=ee_pos[2])
        self.traj_points.append(p)

        marker = Marker()
        marker.header.frame_id = self.base_frame
        marker.header.stamp = rospy.Time.now()
        marker.ns = "trajectory"
        marker.id = 2
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.points = self.traj_points
        marker.scale.x = 0.0005
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0
        self.traj_marker_pub.publish(marker)

    def publish_ee_pose(self, T):
        p = PoseStamped()
        p.header.frame_id = self.base_frame
        p.header.stamp = rospy.Time.now()
        
        p.pose.position.x = T[0, 3]
        p.pose.position.y = T[1, 3]
        p.pose.position.z = T[2, 3]

        rot = R.from_matrix(T[:3, :3])
        quat = rot.as_quat()
        p.pose.orientation.x = quat[0]
        p.pose.orientation.y = quat[1]
        p.pose.orientation.z = quat[2]
        p.pose.orientation.w = quat[3] 
        self.axes_pub.publish(p)
if __name__ == '__main__':
    Visualizer()
    rospy.spin()
