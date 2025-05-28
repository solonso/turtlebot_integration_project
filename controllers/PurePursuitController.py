#!/usr/bin/env python
import rospy
import numpy as np
from math import atan2, sqrt, sin, cos
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import Twist, PointStamped
import tf

class PurePursuitController:
    def __init__(self, odom_topic, cmd_vel_topic, lookahead_distance=0.2, linear_velocity=0.2, max_angular_velocity=0.3):
        self.lookahead_distance = lookahead_distance
        self.linear_velocity = linear_velocity
        self.max_angular_velocity = max_angular_velocity

        self.pose = None
        self.path = []
        self.current_index = 0
        self.goal_reached = False

        self.cmd_pub = rospy.Publisher(cmd_vel_topic, Twist, queue_size=1)
        self.lookahead_pub = rospy.Publisher("/pure_pursuit/lookahead_point", PointStamped, queue_size=1)
        rospy.Subscriber(odom_topic, Odometry, self.odom_callback)

        self.last_target = None

    def odom_callback(self, msg):
        orientation_q = msg.pose.pose.orientation
        _, _, yaw = tf.transformations.euler_from_quaternion([
            orientation_q.x,
            orientation_q.y,
            orientation_q.z,
            orientation_q.w
        ])
        self.pose = {
            "x": msg.pose.pose.position.x,
            "y": msg.pose.pose.position.y,
            "yaw": yaw
        }

    def find_lookahead_point(self):
        if self.pose is None or not self.path:
            return None

        for i in range(self.current_index, len(self.path)):
            wp_x, wp_y = self.path[i]
            dx = wp_x - self.pose["x"]
            dy = wp_y - self.pose["y"]
            d = sqrt(dx**2 + dy**2)
            if d >= self.lookahead_distance:
                self.current_index = i
                return wp_x, wp_y

        return self.path[-1] if self.path else None

    def update(self):
        if self.pose is None or not self.path:
            return

        dist_to_goal = np.linalg.norm(np.array(self.path[-1]) - np.array([self.pose["x"], self.pose["y"]]))
        if dist_to_goal < 0.1:
            self.goal_reached = True
            self.send_command(0.0, 0.0)
            return

        target = self.find_lookahead_point()
        if target is None:
            self.send_command(0.0, 0.0)
            return

        tx, ty = target
        dx = tx - self.pose["x"]
        dy = ty - self.pose["y"]
        angle_to_target = atan2(dy, dx)
        alpha = atan2(sin(angle_to_target - self.pose["yaw"]), cos(angle_to_target - self.pose["yaw"]))

        omega = 2.0 * self.linear_velocity * sin(alpha) / self.lookahead_distance
        omega = np.clip(omega, -self.max_angular_velocity, self.max_angular_velocity)

        self.send_command(self.linear_velocity, -omega)

        # publish lookahead point (optional)
        if self.last_target is None or np.linalg.norm(np.array(self.last_target) - np.array([tx, ty])) > 1e-4:
            pt = PointStamped()
            pt.header.stamp = rospy.Time.now()
            pt.header.frame_id = "map"
            pt.point.x = tx
            pt.point.y = ty
            pt.point.z = 0.0
            self.lookahead_pub.publish(pt)
            self.last_target = (tx, ty)

    def send_command(self, v, w):
        cmd = Twist()
        cmd.linear.x = np.clip(v, -self.linear_velocity, self.linear_velocity)
        cmd.angular.z = np.clip(w, -self.max_angular_velocity, self.max_angular_velocity)
        self.cmd_pub.publish(cmd)
