#!/usr/bin/env python
import rospy
import py_trees
from geometry_msgs.msg import Twist
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import Odometry, OccupancyGrid
from std_msgs.msg import Bool
import numpy as np
import tf

class Explore(py_trees.behaviour.Behaviour):
    def __init__(self, name):
        super(Explore, self).__init__(name)
        self.cmd_pub = None
        self.rate = None
        # self.bridge_pub =  rospy.Publisher("/bridge_activation", Bool, queue_size=1, latch=True)
        self.stitch_time = rospy.get_param("~stitch_time", 2)     # How often to stitch while scanning
        self.exploration_cloud_pub = rospy.Publisher('/exploration_cloud_in', PointCloud2, queue_size=1)
        rospy.Timer(rospy.Duration(self.stitch_time), self.stitch_cb)

        self.sub = rospy.Subscriber("/filtered_cloud", PointCloud2, self._cb_cloud, queue_size=1)
        self.latest_cloud_msg = None
        self.scanning = False


        self.grid_map_sub = rospy.Subscriber("/projected_map", OccupancyGrid, self._cb_grid_map)
        self.projected_scan =  rospy.Publisher('/projected_scan', OccupancyGrid, queue_size=1)
        self.last_projected_scan = None

        self.odom_sub = rospy.Subscriber('/turtlebot/kobuki/odom_ground_truth', Odometry, self._cb_odom, queue_size=1)
        self.current_pose = None

    def setup(self):
        """
        Called once during the setup phase of the behavior tree.
        """
        self.cmd_pub = rospy.Publisher("/turtlebot/kobuki/commands/velocity", Twist, queue_size=1)
        self.rate = rospy.Rate(10)  # 10 Hz
    
    def _cb_grid_map(self, msg):
        self.last_projected_scan = msg

    def _cb_cloud(self, msg):
        if self.scanning:
            self.latest_cloud_msg = msg

    def _cb_odom(self, odom):
        _, _, yaw = tf.transformations.euler_from_quaternion([odom.pose.pose.orientation.x, 
                                                              odom.pose.pose.orientation.y,
                                                              odom.pose.pose.orientation.z,
                                                              odom.pose.pose.orientation.w])

        # Store current position (x, y, yaw) as a np.array in self.current_pose var.
        self.current_pose = np.array([(odom.pose.pose.position.x), 
                                      (odom.pose.pose.position.y), 
                                      yaw])

    def stitch_cb(self, event):
        if self.scanning  and self.latest_cloud_msg is not None:
            rospy.loginfo("Explorer: Stitching and publishing point cloud to OctoMap.")
            self.exploration_cloud_pub.publish(self.latest_cloud_msg) 
     
    def initialise(self):
        """
        Called each time the behavior is entered.
        """
        rospy.loginfo(f"{self.name}: Initialising rotation behavior.")

    def shortest_angular_distance(self, from_angle, to_angle):
        return np.arctan2(np.sin(to_angle - from_angle), np.cos(to_angle - from_angle))

        
    def update(self):
        """
        Rotate 360° and stop when the yaw returns near the starting orientation.
        """
        if self.current_pose is None:
            rospy.logwarn(f"{self.name}: No pose information available yet.")
            return py_trees.common.Status.RUNNING

        if not self.scanning:
            rospy.loginfo(f"{self.name}: Starting 360° rotation.")
            self.start_yaw = self.current_pose[2]
            self.total_rotation = 0.0
            self.previous_yaw = self.start_yaw
            self.start_time = rospy.Time.now()
            self.scanning = True

        cmd = Twist()
        cmd.angular.z = 0.3  # Rotate counter-clockwise
        self.cmd_pub.publish(cmd)

        current_yaw = self.current_pose[2]
        delta_yaw = self.shortest_angular_distance(self.previous_yaw, current_yaw)
        self.total_rotation += delta_yaw
        self.previous_yaw = current_yaw

        # Check if completed full rotation
        if abs(self.total_rotation) >= 2 * np.pi - 0.1:  # 360 deg - tolerance
            rospy.loginfo(f"{self.name}: Rotation complete. Total yaw change: {np.degrees(self.total_rotation):.2f}°")
            self.cmd_pub.publish(Twist())  # Stop rotation
            self.scanning = False
            return py_trees.common.Status.SUCCESS

        # Timeout safety
        if (rospy.Time.now() - self.start_time).to_sec() > 30:
            rospy.logerr(f"{self.name}: Timeout during rotation.")
            self.cmd_pub.publish(Twist())
            self.scanning = False
            return py_trees.common.Status.FAILURE

        return py_trees.common.Status.RUNNING



    def terminate(self, new_status):
        """
        Called when the behavior is stopped or transitions to another state.
        """
        cmd = Twist()
        cmd.angular.z = 0
        self.cmd_pub.publish(cmd)
        rospy.loginfo(f"{self.name}: Terminating behavior.")


if __name__ == '__main__':
    rospy.init_node('explore')
    # Create behavior instance
    explore = Explore(name="Explore360")

    # Run setup
    explore.setup()
    # Run one full tick manually
    # explore.tick_once()
    rospy.sleep(100)
    # Optional: run multiple ticks in a loop (only needed if behavior requires ticking) 
    while not rospy.is_shutdown():
        explore.tick_once()
        rospy.sleep(15)