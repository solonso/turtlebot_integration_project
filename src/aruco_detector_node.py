#!/usr/bin/env python

import rospy
import numpy as np
import cv2
import cv2.aruco as aruco
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose, PoseArray, Point, Quaternion
from cv_bridge import CvBridge
import tf
import tf.transformations as tft


class ArucoDetector:
    def __init__(self):
        rospy.init_node('aruco_detector_node')

        # Bridge to convert ROS Image messages to OpenCV images
        self.bridge = CvBridge()

        # Camera calibration parameters
        self.camera_matrix = None
        self.dist_coeffs = None

        # TF listener to get transform between camera and world_ned
        self.tf_listener = tf.TransformListener()

        # Subscribers
        rospy.Subscriber('/turtlebot/kobuki/realsense/color/image_color', Image, self.image_callback)
        rospy.Subscriber('/turtlebot/kobuki/realsense/color/camera_info', CameraInfo, self.camera_info_callback)

        # Publisher for all detected marker poses in world_ned frame
        self.pose_array_pub = rospy.Publisher('/aruco/poses_world', PoseArray, queue_size=10)

        # ArUco detection setup
        self.aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_ARUCO_ORIGINAL)
        self.parameters = aruco.DetectorParameters()
        self.marker_length = 0.05  # Marker side length in meters

    def camera_info_callback(self, msg):
        # Extract intrinsic calibration from CameraInfo
        self.camera_matrix = np.array(msg.K).reshape((3, 3))
        self.dist_coeffs = np.array(msg.D)

    def image_callback(self, msg):
        if self.camera_matrix is None:
            return

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        corners, ids, _ = aruco.detectMarkers(gray, self.aruco_dict, parameters=self.parameters)

        if ids is not None:
            aruco.drawDetectedMarkers(frame, corners, ids)

            rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
                corners, self.marker_length, self.camera_matrix, self.dist_coeffs)

            # Initialize PoseArray message
            pose_array = PoseArray()
            pose_array.header.stamp = rospy.Time.now()
            pose_array.header.frame_id = "world_ned"

            for i in range(len(ids)):
                try:
                    # Get world_ned → camera_color_frame transform
                    (trans, rot) = self.tf_listener.lookupTransform(
                        "world_ned", "camera_color_frame", rospy.Time(0))

                    # Create homogeneous transformation world → camera
                    T_wc = tft.compose_matrix(translate=trans, angles=tft.euler_from_quaternion(rot))

                    # Convert from OpenCV camera frame to ROS camera frame:
                    # OpenCV:  X=right, Y=down, Z=forward
                    # ROS:     X=forward, Y=left, Z=up

                    R_cv2ros = np.array([[0, 0, 1],
                                        [-1, 0, 0],
                                        [0, -1, 0]])

                    # Apply to rotation
                    R_cm, _ = cv2.Rodrigues(rvecs[i][0])
                    R_ros = R_cv2ros @ R_cm

                    # Apply to translation
                    tvec_ros = R_cv2ros @ tvecs[i][0]

                    # Build homogeneous transform
                    T_cm = np.eye(4)
                    T_cm[:3, :3] = R_ros
                    T_cm[:3, 3] = tvec_ros

                    # Compute world → marker transform
                    T_wm = np.dot(T_wc, T_cm)
                    pos = T_wm[:3, 3]
                    quat = tft.quaternion_from_matrix(T_wm)

                    # Add Pose to array
                    pose = Pose()
                    pose.position = Point(*pos)
                    pose.orientation = Quaternion(*quat)
                    pose_array.poses.append(pose)

                except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
                    rospy.logwarn("TF transform from world_ned to camera_color_frame not available.")

            # Publish PoseArray
            self.pose_array_pub.publish(pose_array)


if __name__ == '__main__':
    ArucoDetector()
    rospy.spin()
