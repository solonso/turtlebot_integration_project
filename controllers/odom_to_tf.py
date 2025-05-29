#!/usr/bin/env python
import rospy
import tf
from nav_msgs.msg import Odometry


# This node is used to publish tf based on the odometry of the vehicle
def callback(msg):
    br = tf.TransformBroadcaster()
    br.sendTransform(
        (msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z),
        (
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w,
        ),
        rospy.Time.now(),
        callback.tgt,
        callback.src,
    )


def listener():
    rospy.init_node("odom_to_tf", anonymous=True)
    callback.tgt = rospy.get_param("~base_footprint", "/turtlebot/kobuki/base_footprint")
    callback.src = rospy.get_param("~fixed_frame", "/odom")
    rospy.Subscriber("odom", Odometry, callback)
    rospy.spin()


if __name__ == "__main__":
    listener()
