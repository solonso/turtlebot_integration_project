import rospy
from sensor_msgs.msg import Image, CameraInfo

class CameraProcessor:
    def __init__(self):
        self.camera_info_received = False
        self.cached_camera_info = None

        # Subscribers
        rospy.Subscriber("/turtlebot/kobuki/realsense/depth/image_rect_raw", Image, self.image_callback)
        rospy.Subscriber("/turtlebot/kobuki/realsense/depth/camera_info", CameraInfo, self.camera_info_callback, queue_size=1)
        self.info_pub = rospy.Publisher("/modified_camera_info", CameraInfo, queue_size=1)

    def camera_info_callback(self, msg):
        if not self.camera_info_received:
            self.cached_camera_info = msg
            self.camera_info_received = True

    def image_callback(self, image_msg):
        if not self.camera_info_received:
            return
        
        self.cached_camera_info.header.stamp = image_msg.header.stamp
        self.info_pub.publish(self.cached_camera_info)

if __name__ == '__main__':
    rospy.init_node('camera_processor_node')
    processor = CameraProcessor()
    rospy.spin()
