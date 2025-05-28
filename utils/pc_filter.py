import rospy
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

def callback(msg):
    # Convert PointCloud2 to list of points
    points = list(pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True))

    # Filtro: tieni solo i punti nel box desiderato
    filtered_points = [p for p in points if 
                       -1.0 < p[0] < 1.0 and   # x
                       -0.5 < p[1] < 0.5 and   # y
                        0.2 < p[2] < 1.5]      # z

    header = Header()
    header.stamp = rospy.Time.now()
    header.frame_id = msg.header.frame_id

    filtered_msg = pc2.create_cloud_xyz32(header, filtered_points)
    pub.publish(filtered_msg)

rospy.init_node('simple_cloud_filter')
sub = rospy.Subscriber("/point_cloud", PointCloud2, callback)
pub = rospy.Publisher("/filtered_cloud", PointCloud2, queue_size=1)
rospy.spin()
