#!/usr/bin/env python
import rospy
import numpy as np
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker 
from manipulator import Manipulator         
from common import *
from subtasks import *
from sensor_msgs.msg import JointState
from scipy.spatial.transform import Rotation as R 
from mobilemanipulator import MobileManipulator
from nav_msgs.msg import Odometry
from tf.transformations import *
import rospy
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Quaternion
import numpy as np 
import rospkg

class TaskPriority:
    def __init__(self, goal=None):
        self.robot = MobileManipulator()
        self.state= np.zeros(3).reshape(3,1)
        self.q = np.zeros(self.robot.getDOF())

        self.wheel_radius = 0.035
        self.wheel_base = 0.23

        self.goals = [
                    # np.array([0.3, 0.0, -0.25]),
                    np.array([0.30, -0.1, -0.1]),
                    np.array([0.20, -0.1, -0.2]),
                    np.array([0.35, -0.1, -0.15]),
                    # np.array([2.023679308731907, 0.0006081776229313468, -0.25])
            ]
            
        self.goal_idx = 0
        self.wait_counter = 0
        self.goal_wait_steps =50
        self.error_log = []
        self.last_time = rospy.Time.now()

        rospy.on_shutdown(self.save_error_log)  # save error log on shutdown

        self.joint_state_topic = rospy.get_param("~joint_state_topic", "/turtlebot/joint_states")
        self.velocity_command_topic = rospy.get_param("~velocity_command_topic", "/turtlebot/swiftpro/joint_velocity_controller/command")
        # self.joint_names = rospy.get_param("~joint_names", ['swiftpro/joint1', 'swiftpro/joint2', 'swiftpro/joint3', 'swiftpro/joint4'])
        joint_names_str = rospy.get_param("~joint_names", "turtlebot/swiftpro/joint1,turtlebot/swiftpro/joint2,turtlebot/swiftpro/joint3,turtlebot/swiftpro/joint4")
        self.joint_names = joint_names_str.split(",")


        rospy.Subscriber(self.joint_state_topic, JointState, self.joint_state_callback)
        rospy.Subscriber("/turtlebot/kobuki/odom_groundtruth", Odometry, self.odom_cbk)
        self.vel_pub = rospy.Publisher(self.velocity_command_topic, Float64MultiArray, queue_size=10)
        self.wheel_pub = rospy.Publisher("/turtlebot/kobuki/commands/wheel_velocities", Float64MultiArray, queue_size=10)


        self.pose_EE_pub = rospy.Publisher('pose_EE', PoseStamped, queue_size=10)
        # self.goal_pub = rospy.Publisher('goal', PoseStamped, queue_size=10)
        # self.marker_pub = rospy.Publisher('visualization_marker', Marker, queue_size=10)
        
        self.control_timer = rospy.Timer(rospy.Duration(0.05), self.control_loop)
        self.visualizer = rospy.Publisher("/vis_goal_n_pose",Float64MultiArray,queue_size=1)
       
        self.marker_pub = rospy.Publisher('visualization_marker_array', MarkerArray, queue_size=10)
        
    def create_sphere_marker(self,frame_id, ns, marker_id, transform, scale=0.05, color=(0.0, 0.5, 1.0, 1.0)):
        """
        Create a SPHERE marker at the origin of the given transform.
        Args:
            frame_id (str): parent frame id for marker
            ns (str): namespace
            marker_id (int): unique marker id
            transform (np.ndarray): 4x4 transform matrix
            scale (float): diameter of the sphere
            color (tuple): RGBA color of the sphere
        Returns:
            Marker: Sphere marker
        """
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = rospy.Time.now()
        marker.ns = ns
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        # Position at the transform origin
        origin = transform[:3, 3]
        marker.pose.position = Point(*origin)
        # No rotation needed; default orientation
        marker.pose.orientation = Quaternion(0, 0, 0, 1)
        # Uniform scale for sphere diameter
        marker.scale.x = scale
        marker.scale.y = scale
        marker.scale.z = scale
        # RGBA color
        marker.color.r = color[0]
        marker.color.g = color[1]
        marker.color.b = color[2]
        marker.color.a = color[3]
        return marker
    
    def odom_cbk(self, odom_msg):
        q = odom_msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion((q.x, q.y, q.z, q.w))

        self.state = np.array([
            [odom_msg.pose.pose.position.x],
            [odom_msg.pose.pose.position.y],
            [yaw]
        ])

    def save_error_log(self):
        rospack = rospkg.RosPack()
        pkg_path = rospack.get_path("intervention_project")
        save_path = f"{pkg_path}/error_log.csv"
        tasks_array = np.array(self.tasks_log).T
        np.savetxt(save_path, tasks_array, delimiter=",")
        rospy.loginfo(f"Saved error norm log to {save_path}")
        
    def joint_state_callback(self, data):
        if data.name == self.joint_names:
            q = np.array(data.position).reshape(4, 1)
            self.q = q

    def solve_task_priority(self, tasks):
        P = np.eye(self.robot.getDOF())
        dq = np.zeros((self.robot.getDOF(), 1))
        self.robot.update(dq,0,self.state)

        # dq = np.zeros((self.robot.getDOF(), 1)) 
        # self.robot.update(dq, 0.0)
        for task in tasks:
            task.update(self.robot)
            if task.isActive():
                J = task.getJacobian()
                err = task.getError()
                J_bar = J @ P
                # J_DLS = DLS(J_bar, 0.1)
                # W = [1, 1, 1, 1, 1, 1]
                # W = np.diag([1000.0, 1000.0, 1.0, 1.0, 1.0, 1.0])
                # J_DLS = DLS_weighted(J_bar, 0.01, W)
                W = [100000000.0, 100000000.0, 1.0, 1.0, 1.0, 1.0]
                # W = [1.0, 1.0, 1000.0, 1000.0, 1000.0, 1000.0]
                J_DLS = W_DLS(J_bar, 0.01, W)
                J_pinv = np.linalg.pinv(J_bar)
                dq += J_DLS @ (err - J @ dq)
                P -= J_pinv @ J_bar

        dq *= 0.2 #np.clip(dq, -0.3, 0.3)
        if not hasattr(self, 'tasks_log'):
            self.tasks_log = [[] for _ in range(len(tasks))]

        for i, task in enumerate(tasks):
            if len(task.error_norm) > 0:
                self.tasks_log[i].append(task.error_norm[-1])
            else:
                self.tasks_log[i].append(0.0)

        return dq.reshape(self.robot.getDOF(), 1)
    
    def send_velocity(self, dq):
        joint_msg = Float64MultiArray()
        joint_msg.data = dq[2:, 0].tolist()
        self.vel_pub.publish(joint_msg)

        w = dq[0, 0]
        v = dq[1, 0]
        v_r = (2 * v + w * self.wheel_base) / (2 * self.wheel_radius)
        v_l = (2 * v - w * self.wheel_base) / (2 * self.wheel_radius)

        wheel_msg = Float64MultiArray()
        wheel_msg.data = [v_r, v_l]
        self.wheel_pub.publish(wheel_msg)
    
    def control_loop(self, event):
        if rospy.is_shutdown():
            
            return
        current_goal = self.goals[self.goal_idx].reshape(3, 1)
        # current_goal = self.goals[self.goal_idx].reshape(4, 1)
        tasks = [
            #[upper_limit, upper_activation, lower_limit, lower_activation]
            # JointLimits(
            #     "Joint 1 limit",
            #     np.array([[0.0]]),
            #     np.array([0.5, 0.05, -0.5, 0.05]),
            #     1
            # ),

            # JointLimits(
            #     "Joint 2 limit",
            #     np.array([[0.0]]),
            #     np.array([0.5, 0.05, -0.5, 0.05]),
            #     2
            # ),

            # JointLimits(
            #     "Joint 3 limit",
            #     np.array([[0.0]]),
            #     np.array([0.5, 0.05, -0.5, 0.05]),
            #     3
            # ),

            # JointLimits(
            #     "Joint 4 limit",
            #     np.array([[0.0]]),
            #     np.array([0.5, 0.05, -0.5, 0.05]),
            #     4
            # ),


            Position3D("EE Position", current_goal, self.robot, link=6),
            # Orientation3D("end effector orientation", np.array([0]), self.robot, link=4), 
            # Configuration3D("joint configuration", current_goal, self.robot, link=4),
            # JointPosition("Joint 1 position", np.array([0]).reshape(1,1), self.robot, joint=0)  # Ensure shape (1,1)
        ]

        now = rospy.Time.now()
        dt = (now - self.last_time).to_sec()
        self.last_time = now

        self.robot.update_joints(self.q,self.state)
        dq = self.solve_task_priority(tasks)

        
        # self.robot.update(dq, dt, self.state)  # now uses real dt
        # self.q = self.robot.q
        for task in tasks:
            task.update(self.robot)

        T = self.robot.getEETransform()
        goal = current_goal.flatten() 
        T_flat = T.flatten()
        msg = Float64MultiArray(data=np.concatenate((goal, T_flat)).tolist())

        transforms = self.robot.getTransforms()
        m_arr = MarkerArray()
        for idx, T in enumerate(transforms):
            ns = f"link_{idx}"
            sphere = self.create_sphere_marker(
                frame_id='world_ned',
                ns=ns,
                marker_id=idx,
                transform=T,
                scale=0.06,
                color=(0.0, 0.8, 0.2, 0.4)
            )
            m_arr.markers.append(sphere)

        # Publish markers
        self.marker_pub.publish(m_arr)

        self.visualizer.publish(msg)

        # NEW: Print EE position
        pos = T[:3, 3]
        # rospy.loginfo("Current EE position: x=%.4f, y=%.4f, z=%.4f", pos[0], pos[1], pos[2])

        error = tasks[-1].getError()
        # print(error)
        err_norm = np.linalg.norm(error)

        ### error log ###
        self.error_log.append(err_norm)


        if err_norm < 0.01:
            self.wait_counter += 1
            if self.wait_counter >= self.goal_wait_steps:
                self.goal_idx = (self.goal_idx + 1) % len(self.goals)
                self.wait_counter = 0
        else:
            self.wait_counter = 0

        # msg = Float64MultiArray()
        # msg.data = dq.flatten().tolist()
        # self.vel_pub.publish(msg)
        self.send_velocity(dq)

def main():
    rospy.init_node('task_priority_node', anonymous=True)
    rospy.sleep(1)
    TaskPriority()
    rospy.spin()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass