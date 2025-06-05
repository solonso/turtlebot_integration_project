#!/usr/bin/env python
import rospy
import numpy as np
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker 
from src.int_manipulator import Manipulator         
from common import *
from subtasks import *
from sensor_msgs.msg import JointState
from scipy.spatial.transform import Rotation as R 
from src.int_mobilemanipulator import MobileManipulator
from nav_msgs.msg import Odometry
from tf.transformations import *
import rospy
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Quaternion
import numpy as np 
import rospkg
import os
from scipy.spatial.transform import Rotation as R

class TaskPriority:
    def __init__(self,robot, goals,tasks,tolerance,weight,caller,damping=0.01,use_timer=True):
        self.state= np.zeros(3).reshape(3,1)
        self.robot = robot
        self.damping = damping
        # self.q = np.zeros(self.robot.getDOF())
        self.q = None
        self.wheel_radius = 0.035
        self.wheel_base = 0.23
        self.goals = None
        self.goals = goals
        self.tolerance = tolerance
        self.tasks = tasks
        self.weights = weight
        self.goal_idx = 0
        self.wait_counter = 0
        self.goal_wait_steps = 150
        # self.error_log = [] 
        self.last_time = rospy.Time.now() 
        self.caller= caller
        rospy.on_shutdown(self.save_error_log)  # save error log on shutdown

        ####For time based goal switching
        self.goal_duration = rospy.Duration(10.0)  # time to stay at each goal (in seconds)
        self.goal_start_time = rospy.Time.now()

        ### error log ###
        self.error_log = []
        self.tasks_log = None  # placeholder
        self.task_names = None # placeholder
        self.task_limits = None  # placeholder for dynamic joint limits


        self.joint_state_topic = rospy.get_param("~joint_state_topic", "/turtlebot/joint_states")
        self.velocity_command_topic = rospy.get_param("~velocity_command_topic", "/turtlebot/swiftpro/joint_velocity_controller/command")
        # self.joint_names = rospy.get_param("~joint_names", ['swiftpro/joint1', 'swiftpro/joint2', 'swiftpro/joint3', 'swiftpro/joint4'])
        joint_names_str = rospy.get_param("~joint_names", "turtlebot/swiftpro/joint1,turtlebot/swiftpro/joint2,turtlebot/swiftpro/joint3,turtlebot/swiftpro/joint4")
        self.joint_names = joint_names_str.split(",")

        rospy.Subscriber(self.joint_state_topic, JointState, self.joint_state_callback)
        rospy.Subscriber("turtlebot/kobuki/odom", Odometry, self.odom_cbk)
        self.vel_pub = rospy.Publisher(self.velocity_command_topic, Float64MultiArray, queue_size=10)
        self.wheel_pub = rospy.Publisher("/turtlebot/kobuki/commands/wheel_velocities", Float64MultiArray, queue_size=10)

        #for rosbag
        self.error_pub = rospy.Publisher("tp/task_errors", Float64MultiArray, queue_size=10)
        self.dq_pub = rospy.Publisher("tp/joint_velocities", Float64MultiArray, queue_size=10)



        self.pose_EE_pub = rospy.Publisher('pose_EE', PoseStamped, queue_size=10)
        # self.goal_pub = rospy.Publisher('goal', PoseStamped, queue_size=10)
        # self.marker_pub = rospy.Publisher('visualization_marker', Marker, queue_size=10)
        if use_timer:
            self.control_timer = rospy.Timer(rospy.Duration(0.05), self.control_loop)
        self.visualizer = rospy.Publisher("/vis_goal_n_pose",Float64MultiArray,queue_size=1)
       
        self.marker_pub = rospy.Publisher('visualization_marker_array', MarkerArray, queue_size=10)
    

    # def save_error_log(self,caller="tp_manipulator"):
    #     if self.tasks_log is None:
    #         rospy.logwarn("No task log data to save.")
    #         return

    #     # Flatten nested arrays to scalars
    #     clean_logs = []
    #     for log in self.tasks_log:
    #         # cleaned = [float(np.asscalar(np.array(x))) if isinstance(x, (list, np.ndarray)) else float(x) for x in log]
    #         cleaned = [float(np.array(x).item()) if isinstance(x, (list, np.ndarray)) else float(x) for x in log]

    #         clean_logs.append(cleaned)

    #     max_len = max(len(log) for log in clean_logs)
    #     padded_logs = [log + [0.0] * (max_len - len(log)) for log in clean_logs]

    #     tasks_array = np.array(padded_logs).T 
    #     header = ",".join(self.task_names)

    #     np.savetxt(f"{self.caller}_error_log.csv",
    #             tasks_array,
    #             delimiter=",",
    #             header=header,
    #             comments='')
        
    #     if self.task_limits is not None:
    #         np.savetxt("task_limits.csv",
    #                 np.array(self.task_limits),
    #                 delimiter=",",
    #                 header="upper,upper_activation,lower,lower_activation",
    #                 comments='')


    #     rospy.loginfo(f"Saved error norm log to {self.caller}_error_log.csv")
    def save_error_log(self, caller="tp"):
        if self.tasks_log is None:
            rospy.logwarn("No task log data to save.")
            return

        # Ensure the error_log directory exists
        log_dir = "error_logs"
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        # Flatten nested arrays to scalars
        clean_logs = []
        for log in self.tasks_log:
            cleaned = [float(np.array(x).item()) if isinstance(x, (list, np.ndarray)) else float(x) for x in log]
            clean_logs.append(cleaned)

        max_len = max(len(log) for log in clean_logs)
        padded_logs = [log + [0.0] * (max_len - len(log)) for log in clean_logs]
        tasks_array = np.array(padded_logs).T 
        header = ",".join(self.task_names)

        error_log_path = os.path.join(log_dir, f"{caller}_error_log.csv")
        np.savetxt(
            error_log_path,
            tasks_array,
            delimiter=",",
            header=header,
            comments=''
        )

        if self.task_limits is not None:
            limits_log_path = os.path.join(log_dir, f"{caller}_task_limits.csv")
            np.savetxt(
                limits_log_path,
                np.array(self.task_limits),
                delimiter=",",
                header="upper,upper_activation,lower,lower_activation",
                comments=''
            )

        rospy.loginfo(f"Saved error norm log to {error_log_path}")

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

    # def save_error_log(self):
    #     rospack = rospkg.RosPack()
    #     pkg_path = rospack.get_path("intervention_project")
    #     save_path = f"{pkg_path}/error_log.csv"
    #     tasks_array = np.array(self.tasks_log).T
    #     np.savetxt(save_path, tasks_array, delimiter=",")
    #     rospy.loginfo(f"Saved error norm log to {save_path}")
        
    def joint_state_callback(self, data):
        rospy.loginfo_throttle(1.0, f"[TP] Joint state received: {data.position}")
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
                J_DLS = W_DLS(J_bar, self.damping,self.weights)
                J_pinv = np.linalg.pinv(J_bar)
                dq += J_DLS @ (err - J @ dq)
                P -= J_pinv @ J_bar

        dq *= 0.2 

        ######
        if self.tasks_log is None:
            self.tasks_log = [[] for _ in range(len(tasks))]
            self.task_names = [task.name for task in tasks]
        
        #####
        if self.task_limits is None:
            self.task_limits = []
            for task in tasks:
                if isinstance(task, JointLimits):
                    self.task_limits.append(task.activation.tolist())  # [0.5, 0.05, -0.5, 0.05]
                # else:
                #     self.task_limits.append([None, None, None, None])

        for i, task in enumerate(tasks):
            if isinstance(task, JointLimits):
                if len(task.debug_log) > 0:
                    val = task.debug_log[-1][0]  # log the joint position
                    self.tasks_log[i].append(val)
                else:
                    self.tasks_log[i].append(0.0)
            else:
                if len(task.error_norm) > 0:
                    val = task.error_norm[-1]
                    if isinstance(val, (list, np.ndarray)):
                        val = float(np.linalg.norm(val))  # make scalar
                    self.tasks_log[i].append(val)
                else:
                    self.tasks_log[i].append(0.0)
        
        ###for rosbag
        # err_msg = Float64MultiArray()
        # err_msg.data = [float(np.linalg.norm(task.getError())) if not isinstance(task, JointLimits) else task.debug_log[-1][0] for task in self.tasks]
        # self.error_pub.publish(err_msg)

        msg_values = []
        for task in self.tasks:
            if isinstance(task, JointLimits):
                val = task.debug_log[-1][0] if task.debug_log else 0.0
            else:
                err = task.getError()
                val = float(np.linalg.norm(err)) if err is not None else 0.0
            msg_values.append(val)

        err_msg = Float64MultiArray(data=msg_values)
        self.error_pub.publish(err_msg)

        dq_msg = Float64MultiArray()
        dq_msg.data = dq.flatten().tolist()
        self.dq_pub.publish(dq_msg)
        rospy.loginfo_throttle(2.0, f"[TP] Publishing dq: {dq_msg.data}")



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
        self.run_control_loop()

    def run_control_loop(self):
        if rospy.is_shutdown():
            
            return
        current_goal = self.goals[self.goal_idx].reshape(3, 1)

        # Update the task's goal dynamically
        for task in self.tasks:
            if isinstance(task, Position3D):
                task.sigma_d = current_goal

        now = rospy.Time.now()
        dt = (now - self.last_time).to_sec()
        self.last_time = now

        self.robot.update_joints(self.q,self.state)
        dq = self.solve_task_priority(self.tasks)

        
        # self.robot.update(dq, dt, self.state)  # now uses real dt
        # self.q = self.robot.q
        for task in self.tasks:
            task.update(self.robot)

        T = self.robot.getEETransform()
        goal = current_goal.flatten() 
        T_flat = T.flatten()
        msg = Float64MultiArray(data=np.concatenate((goal, T_flat)).tolist())

        # for ee position
        ee_pose = PoseStamped()
        ee_pose.header.stamp = rospy.Time.now()
        ee_pose.header.frame_id = 'world_ned'

        ee_pose.pose.position.x = T[0, 3]
        ee_pose.pose.position.y = T[1, 3]
        ee_pose.pose.position.z = T[2, 3]

        rot = R.from_matrix(T[:3, :3])
        quat = rot.as_quat()

        ee_pose.pose.orientation.x = quat[0]
        ee_pose.pose.orientation.y = quat[1]
        ee_pose.pose.orientation.z = quat[2]
        ee_pose.pose.orientation.w = quat[3]

        self.pose_EE_pub.publish(ee_pose)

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

        error = self.tasks[-1].getError()
        # print(error)
        err_norm = np.linalg.norm(error)

        ### error log ###
        self.error_log.append(err_norm)
 
        # if err_norm < 0.01:
        #     self.wait_counter += 1
        #     if self.wait_counter > self.goal_wait_steps:
        #         self.goal_idx = (self.goal_idx + 1) % len(self.goals)
        #         self.wait_counter = 0
                
        # else:
        #     self.wait_counter = 0

        elapsed_time = rospy.Time.now() - self.goal_start_time
        if elapsed_time > self.goal_duration:
            self.goal_idx = (self.goal_idx + 1) % len(self.goals)
            self.goal_start_time = rospy.Time.now()

        # msg = Float64MultiArray()
        # msg.data = dq.flatten().tolist()
        # self.vel_pub.publish(msg)
        self.send_velocity(dq)
    
    def run_control_step(self):
        """Execute a single step of the task-priority control behavior."""
        now = rospy.Time.now()
        dt = (now - self.last_time).to_sec()
        self.last_time = now

        if self.q is None:
            rospy.logwarn("Waiting for joint state...")
            return np.zeros((self.robot.getDOF(), 1)), np.inf


        flat_q = self.q.flatten()

        if flat_q.shape[0] != 4:
            rospy.logwarn(f"[TaskPriority] Cleaning q: expected 4, got {flat_q.shape[0]}")
            self.q = flat_q[:4].reshape(4, 1)


        self.robot.update_joints(self.q,self.state)
        dq = self.solve_task_priority(self.tasks)

        for task in self.tasks:
            task.update(self.robot)

        T = self.robot.getEETransform()
        goal = np.array(self.goals).flatten() 
        T_flat = T.flatten()
        msg = Float64MultiArray(data=np.concatenate((goal, T_flat)).tolist())

        #for EE Position
        ee_pose = PoseStamped()
        ee_pose.header.stamp = rospy.Time.now()
        ee_pose.header.frame_id = 'world_ned'

        ee_pose.pose.position.x = T[0, 3]
        ee_pose.pose.position.y = T[1, 3]
        ee_pose.pose.position.z = T[2, 3]

        rot = R.from_matrix(T[:3, :3])
        quat = rot.as_quat()

        ee_pose.pose.orientation.x = quat[0]
        ee_pose.pose.orientation.y = quat[1]
        ee_pose.pose.orientation.z = quat[2]
        ee_pose.pose.orientation.w = quat[3]

        self.pose_EE_pub.publish(ee_pose)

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
        error = self.tasks[-1].getError()
        # print(error)
        err_norm = np.linalg.norm(error)
        rospy.logwarn(f"error:{err_norm}")

        ### error log ###
        self.error_log.append(err_norm)
 
        return dq,err_norm 

def main():
    rospy.init_node('task_priority_node', anonymous=True)
    goals = [np.array([0.3272562135696976, -0.002613269784558674, -0.282578729362354]),
            np.array([0.2267455111029498, 0.015836483246103858, -0.3822840067648479]),
            np.array([-0.2267455111029498, -0.015836483246103858, -0.3822840067648479]),
            np.array([-0.4267455111029498, -1.015836483246103858, 0.3822840067648479])
        ]
    
    robot = MobileManipulator()
    # Dummy tasks (replace with real ones)
    tasks = [
        JointLimits("Joint 1 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.0, 0.05]), 0),
        JointLimits("Joint 2 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.0, 0.05]), 1),
        JointLimits("Joint 3 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.0, 0.05]), 2),
        JointLimits("Joint 4 limit", np.array([[0.0]]), np.array([0.5, 0.05, -0.0, 0.05]), 3),
        Position3D("EE Position", goals[0].reshape(3, 1), robot, link=6),  # Ensure robot gets assigned later
            ]

    # TaskPriority(robot=robot, goals=goals, tasks=tasks, tolerance=0.01)

    #test
    TaskPriority(robot=robot, goals=goals, tasks=tasks, tolerance=0.01, weight=[100000000.0, 100000000.0, 1.0, 1.0, 1.0, 1.0],caller="tp", use_timer=True)
 
    rospy.spin()
    # rospy.Timer(rospy.Duration(0.05), controller.control_loop) 
     
if __name__ == '__main__':
        
    try:
        main()
    except rospy.ROSInterruptException:
        pass