#!/usr/bin/python3
import numpy as np
import rospy
import tf

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA 
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import PoseStamped 
from planners.online_planning_conti import StateValidityChecker, compute_path
 

class OnlinePlanner:

    # OnlinePlanner Constructor
    def __init__(self, gridmap_topic, odom_topic, cmd_vel_topic, dominion, robo_radius):

        # ATTRIBUTES
        # List of points which define the plan. None if there is no plan
        self.path = []
        # State Validity Checker object                                                 
        self.svc = StateValidityChecker(distance=robo_radius,is_unknown_valid=True)
        # Current robot SE2 pose [x, y, yaw], None if unknown            
        self.current_pose = None
        # Goal where the robot has to move, None if it is not set                                                                   
        self.goal = None
        # Last time a map was received (to avoid map update too often)                                                
        self.last_map_time = rospy.Time.now()
        # Dominion [min_x_y, max_x_y] in which the path planner will sample configurations                           
        self.dominion = dominion                                        

        # CONTROLLER PARAMETERS
        # Proportional linear velocity controller gain
        self.Kv = 2
        # Proportional angular velocity controller gain                   
        self.Kw = 3
        # Maximum linear velocity control action                   
        self.v_max = 0.15
        # Maximum angular velocity control action               
        self.w_max = 0.3            

        # PUBLISHERS
        # Publisher for sending velocity commands to the robot
        self.cmd_pub = rospy.Publisher(cmd_vel_topic, Twist, queue_size=1) # Publisher to cmd_vel_topic
        # Publisher for visualizing the path with rviz
        self.marker_pub = rospy.Publisher('/path_marker', Marker, queue_size=1)
        # SUBSCRIBERS
        self.gridmap_sub = rospy.Subscriber(gridmap_topic, OccupancyGrid, self.get_gridmap) # Subscriber to gridmap_topic from Octomap Server  
        self.odom_sub = rospy.Subscriber(odom_topic, Odometry, self.get_odom) # Subscriber to odom_topic  
        self.move_goal_sub = rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.get_goal) # Subscriber to /move_base_simple/goal published by rviz    
         
        # TIMERS
        # Timer for velocity controller
        # rospy.Timer(rospy.Duration(0.1), self.controller)
    
    # Odometry callback: Gets current robot pose and stores it into self.current_pose
    def get_odom(self, odom):
        _, _, yaw = tf.transformations.euler_from_quaternion([odom.pose.pose.orientation.x, 
                                                              odom.pose.pose.orientation.y,
                                                              odom.pose.pose.orientation.z,
                                                              odom.pose.pose.orientation.w])

        # Store current position (x, y, yaw) as a np.array in self.current_pose var.
        self.current_pose = np.array([(odom.pose.pose.position.x), 
                                      (odom.pose.pose.position.y), 
                                      yaw])
        # print("New pose received: ", self.current_pose )

    def get_gridmap(self, gridmap):
        # Avoid updating the map too frequently (change '1' if necessary)
        if (gridmap.header.stamp - self.last_map_time).to_sec() > 1:            
            self.last_map_time = gridmap.header.stamp

            # Update the State Validity Checker
            env = np.array(gridmap.data).reshape(gridmap.info.height, gridmap.info.width).T
            origin = [gridmap.info.origin.position.x, gridmap.info.origin.position.y]
            self.svc.set(env, gridmap.info.resolution, origin)

            # If the robot is following a path, check if it is still valid
            if self.path is not None and len(self.path) > 0:

                # Create total_path by adding the current position to the rest of waypoints
                total_path = [self.current_pose[0:2]] + self.path

                # Check total_path validity. If total_path is not valid, replan
                # if not self.svc.check_path(total_path):
                #     rospy.loginfo("Current path is not valid")
                # else:
                #     rospy.loginfo("Current path is valid")
 
    def get_goal(self, goal):
        if self.svc.there_is_map:
            # Store goal (x, y) as a numpy array
            self.goal = np.array([goal.pose.position.x, goal.pose.position.y])
            print("Received new goal:", self.goal)

            # Check if the goal is valid before planning
            if self.svc.is_valid(self.goal):
                self.plan()  # Plan a new path to self.goal
            else:
                print("Goal is not valid")

    # Solve plan from current position to self.goal. 
    def plan(self):
        # Invalidate any previous path
        self.path = []

        # Wait until odometry is available
        wait_attempts = 0
        while self.current_pose is None and wait_attempts < 50:
            rospy.logwarn("Planner waiting for odometry...")
            rospy.sleep(0.1)
            wait_attempts += 1

        if self.current_pose is None:
            rospy.logerr("Planner could not get odometry. Skipping this planning attempt.")
            return []

        # Wait until goal is available
        wait_attempts = 0
        while self.goal is None and wait_attempts < 50:
            rospy.logwarn("Planner waiting for goal...")
            rospy.sleep(0.1)
            wait_attempts += 1

        if self.goal is None:
            rospy.logerr("Planner could not get a goal. Skipping this planning attempt.")
            return []

        # Wait until map is available
        wait_attempts = 0
        while not self.svc.there_is_map and wait_attempts < 50:
            rospy.logwarn("Planner waiting for occupancy grid map...")
            rospy.sleep(0.1)
            wait_attempts += 1

        if not self.svc.there_is_map:
            rospy.logerr("Planner did not receive a map. Skipping this planning attempt.")
            return []

        rospy.loginfo("Planner: all required data received. Starting path computation.")
        current = self.current_pose[0:2]
        computed_path = compute_path(
            start_p=current,
            goal_p=self.goal,
            state_validity_checker=self.svc,
            dominion=self.dominion,
            max_iterations=1000
        )

        if computed_path:
            self.svc.is_unknown_valid = False
            self.path = [p[:2] for p in computed_path]
            rospy.loginfo("Planner: path found.")
            return self.path
        else:
            rospy.logwarn("Planner: no path found.")
            return []
       
        
    def quick_check(self, start, goal, max_iter=150):
        if not self.svc.there_is_map:
            return False
        try:
            path = compute_path(start_p=start,
                            goal_p=goal,
                            state_validity_checker=self.svc,
                            dominion=self.dominion,
                            max_iterations=max_iter)
            return len(path) > 0
        except ValueError:
            return False

    # This method is called every 0.1s. It computes the velocity comands in order to reach the 
    # next waypoint in the path. It also sends zero velocity commands if there is no active path.

    # def controller(self, event):
    #     v = 0
    #     w = 0
    #     if len(self.path) > 0:

    #         # TODO: If current waypoint is reached with some tolerance (0.1) move to the next waypoint.
    #         if np.linalg.norm(self.path[0] - self.current_pose[0:2]) < 0.1:  

    #             del self.path[0]

    #             # If it was the last waypoint in the path show a message indicating it   
    #             if len(self.path) == 0:
    #                 self.goal = None
    #                 print("Final position reached!")
                    
    #         else: # TODO: Compute velocities using controller function in utils_lib (online_planning)
    #             v,w = move_to_point(self.current_pose, self.path[0], self.Kv, self.Kw)
    #     else:
    #         pass
    #     # # Publish velocity commands
    #     self.__send_commnd__(v, w)

    # # PUBLISHER HELPERS
    # # Transform linear and angular velocity (v, w) into a Twist message and publish it
    # def __send_commnd__(self, v, w):
    #     cmd = Twist()
    #     cmd.linear.x = np.clip(v, -self.v_max, self.v_max)
    #     cmd.linear.y = 0
    #     cmd.linear.z = 0
    #     cmd.angular.x = 0
    #     cmd.angular.y = 0
    #     cmd.angular.z = -np.clip(w, -self.w_max, self.w_max)
    #     self.cmd_pub.publish(cmd)

    # Publish a path as a series of line markers
    # def publish_path(self):
    #     if len(self.path) > 1:
    #         print("Publish path!")
    #         m = Marker()
    #         m.header.frame_id = 'world_ned'
    #         m.header.stamp = rospy.Time.now()
    #         m.id = 0
    #         m.type = Marker.LINE_STRIP
    #         m.ns = 'path'
    #         m.action = Marker.DELETE
    #         m.lifetime = rospy.Duration(0)
    #         self.marker_pub.publish(m)

    #         m.action = Marker.ADD
    #         m.scale.x = 0.1
    #         m.scale.y = 0.0
    #         m.scale.z = 0.0
            
    #         m.pose.orientation.x = 0
    #         m.pose.orientation.y = 0
    #         m.pose.orientation.z = 0
    #         m.pose.orientation.w = 1
            
    #         color_red = ColorRGBA()
    #         color_red.r = 1
    #         color_red.g = 0
    #         color_red.b = 0
    #         color_red.a = 1
    #         color_blue = ColorRGBA()
    #         color_blue.r = 0
    #         color_blue.g = 0
    #         color_blue.b = 1
    #         color_blue.a = 1

    #         p = Point()
    #         p.x = self.current_pose[0]
    #         p.y = self.current_pose[1]
    #         p.z = 0.0
    #         m.points.append(p)
    #         m.colors.append(color_blue)
            
    #         for n in self.path:
    #             p = Point()
    #             p.x = n[0]
    #             p.y = n[1]
    #             p.z = 0.0
    #             m.points.append(p)
    #             m.colors.append(color_red)
            
    #         self.marker_pub.publish(m)
            
            
# MAIN FUNCTION
if __name__ == '__main__':
    rospy.init_node('turtlebot_online_path_planning_node')   
    node = OnlinePlanner('/projected_map', '/turtlebot/odom_ground_truth', '/turtlebot/kobuki/commands/velocity', np.array([-10.0, 10.0, -10.0, 10.0]), 0.2)
    # Run forever
    rospy.spin()
