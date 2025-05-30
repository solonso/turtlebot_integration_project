import rospy
import tf
import math 
import numpy as np
from geometry_msgs.msg import Pose,PoseStamped
from nav_msgs.msg import Path
import py_trees
from nav_msgs.msg import Odometry
# from online_planning_conti import compute_path
# from online_planning_conti import StateValidityChecker
from scripts.turtlebot_online_path_planning_node import OnlinePlanner
import math
import tf
from tf.transformations import quaternion_from_euler, unit_vector
from geometry_msgs.msg import PoseStamped

# Behavior for planning path
class PlanPath(py_trees.behaviour.Behaviour):
    
    def __init__(self, name,blackboard):
        super(PlanPath, self).__init__(name)
        
        #, [2.4, 3.15],[0.7, 2.5], 1st three goals are pickup places, last one is droping place
        self.blackboard = blackboard
        self.goal=PoseStamped()
        # planner class object
        self.odom_sub = rospy.Subscriber('/turtlebot/kobuki/odom_ground_truth', Odometry, self.odom_callback)
        self.current_pos = None

        ####
        self.failed_goal     = None   # last goal that failed
        self.failed_attempts = 0
        self.max_attempts    = 3      # k – tweak as you like
        ####

        
        self.planner=Planner(self.blackboard,robo_radius=0.19)

        self.waypoints=[]
        
        ###################Uncomment following FOR DEBUGING##########################
        # rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.get_goal)
    ###################Uncomment following FOR DEBUGING##########################
    # def get_goal(self, goal):
    #     # if self.svc.there_is_map:
    #         # Store goal (x, y) as a numpy array
    #     self.goal = [goal.pose.position.x, goal.pose.position.y]
    #     print("Received new goal:", self.goal)
    #########################################################
    def handle_check_path(self, req):
        """Service callback to check if a path exists between two points"""
        rospy.loginfo(f"Checking path from {req.start} to {req.goal}")

        # Temporarily override planner's current pose and goal 
        respoonse = self.planner.online_planner.svc.check_path(req) 
        
        return respoonse

    def odom_callback(self, data: Odometry):
        self.current_pos = [data.pose.pose.position.x, data.pose.pose.position.y]

    def setup(self):
        self.logger.debug("  %s [PlanPath::setup()]" % self.name)
        self.pathPub=rospy.Publisher("/turtlebot/planned_path",Path,queue_size=1,latch=True)

    def initialise(self):
        self.logger.debug("  %s [PlanPath::initialise()]" % self.name)
        self.planner=Planner(self.blackboard,robo_radius=0.20)
        self.planner.waypoints=self.waypoints

    def update(self):
        # try:
            self.logger.debug("  {}: computing path".format(self.name))
            self.planner.current_pose = self.current_pos

            ###################Comment following FOR DEBUGING##########################
            if(len(self.blackboard.goals)==0):
                return py_trees.common.Status.FAILURE
             
            path:Path=self.planner.plan(self.blackboard.goals[0])
            ###########################################################################
            ###################Comment following FOR DEBUGING##########################
            # path:Path=self.planner.plan([self.goal[0],self.goal[1]])
            ###########################################################################
            
            if len(path.poses) != 0:
                self.pathPub.publish(path)

                self.failed_goal     = None
                self.failed_attempts = 0

                return py_trees.common.Status.SUCCESS
            else:
                self.logger.debug("  {}: Path not found".format(self.name))
                return py_trees.common.Status.FAILURE
        # except Exception as e:
        #     # self.logger.debug("  {}: Error, path not computed".format(self.name))
        #     # return py_trees.common.Status.FAILURE
        #     self.logger.debug("  {}: planner threw {}".format(self.name, e))

        #     # ---- path‑planning failed ---------------------------------
        #     goals = self.blackboard.get("goals")      # fetch from blackboard
        #     goal  = goals[0] if goals else None

        #     if goal == self.failed_goal:
        #         self.failed_attempts += 1
        #     else:
        #         self.failed_goal     = goal
        #         self.failed_attempts = 1

        #     rospy.logwarn(f"[PlanPath] Could not reach {goal}. "
        #                 f"attempt {self.failed_attempts}/{self.max_attempts}")

        #     # drop the goal so FindNBV will choose a new one
        #     self.blackboard.set("goals", [])

        #     if self.failed_attempts >= self.max_attempts:
        #         return py_trees.common.Status.FAILURE     # bubble up – decorator will end
        #     else:
        #         return py_trees.common.Status.RUNNING     # ask for a fresh NBV


    def terminate(self, new_status):
        self.logger.debug(
            "  %s [PlanPath::terminate().terminate()][%s->%s]"
            % (self.name, self.status, new_status)
        )


# simple planner class, replace with your RRT path planner
class Planner:
    def __init__(self,blackboard,robo_radius):
        # initialize planner params
        self.path=Path()
        self.robo_radius =robo_radius
        self.path.header.frame_id="odom"
        self.blackboard=blackboard
        self.waypoints=[] 
        self.current_pos = None 
        self.online_planner = OnlinePlanner(gridmap_topic='/projected_map',odom_topic='/turtlebot/kobuki/odom_ground_truth', cmd_vel_topic='/turtlebot/kobuki/commands/velocity', dominion=np.array([-10.0, 10.0, -10.0, 10.0]), robo_radius=self.robo_radius)
        self.odom_sub = rospy.Subscriber('/turtlebot/kobuki/odom_ground_truth', Odometry, self.odom_callback)
        # self.move_goal_sub = rospy.Subscriber("/move_base_simple/goal", PoseStamped, self.get_goal) 
        
    def odom_callback(self, data: Odometry):
        _, _, yaw = tf.transformations.euler_from_quaternion([data.pose.pose.orientation.x, 
                                                              data.pose.pose.orientation.y,
                                                              data.pose.pose.orientation.z,
                                                              data.pose.pose.orientation.w])
        self.current_pos = [data.pose.pose.position.x, data.pose.pose.position.y,yaw]
    
    def get_goal(self, goal):
        # if self.svc.there_is_map:
            # Store goal (x, y) as a numpy array
        self.goal = [goal.pose.position.x, goal.pose.position.y]
        print("Received new goal:", self.goal)
    
    def plan(self, goal: PoseStamped):
        # self.online_planner.current_pose = self.current_pos
        # # self.online_planner.goal = [2,3]  # Replace with actual goal if needed
        # self.waypoints = self.online_planner.plan()
        # self.online_planner.current_pose = self.current_pos
        ##################Comment following FOR DEBUGGING############################
        if len(self.blackboard.goals[0])>0:
            self.online_planner.goal = self.blackboard.get("goals")[0]
        else:
            return self.current_pos
        #     # if goal:
        ##############################################################################
        #########################Uncomment following FOR DEBUGGING####################
        # self.online_planner.goal  = goal
        ##############################################################################
        self.online_planner.current_pose = self.current_pos
        self.waypoints = self.online_planner.plan()
        ####
        self.waypoints = [pt[:2] for pt in self.waypoints]  # drop heading
        #####
        if len(self.waypoints)==0:
            self.path.poses.clear()
            return self.path
        # Clear the previous path before adding new waypoints
        self.path.poses.clear()

        for wp in self.waypoints:
            poseS = PoseStamped()
            poseS.header.frame_id="world_ned"
            poseS.pose.position.x = wp[0]
            poseS.pose.position.y = wp[1]
            poseS.pose.orientation.w  = 1
            
            self.path.poses.append(poseS)
            
        return self.path
        

class CheckGoals(py_trees.behaviour.Behaviour):
    def __init__(self, name):
        super(CheckGoals, self).__init__(name)
        self.blackboard = self.attach_blackboard_client(name=self.name)
        self.blackboard.register_key("goals", access=py_trees.common.Access.WRITE)
        

    def update(self):
        # Retrieve the goals from the blackboard
        goals = self.blackboard.get("goals")
        
        # Check if there are no goals
        # if not goals or len(goals)%2!=0:
        #     # If there are no goals, return SUCCESS
        #     self.logger.info("Not enough Goal points, Returning SUCCESS.")
        #     return py_trees.common.Status.SUCCESS
        goals = self.blackboard.get("goals")
        if not goals:
            self.logger.info("No goal yet → RUNNING")
            return py_trees.common.Status.RUNNING

        else:
            # If there are still goals, return RUNNING or FAILURE based on your logic
            self.logger.info(f"There are {len(goals)} goals left.")
            return py_trees.common.Status.FAILURE