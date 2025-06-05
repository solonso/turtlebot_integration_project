import numpy as np
from tasks import Task
import rospy
import csv
from pathlib import Path

# Define ANSI color codes for terminal output
YELLOW = '\033[93m'
RED = '\033[91m'
GREEN = '\033[92m'
RESET = '\033[0m'

log_path = Path("/home/mfa/catkin_ws/src/intervention_project/joint_print_log.csv")
if not log_path.exists():
    with open(log_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["joint", "event", "position", "threshold", "activation"])


'''
    Subclass of Task, representing the 3D position task.
'''
class Position3D(Task):
   
    def __init__(self, name, desired, robot, link):
        super().__init__(name, desired.reshape(3, 1))  # Ensure shape
        self.num_joints = robot.getDOF()
        self.J = np.zeros((3, self.num_joints))
        self.err = np.zeros((3, 1))
        self.link = link
        self.error_norm = []
        self.active = True

    def update(self, robot):
        self.J = robot.getLinkJacobian(self.link)[0:3]
        T = robot.getLinkTransformation()[0:3]
        sigma = T[:3, 3].reshape(3, 1)
        rospy.logwarn(f"current:{sigma}")
        rospy.logwarn(f"desired:{self.getDesired()}")
        self.err = self.getDesired().reshape(3,1) - sigma.reshape(3,1)
        self.error_norm.append(np.linalg.norm(self.err))


class Orientation3D(Task):
    def __init__(self, name, desired, robot, link):  # with link index
        """
        Initialize the Orientation3D task.

        Args:
        name (str): Title of the task.
        desired (numpy.ndarray): Desired orientation.
        link (int): The link number.
        """
        super().__init__(name, desired)
        self.num_joints = robot.getDOF()  # number of joints
        self.J = np.zeros((1, self.num_joints))  # initialize Jacobian
        self.link = link  # store selected link index
        self.err = np.array([0]) # initialize error
        self.active = True  # task is active

    def update(self, robot):  
        self.J = robot.getLinkJacobian(self.link)[-1, :].reshape(1, self.num_joints)  # update Jacobian
        angle = np.arctan2(robot.getLinkTransformation()[1, 0], robot.getLinkTransformation()[0, 0])  # compute orientation
        self.err = self.getDesired() - angle  # compute orientation error
        self.error_norm.append(np.linalg.norm(self.err))  # store error norm


class Configuration3D(Task):
    def __init__(self, name, desired, robot, link):  # with link index
        super().__init__(name, desired)
        self.num_joints = robot.getDOF()  # number of joints
        self.J = np.zeros((len(desired), self.num_joints))  # initialize Jacobian
        self.link = link  # store selected link index
        self.err = np.zeros((len(desired),1))  # initialize error
        self.active = True  # task is active
    
    def update(self, robot):
        self.J[:len(self.sigma_d)-1, :] = robot.getLinkJacobian(self.link)[:len(self.sigma_d)-1, :]
        self.J[-1, :] = robot.getLinkJacobian(self.link)[-1, :].reshape(1, self.num_joints)  # Update orientation Jacobian
        position = robot.getLinkTransformation()[:3, -1].reshape(3,1)
        orientation = np.arctan2(robot.getLinkTransformation()[1, 0],
                                robot.getLinkTransformation()[0, 0])
        sigma = np.vstack([position, [[orientation]]])
        self.err = self.getDesired() - sigma
        self.error_norm.append(np.linalg.norm(self.err))

class JointPosition(Task):
    def __init__(self, name, desired, robot, joint=0):  # default joint is 0
        super().__init__(name, desired)
        self.joint = joint  # selected joint index
        self.num_joints = robot.getDOF()  # number of joints
        self.J = np.zeros((1, self.num_joints))  # initialize jacobian
        self.err = np.zeros((1, 1))  # initialize error
        self.active = True  # task is active

    def update(self, robot):
        # self.J = np.zeros((1, robot.getDOF()))  # reset jacobian
        # self.J[0, self.joint] = 1  # activate jacobian for selected joint
        joint_offset = 2  # if base is [0,1] and arm starts at index 2
        self.J = np.zeros((1, robot.getDOF()))
        self.J[0, joint_offset + self.joint] = 1  # activate jacobian for selected joint

class BasePosition(Task):
    def __init__(self, name, desired, robot, link):
        super().__init__(name, desired)
        self.num_joints = robot.getDOF()  # number of joints
        self.link = link  # store selected link index
        self.J = np.zeros((2, self.link))  # initialize jacobian
        self.err = np.zeros((2, 1))  # initialize error
        self.active = True  # task is active

    def update(self, robot):
        self.J[0:2, :] = robot.getLinkJacobian(self.link)[0:2, :]  # update jacobian
        sigma = robot.getLinkTransformation()[0:2, -1].reshape(2, 1)  # get base position
        self.err = self.getDesired() - sigma  # compute base error
        self.error_norm.append(np.linalg.norm(self.err))  # store error norm

class BaseOrientation(Task):
    def __init__(self, name, desired, robot, link):
        super().__init__(name, desired)
        self.num_joints = robot.getDOF()  # number of joints
        self.link = link  # store selected link index
        self.J = np.zeros((1, self.link))  # initialize jacobian
        self.err = np.zeros((1, 1))  # initialize error
        self.active = True  # task is active

    def update(self, robot):
        self.J = robot.getLinkJacobian(self.link)[-1].reshape(1, self.num_joints) # update jacobian
        angle = np.arctan2(robot.getLinkTransformation()[1, 0], robot.getLinkTransformation()[0, 0])  # compute orientation
        sigma = np.array([[angle]])  # get base orientation
        self.err = self.getDesired() - sigma  # compute base error
        self.error_norm.append(np.linalg.norm(self.err))  # store error norm


class JointLimits(Task):
    def __init__(self, name, desired, activation, joint):
        super().__init__(name, desired)
        self.activation = activation
        self.joint = joint
        self.J = np.zeros((1, 6))  # assuming 4-DOF
        self.err = np.zeros((1, 1))
        self.a = 0  # 0: inactive, 1: lower active, -1: upper active
        self.active = False
        self.error_norm = []
        self.debug_log = []

    def isActive(self):
        return self.active

    def log_event(self, event, position, threshold, activation):
        with open("/home/mfa/catkin_ws/src/intervention_project/joint_print_log.csv", mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([self.joint, event, f"{position:.4f}", f"{threshold:.4f}" if threshold is not None else "", activation])

    def update(self, robot):
        orientation = robot.getJointPos(self.joint).reshape(1, 1)
        upper, upper_margin, lower, lower_margin = self.activation

        upper_thresh = upper - upper_margin
        lower_thresh = lower + lower_margin

        joint_offset = 2  # if base is [0,1] and arm starts at index 2
        self.J = np.zeros((1, robot.getDOF()))
        self.J[0, joint_offset + self.joint] = 1  # activate jacobian for selected joint

        self.error_norm.append(orientation)
        self.debug_log.append([orientation.item(), self.a])

        pos = orientation.item()

        # Deactivation
        if self.a == 1 and pos >= lower_thresh:
            msg = f"[Joint {self.joint}] DEACTIVATE LOWER at {pos:.4f}, threshold = {lower_thresh:.4f}"
            rospy.loginfo(f"{YELLOW}{msg}{RESET}")
            self.log_event("DEACTIVATE_LOWER", pos, lower_thresh, self.a)
            self.a = 0
            self.active = False
            self.err[0, 0] = 0.0

        elif self.a == -1 and pos <= upper_thresh:
            msg = f"[Joint {self.joint}] DEACTIVATE UPPER at {pos:.4f}, threshold = {upper_thresh:.4f}"
            rospy.loginfo(f"{YELLOW}{msg}{RESET}")
            self.log_event("DEACTIVATE_UPPER", pos, upper_thresh, self.a)
            self.a = 0
            self.active = False
            self.err[0, 0] = 0.0

        # Activation
        elif self.a == 0 and pos <= lower_thresh:
            msg = f"[Joint {self.joint}] ACTIVATE LOWER at {pos:.4f}, threshold = {lower_thresh:.4f}"
            rospy.loginfo(f"{RED}{msg}{RESET}")
            self.log_event("ACTIVATE_LOWER", pos, lower_thresh, self.a)
            self.a = 1
            self.active = True
            self.err[0, 0] = 1.0

        elif self.a == 0 and pos >= upper_thresh:
            msg = f"[Joint {self.joint}] ACTIVATE UPPER at {pos:.4f}, threshold = {upper_thresh:.4f}"
            rospy.loginfo(f"{RED}{msg}{RESET}")
            self.log_event("ACTIVATE_UPPER", pos, upper_thresh, self.a)
            self.a = -1
            self.active = True
            self.err[0, 0] = -1.0

        # Always show state
        msg = f"[Joint {self.joint}] Position = {pos:.4f}, Activation = {self.a}"
        rospy.loginfo(f"{GREEN}{msg}{RESET}")
        self.log_event("POSITION", pos, None, self.a)