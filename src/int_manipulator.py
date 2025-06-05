import math
import numpy as np
from scipy.spatial.transform import Rotation as R
from geometry_msgs.msg import PoseStamped
from common import *
# from ..task_1.geometric.swift_kinematics import *

class Manipulator:
    def __init__(self, theta=0.0, theta2=0.0, theta3=0.0, theta4=0.0):
        self.theta = theta
        self.theta2 = theta2
        self.theta3 = theta3
        self.theta4 = theta4
        self.q = np.array([[theta], [theta2], [theta3], [theta4]], dtype=np.float64)
        

        # Robot-specific constants
        self.a1 = 0.0132
        self.a2 = 0.1588
        self.a3 = 0.056
        self.a13 = self.a1 + self.a3
        self.d1 = 0.108
        self.d2 = 0.142
        self.d3 = 0.0722
        self.tool_drop = 0.0385
        # self.tool_drop = 0.0

        # Revolute joints: All four joints are revolute
        self.revolute = [True, True, True, True]

        # self.update(0.0, 0.0)

    def kinematics(self):
        theta, theta2, theta3, theta4 = self.theta, self.theta2, self.theta3, self.theta4
        a2, d2, a13, tool_drop = self.a2, self.d2, self.a13, self.tool_drop

        d = a13 - d2 * np.sin(theta2) + a2 * np.cos(theta3)
        x = d * np.cos(theta)
        y = d * np.sin(theta)
        z = self.d3-self.d1-self.d2*np.cos(theta2)-self.a2*np.sin(theta3)#-(tool_drop + d2 * np.cos(theta2) + a2 * np.sin(theta3))
        yaw = theta + theta4
        cy, sy = np.cos(yaw), np.sin(yaw)

        T = np.array([        # Final transform from base to end-effector
            [cy, -sy, 0, x],
            [sy,  cy, 0, y],
            [ 0,   0, 1, z],
            [ 0,   0, 0, 1]
        ])
        return T

    def Jacobian(self):
        a2, d2, a13 = self.a2, self.d2, self.a13
        theta, theta2, theta3 = self.theta, self.theta2, self.theta3

        cos1, sin1 = np.cos(theta), np.sin(theta)
        cos2, sin2 = np.cos(theta2), np.sin(theta2)
        cos3, sin3 = np.cos(theta3), np.sin(theta3)
        d = a13 - d2 * sin2 + a2 * cos3

        Jv = np.array([
            [-sin1 * d, -d2 * cos1 * cos2,  -a2 * sin3 * cos1, 0],
            [ cos1 * d, -d2 * sin1 * cos2, -a2 * sin3 * sin1, 0],
            [           0,  d2 * sin2       , -a2 * cos3      , 0]
        ])
        Jw = np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 1]
        ])
        return np.vstack((Jv, Jw))

    def update_joints(self, q):
        self.q = q
        self.theta, self.theta2, self.theta3, self.theta4 = q.flatten()
        self.transforms = self.kinematics()

    def kinematics_chain(self):
        """Compute the transformation chain based on joint angles."""
        theta, theta2, theta3, theta4 = self.theta, self.theta2, self.theta3, self.theta4

        
        base_to_link = np.array([
            [np.cos(0), -np.sin(0), 0, 0],
            [np.sin(0), np.cos(0), 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

        # Joint transforms
        T1 = (rotation_z(theta) 
              @ transX(self.a1) 
              @ rotation_x(-math.pi/2) 
              @ transY(self.d1))

        T2 = (transX(-self.d2 * np.sin(theta2)) 
              @ transY(self.d2 * np.cos(theta2)))

        T3 = (transX(self.a2 * np.cos(theta3)) 
              @ transY(self.a2 * np.sin(theta3)) 
              @ rotation_x(math.pi/2) 
              @ transX(self.a3))

        T4 = rotation_z(theta4) @ transZ(self.d3)

        # Build transformation chain:
        transforms = [T1]
        current_tf = T1
        for tf in [T2, T3, T4]:
            current_tf = current_tf @ tf
            transforms.append(current_tf)
        self.transforms = transforms
        return self.transforms
    
    def jacobianLink(self,link): # Needed in Exercise 2
        '''
            Function builds a Jacobian for the end-effector of a robot,
            described by a list of kinematic transformations and a list of joint types.

            Arguments:
            T (list of Numpy array): list of transformations along the kinematic chain of the robot (from the base frame)
            revolute (list of Bool): list of flags specifying if the corresponding joint is a revolute joint
            link(integer): index of the link for which the Jacobian is computed

            Returns:
            (Numpy array): end-effector Jacobian
        '''
        
        J_link = self.Jacobian()
        # J_link[:, link:] = 0

        return J_link

    def getEETransform(self):
        """Get the end-effector transform from the chain."""
        return self.transforms[-1]

    def getEEJacobian(self):
        """Return the analytical Jacobian (using your closed-form computation)."""
        return self.Jacobian()[:,-1]

    def getJointPos(self, joint):
        return self.q[joint,0]

    def getDOF(self):
        return len(self.q)

    def update(self, dq, dt):
        self.q += dq * dt
        self.theta, self.theta2, self.theta3, self.theta4 = self.q.flatten()
        self.T = self.kinematics_chain()

    def getLinkJacobian(self, link):
        return self.jacobianLink(link)

    def getLinkTransformation(self, link):
        return self.T[link-1]


# Example usage:
if __name__ == "__main__":
    arm = Manipulator()
    arm.update_joints(np.array([[0.1], [-0.2], [0.3], [0.4]]))
    print("End-effector Transform:\n", arm.getEETransform())
    print("Jacobian (Analytical):\n", arm.getEEJacobian())
    print("Jacobian (Chain-based):\n", arm.jacobian_chain())


