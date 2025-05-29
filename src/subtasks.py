import numpy as np
from tasks import Task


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
        angle = np.arctan2(robot.getLinkTransformation(self.link)[1, 0], robot.getLinkTransformation(self.link)[0, 0])  # compute orientation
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
        self.J[-1, :] = robot.getLinkJacobian(self.link)[-1, :].reshape(1, 4)  # Update orientation Jacobian
        position = robot.getLinkTransformation(self.link)[:3, -1].reshape(3,1)
        orientation = np.arctan2(robot.getLinkTransformation(self.link)[1, 0],
                                robot.getLinkTransformation(self.link)[0, 0])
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
        self.J = np.zeros((1, robot.getDOF()))  # reset jacobian
        self.J[0, self.joint] = 1  # activate jacobian for selected joint
        
        sigma = robot.getJointPos(self.joint).reshape(1, 1)  # get joint position
        self.err = self.getDesired() - sigma  # compute joint error

class JointLimits(Task):
    def __init__(self, name, desired, activation, link):
        """
        Args:
            name (str): Name of the task
            desired (np.ndarray): Placeholder (unused, but required by Task superclass)
            activation (np.ndarray): [upper_limit, upper_margin, lower_limit, lower_margin]
            link (int): Link number (1-based)
        """
        super().__init__(name, desired)
        self.activation = activation
        self.link = link
        self.J = np.zeros((1, 4))  # assuming 4-DOF
        self.err = np.zeros((1, 1))
        self.a = 0  # activation state: 0 (inactive), 1 (lower), -1 (upper)
        self.active = False
        self.error_norm = []

    def isActive(self):
        return self.active

    def update(self, robot):
        # get orientation of this link
        transform = robot.getLinkTransformation(self.link)
        orientation = np.arctan2(transform[1, 0], transform[0, 0])  # yaw

        # always log joint position
        if not hasattr(self, 'error_norm'):
            self.error_norm = []
        self.error_norm.append(orientation)

        # unpack thresholds
        upper, upper_margin, lower, lower_margin = self.activation

        # update Jacobian: rotation about Z
        self.J.fill(0)
        self.J[0, :] = robot.getLinkJacobian(self.link)[-1, :]

        # deactivate if moved away from limits
        if self.a == 1 and orientation >= lower + lower_margin:
            self.a = 0
            self.active = False
            self.err[0, 0] = 0.0

        if self.a == -1 and orientation <= upper - upper_margin:
            self.a = 0
            self.active = False
            self.err[0, 0] = 0.0

        # activate lower limit
        if self.a == 0 and orientation <= lower + lower_margin:
            self.a = 1
            self.active = True
            self.err[0, 0] = 1.0

        # activate upper limit
        if self.a == 0 and orientation >= upper - upper_margin:
            self.a = -1
            self.active = True
            self.err[0, 0] = -1.0
