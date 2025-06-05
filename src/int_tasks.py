import numpy as np
from common import *

'''
    Base class representing an abstract Task.
'''
class Task:
    '''
        Constructor.

        Arguments:
        name (string): title of the task
        desired (Numpy array): desired sigma (goal)
    '''
    def __init__(self, name, desired):
        self.name = name # task title
        self.sigma_d = desired # desired sigma
        self.error_norm = [] # list to store the error norm
        self.FeedForwardVelocity = np.zeros_like(desired) # 3a.field holding the feedforward velocity vector.
        self.K = np.eye(len(desired)) # 3b.field holding the gain matrix K.
        
    '''
        Method updating the task variables (abstract).

        Arguments:
        robot (object of class Manipulator): reference to the manipulator
    '''
    def update(self, robot):
        pass

    ''' 
        Method setting the desired sigma.

        Arguments:
        value(Numpy array): value of the desired sigma (goal)
    '''
    def setDesired(self, value):
        self.sigma_d = value

    '''
        Method returning the desired sigma.
    '''
    def getDesired(self):
        return self.sigma_d
    
    def setDesired(self, new_goal):
        self._desired = new_goal
    '''
        Method returning the task Jacobian.
    '''
    def getJacobian(self):
        return self.J

    '''
        Method returning the task error (tilde sigma).
    '''    
    def getError(self):
        return self.err
    
    # 3c method to set the feedforward velocity vector
    def setFeedForwardVelocity(self, value):
        self.FeedForwardVelocity = np.full_like(self.sigma_d, value, dtype=np.float64) 
    
    # 3d method to get the feedforward velocity vector.
    def getFeedForwardVelocity(self):
        return self.FeedForwardVelocity
    
    # 3e method to set the gain matrix K
    def setK(self, value):
        self.K = np.eye(len(self.sigma_d)) * value
    
    # 3f method to get the gain matrix K
    def getK(self):
        return self.K
    
    # activate the task
    def isActive(self):
        return self.active
