import numpy as np


def scale(dq, x, j):
    """
    Scale the elements of dq except the j-th element to a new value x.

    Args:
    dq (numpy.ndarray): The original array of values.
    x (float): The new value to scale to.
    j (int): The index of the element to be scaled.

    Returns:
    numpy.ndarray: The scaled array.
    """
    mask = np.ones_like(dq, dtype=bool)  # Create a mask of True values with the same shape as dq
    mask[j] = False  # Set the j-th element to False
 
    dq_rest = dq[mask]  # Extract all elements except the j-th element
    for i in range(dq_rest.shape[0]):  # Scale each element
        dq_rest[i] = (x * dq_rest[i]) / dq[j]

    scaled_dq = np.insert(dq_rest, j, x)  # Insert the scaled value x at the j-th position
    return scaled_dq

def rotZ(angle):
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([
        [c, -s, 0, 0],
        [s,  c, 0, 0],
        [0,  0, 1, 0],
        [0,  0, 0, 1]
    ])

# def transX(dist):
#     T = np.eye(4)
#     T[0, 3] = dist
#     return T

# def transZ(dist):
#     T = np.eye(4)
#     T[2, 3] = dist
#     return T


def transX(a):
    return np.array([
        [1, 0, 0, a],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

def transY(a):
    return np.array([
        [1, 0, 0, 0],
        [0, 1, 0, a],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

def transZ(d):
    return np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, d],
        [0, 0, 0, 1]
    ])

def rotation_x(theta):
    ct = np.cos(theta)
    st = np.sin(theta)
    return np.array([
        [1, 0, 0, 0],
        [0, ct, -st, 0],
        [0, st, ct, 0],
        [0, 0, 0, 1]
    ])

def rotation_z(theta):
    ct = np.cos(theta)
    st = np.sin(theta)
    return np.array([
        [ct, -st, 0, 0],
        [st, ct, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

def DLS(A, damping):
    """
    Implements the Damped Least Squares (DLS) inverse.
    
    Parameters:
      A: The matrix for which to compute the DLS inverse.
      damping: Damping constant (lambda).
      
    Returns:
      The damped pseudo-inverse of matrix A.
    """
    # Compute A * A^T
    A_mult = A@A.T
    # DLS = A.T @ np.linalg.inv(A_mult + (damping**2 * np.eye((A @ A.T).shape[0])))
    DLS = A.T @ np.linalg.inv(A_mult + (damping**2 * np.eye(A.shape[0])))
    return DLS

def W_DLS(A, damping, weight):
    """
    Compute the weighted damped least-squares (DLS) solution to the matrix inverse problem.

    Args:
    A (numpy.ndarray): Matrix to be inverted.
    damping (float): Damping factor.
    weight (numpy.ndarray): Weights for each element.

    Returns:
    numpy.ndarray: Inversion of the input matrix using DLS.
    """
    w = np.diag(weight)  # Create a diagonal matrix from the weight vector
    w_i = np.linalg.inv(w)  # Invert the weight matrix

    A_damped = A @ w_i @ A.T + damping**2 * np.eye(A.shape[0])  # Compute the damped matrix
    A_damped_inv = np.linalg.inv(A_damped)  # Invert the damped matrix
    A_DLS = w_i @ A.T @ A_damped_inv  # Compute the DLS solution
    return A_DLS

def DLS_weighted(J, damping, W=None ):
    n = J.shape[1]
    if W is None:
        W = np.eye(n)
        print("Weight not set!")
    W_inv = np.linalg.inv(W)
    JW_inv = J @ W_inv
    inside = JW_inv @ J.T + (damping**2) * np.eye(J.shape[0])
    pinv = W_inv @ J.T @ np.linalg.inv(inside)
    return pinv
 
def robotPoints3D(T):
    '''
        Function extracts the characteristic 3D points of a kinematic chain based on a list of transformations
        that describe it.

        Arguments:
        T (list of Numpy array): List of 4x4 homogeneous transformation matrices representing the kinematics 
                                  from the base frame to each subsequent link.

        Returns:
        (Numpy array): An array of 3D points (shape: 3 x N) where each column is a point.
    '''
    P = np.zeros((3, len(T)))
    for i in range(len(T)):
        P[:, i] = T[i][0:3, 3]  # Extract x, y, and z components
    return P
