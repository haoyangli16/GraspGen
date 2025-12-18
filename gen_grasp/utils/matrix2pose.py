import numpy as np
from scipy.spatial.transform import Rotation as R
import transforms3d
from robot_lab import Pose

def matrix2pose(matrix, return_pose = False):
    """
    Convert a 4x4 transformation matrix to position and quaternion.

    Args:
        matrix (np.ndarray): 4x4 transformation matrix.

    Returns:
        position (np.ndarray): Position vector (x, y, z).
        quaternion (np.ndarray): Quaternion in the format (w, x, y, z).
    """
    position = matrix[:3, 3]    
    # rotate:
    # z_rotation = R.from_euler('z', np.pi/2).as_matrix()
    # new_rotation_matrix = rotation_matrix @ z_rotation
    rotation = R.from_matrix(matrix[:3, :3])
    quaternion = rotation.as_quat(canonical=True)
    quaternion = np.roll(quaternion, shift=1)
    euler = transforms3d.euler.quat2euler(quaternion, axes='rxyz')
    pose = Pose(p=position, q=quaternion)
    
    if return_pose:
        return pose
    else:
        return position, quaternion

def matric2xyzeuler(matrix):
    """
    Convert a 4x4 transformation matrix to position and Euler angles.

    Args:
        matrix (np.ndarray): 4x4 transformation matrix.

    Returns:
        position (np.ndarray): Position vector (x, y, z).
        euler (np.ndarray): Euler angles in the format (roll, pitch, yaw).
    """
    position = matrix[:3, 3]
    rotation_matrix = matrix[:3, :3]
    # rotate:
    
    # z_rotation = R.from_euler('z', np.pi/2).as_matrix()
    # new_rotation_matrix = rotation_matrix @ z_rotation
    new_rotation_matrix = rotation_matrix  
    
    # # Extract the z-axis from the rotation matrix
    # z_axis = new_rotation_matrix[:, 2]
    # # Apply translation along the object's z-axis
    # # The translation is along the direction of the z-axis, scaled by the translation amount
    # position += z_axis * -0.2

    euler = transforms3d.euler.mat2euler(new_rotation_matrix, axes='rxyz')
    quaternion = transforms3d.euler.euler2quat(euler[0], euler[1], euler[2], axes='rxyz')

    return position, euler



if __name__ == '__main__':
    # Your 4x4 matrix
    best_grasp = np.array([
        [0.8403991, 0.4819233, 0.24795032, -0.06680253],
        [0.54020035, -0.7817747, -0.31146756, 0.09807243],
        [0.04373779, 0.3956999, -0.91733783, 0.10216459],
        [0., 0., 0., 1.]
    ])

    position, quaternion = matrix2pose(best_grasp)

    # print("Position:", position)
    # print("Quaternion:", quaternion)