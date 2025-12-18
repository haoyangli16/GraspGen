import numpy as np
import open3d as o3d

def transform_control_points(control_points: np.ndarray, pose_matrix: np.ndarray) -> np.ndarray:
    """
    NOTE(haoyang): This function is not used in the codebase.
    Transforms control points from the gripper's local coordinate system to the world coordinate system.

    :param control_points: A numpy array of shape (N, 3) representing the control points in the local coordinate system.
    :param pose_matrix: A 4x4 numpy array representing the pose of the gripper.
    :return: Transformed control points in the world coordinate system.
    """
    # Convert control points to homogeneous coordinates
    homogeneous_control_points = np.hstack([control_points, np.ones((control_points.shape[0], 1))])

    # Apply the transformation
    transformed_points = pose_matrix @ homogeneous_control_points.T

    # Convert back to non-homogeneous coordinates
    return transformed_points[:3, :].T


def get_control_points(gripper_pose_matrix: np.ndarray) -> np.ndarray:
    """
    : Return: the control points for a Panda gripper given the gripper's pose.       
    : NOTE(haoyang): The control points are defined in the gripper's local coordinate system. The gripper's local coordinate system is defined as follows:
    : Point 0 - origin of the gripper
    : Point 1 - point along the gripper approach direction
    : Point 3(5) - contact point of the left(right) finger                  
                                            (x)
                 * 0   --------------------    * ---> y 
                 |                             |
                 | approach_extension          |
                 |                            z
                 | 1
        2 *------*-------* 4
          |              |
          |              | grip_offset
          |              |
        3 *              * 5
                  gripper_half_width
    """
    # Constants for the gripper (you'll need to adjust these based on the actual dimensions)
    gripper_half_width = 0.04  # Example length of the finger
    grip_offset = 0.044862   # Offset from the finger base to the grip point_
    approach_extension = 0.0584  # Extension along the gripper approach direction

    # Point 0 - Extension along the gripper approach direction
    point_0 = gripper_pose_matrix @ np.array([0, 0, 0, 1])

    # Point 1 - Hand pose
    point_1 = gripper_pose_matrix @ np.array([0, 0, approach_extension, 1])

    # Points 2 and 4 - Finger poses
    # Assuming the fingers move only along the y-axis
    point_2 = gripper_pose_matrix @ np.array([0, -gripper_half_width, approach_extension, 1])
    point_4 = gripper_pose_matrix @ np.array([0, gripper_half_width, approach_extension, 1])

    # Points 3 and 5 - Contact points at the tip of the fingers
    point_3 = gripper_pose_matrix @ np.array([0, -gripper_half_width, approach_extension + grip_offset, 1])
    point_5 = gripper_pose_matrix @ np.array([0, gripper_half_width, approach_extension + grip_offset, 1])

    # Extract the xyz coordinates and discard the homogeneous coordinate
    control_points = np.vstack([point_0, point_1, point_2, point_3, point_4, point_5])[:, :3]

    # Check if any point from 1 to 5 is identical to any other
    # for i in range(1, 6):  # Loop from point 1 to point 5
    #     for j in range(i + 1, 6):  # Compare with subsequent points
    #         if np.array_equal(control_points[i], control_points[j]):
    #             print(f"Warning: Point {i} is identical to Point {j}")
                # You can also raise an exception or handle this case as needed
                # raise ValueError(f"Point {i} is identical to Point {j}")

    return control_points

from gen_grasp.utils.visualize import vis_grasp_skeleton

def main():
    # Example usage
    hand_pose_matrix = np.eye(4)  # 4x4 Identity matrix for example
    control_points = get_control_points(hand_pose_matrix)

    angle = np.pi / 6  # 30 degrees in radians
    # rotation_matrix = np.array([
    #     [np.cos(angle), -np.sin(angle), 0],
    #     [np.sin(angle), np.cos(angle), 0],
    #     [0, 0, 1]
    # ])

    # write a rotation matrix that is rotate along the x-axis:
    rotation_matrix = np.array([
        [1, 0, 0],
        [0, np.cos(angle), -np.sin(angle)],
        [0, np.sin(angle), np.cos(angle)]
    ])


    # Create a pose matrix with rotation and translation
    gripper_pose_matrix = np.eye(4)
    gripper_pose_matrix[:3, :3] = rotation_matrix
    gripper_pose_matrix[:3, 3] = [0.01, 0.02, 0.03]  # Translation

    # rotate_control_points = transform_control_points(control_points, gripper_pose_matrix)
    rotate_control_points = get_control_points(gripper_pose_matrix)

    vis_grasp_skeleton([control_points, rotate_control_points])

if __name__ == '__main__':
    main()