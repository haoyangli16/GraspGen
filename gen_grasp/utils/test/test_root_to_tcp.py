import numpy as np
import open3d as o3d

def transform_control_points(control_points, pose_matrix):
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


def vis_grasp_skeleton(list_of_control_points: list, pcd: o3d.geometry.PointCloud = None) -> None:
    """
    Visualize multiple grasp poses of a Panda gripper using Open3D.

    :param list_of_control_points: A list of numpy arrays, each of shape (5, 3) representing the 5 control points for each grasp.
    """
    geometries = []

    line_color = [0, 1, 0]  # Red color for lines

    for control_points in list_of_control_points:
        # Create a PointCloud object for each set of control points
        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(control_points)
        geometries.append(point_cloud)

        # Define lines for each grasp
        lines = [[0, 1], [2, 4], [2, 3], [4, 5]]

        # Create a LineSet object for each set of points and lines
        line_set = o3d.geometry.LineSet()
        line_set.points = point_cloud.points
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector([line_color for _ in lines])  # Set the color for each line
        geometries.append(line_set)
    
    # Create a coordinate frame
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5*1e-1, origin=(0, 0, 0))
    # Visualize all grasps together
    if pcd is None:
        o3d.visualization.draw_geometries(geometries + [coord_frame])
    else:
        o3d.visualization.draw_geometries(geometries + [pcd, coord_frame])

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
    return control_points

def main():
    # Example usage
    hand_pose_matrix = np.eye(4)  # 4x4 Identity matrix for example
    control_points = get_control_points(hand_pose_matrix)

    # Create a pose matrix with rotation and translation
    gripper_pose_matrix = np.eye(4)
    # gripper_pose_matrix[:3, :3] = rotation_matrix
    # gripper_pose_matrix[:3, 3] = [0.01, 0.02, 0.03]  # Translation

    from gen_grasp.planner.grasp.gen_grasp_pose import get_gripper_in_sim
    from gen_grasp.sim.environs.single_ycb import SingleYCB, SelectedSingleYCB, YCBConfig
    from gen_grasp.sim.robot.franka_gripper import Franka_Gripper
    from gen_grasp.sim import Simulator, SimulatorConfig, CameraConfig

    robot = Franka_Gripper(60)
    ycb = SelectedSingleYCB(model_id ='072-b_toy_airplane', config = YCBConfig())
    camera = CameraConfig(look_at=(-1., -0.2, 0.2), p=(0., 0, 1.8))
    sim = Simulator(SimulatorConfig(viewer_camera=camera), robot=robot, elements={'ycb': ycb})

    sim.reset()
    for i in range(50):
        sim.step(None)

    gripper, qpos, root_to_tcp = get_gripper_in_sim(sim, remove_articulation=True)

    # rotate_control_points = transform_control_points(control_points, gripper_pose_matrix)
    rotate_control_points = get_control_points(gripper_pose_matrix @ root_to_tcp)

    vis_grasp_skeleton([control_points, rotate_control_points])


if __name__ == '__main__':
    main()