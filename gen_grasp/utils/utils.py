import numpy as np
import open3d as o3d
import os
import sapien
from sapien import Pose
from PIL import Image
from sapien.core import Pose as PoseBase
from typing import Dict, Union, List, TYPE_CHECKING, Sequence, overload, Tuple
from robotics.sim import Simulator, SimulatorConfig, CameraConfig
from gen_grasp.utils.record import VideoRecorder

def record_images_sequence(sim: Simulator, step: int, file_name: str = './records/grasp/') -> None:
    from sapien import render
    assert type(sim.record_camera) == render.RenderCameraComponent
    sim.record_camera.take_picture()
    name = file_name + str(step) + '.png'
    rgb = sim.record_camera.get_picture('Color')[..., :3]
    rgb_file = Image.fromarray((rgb * 255).astype(np.uint8))
    rgb_file.save(name)

def record_video(sim, video_recorder: VideoRecorder) -> None:
    from sapien import render
    assert isinstance(sim.record_camera, render.RenderCameraComponent), "The sim.record_camera must be a RenderCameraComponent instance."
    sim.record_camera.take_picture()
    rgb = sim.record_camera.get_picture('Color')[..., :3]
    # write a code to save the frame to a image file:
    video_recorder.add_frame((rgb * 255).astype(np.uint8))

def np2pcd(points, colors=None, normals=None) -> o3d.geometry.PointCloud:
    """Convert numpy array to open3d PointCloud."""
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points.copy())
    if colors is not None:
        colors = np.array(colors)
        if colors.ndim == 2:
            assert len(colors) == len(points)
        elif colors.ndim == 1:
            colors = np.tile(colors, (len(points), 1))
        else:
            raise RuntimeError(colors.shape)
        pc.colors = o3d.utility.Vector3dVector(colors)
    if normals is not None:
        assert len(points) == len(normals)
        pc.normals = o3d.utility.Vector3dVector(normals)
    return pc

def ensure_dir_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)

def remove_point_outliers(pts_lst: list or np.ndarray, voxel_downsample_size: float, nb_neighbors:int, std_ratio:float) -> np.ndarray:
    """
    Remove outliers from a list of point clouds.

    Args:
        pts_lst (list or np.ndarray): List of point clouds or a single point cloud.
        voxel_downsample_size (float): Voxel size for downsampling the point cloud.
        nb_neighbors (int): Number of neighbors to consider for outlier removal.
        std_ratio (float): Standard deviation ratio for outlier removal.

    Returns:
        np.ndarray: List of point clouds with outliers removed, or a single point cloud.

    :voxel_downsample_size
    - Description: This parameter defines the side length of the voxel used in the voxel grid downsampling process. The point cloud is divided into a grid of voxels of the specified size, and all the points in each voxel are approximated (usually by their centroid or a representative point).
    - Unit: Meters (m).
    - Typical Values: The appropriate value depends on the scale of your data and the desired resolution after downsampling. Common values might range from 0.01m (1cm) for fine details to 0.1m (10cm) for larger, less detailed point clouds.

    :nb_neighbors
    - Description: This parameter specifies the number of nearest neighbors to consider for each point when identifying outliers during the statistical outlier removal process.
    - Unit: This parameter is unitless as it represents a count of neighboring points.
    - Typical Values: The choice of value depends on the density of your point cloud. A common starting point might be values like 10, 20, or 50. For very dense point clouds, this number might be higher.

    :std_ratio
    - Description: This parameter is used as a threshold in statistical outlier removal to determine which points are considered outliers. A point is considered an outlier if its distance to its neighbors is beyond this many standard deviations from the mean distance across the whole point cloud.
    - Unit: This parameter is unitless as it represents the number of standard deviations.
    - Typical Values: Typical values might be in the range of 1.0 to 3.0. A smaller value will remove more points as outliers, while a larger value will be more conservative and keep more points.

    """
    if isinstance(pts_lst, np.ndarray):
        pts_lst = [pts_lst]

    ret_pts_lst = []
    for pts in pts_lst:
        pcd = np2pcd(pts)
        if voxel_downsample_size is not None:
            pcd = pcd.voxel_down_sample(voxel_size=voxel_downsample_size)
        pcd_filter, inlier_inds = pcd.remove_statistical_outlier(
            nb_neighbors=nb_neighbors, std_ratio=std_ratio
        )
        ret_pts_lst.append(np.asarray(pcd_filter.points))

    if len(ret_pts_lst) == 1:
        return ret_pts_lst[0]

    return ret_pts_lst

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from PIL import Image

def save_rgb_image(rgb_image, file_path, merged_mask = None):
    """
    Save an RGB image to a file.
    
    Parameters:
    - rgb_image: RGB image as a numpy array.
    - file_path: File path where the image will be saved.
    """
    
    unique_ids = np.unique(merged_mask)
    # Remove the background ID (0) from the list of unique IDs
    unique_ids = unique_ids[unique_ids > 0]
    colormap = np.random.randint(0, 255, size=(len(unique_ids), 3))

    for idx, object_id in enumerate(unique_ids):
        # Map object ID to colormap index safely
        color = colormap[idx]  # Access using index in the loop
        rgb_image[merged_mask == object_id] = color

    image = Image.fromarray(rgb_image)
    image.save(file_path)
    # image.show()

def points_to_image_pixel(point, intrinsic):
    """
    Projects a 3D point in the camera coordinate system onto the image plane. (open3d camera coordinate)
    
    Parameters:
    - point: The 3D point in camera coordinates (X, Y, Z).
    - intrinsic: The 3x3 intrinsic camera matrix in OpenCV format.
    
    Returns:
    - A tuple (u, v) containing the pixel coordinates of the projected point on the image plane.
    """
    X, Y, Z = point
    X = -X  # Invert X-axis to match the camera frame
    fx = intrinsic[0, 0]
    fy = intrinsic[1, 1]
    cx = intrinsic[0, 2]
    cy = intrinsic[1, 2]
    
    u = int((fx * X) / Z + cx)
    v = int((fy * Y) / Z + cy)
    
    return u, v


def point_cloud_to_rgbd(points:np.ndarray, intrinsic_matrix: np.ndarray, image_width, image_height, default_color=(255, 255, 255)):
    """
    Convert a point cloud (without color) to RGB-D format using an intrinsic matrix,
    assigning a default color to all points.
    
    Parameters:
    - points: Point cloud as an Open3D point cloud object.
    - intrinsic_matrix: 3x3 intrinsic camera matrix in OpenCV format.
    - image_width: Width of the target image.
    - image_height: Height of the target image.
    - default_color: Default RGB color tuple for all points.
    
    Returns:
    - rgb_image: RGB image as a numpy array.
    - depth_image: Depth image as a numpy array.
    """
    fx = intrinsic_matrix[0, 0]
    fy = intrinsic_matrix[1, 1]
    cx = intrinsic_matrix[0, 2]
    cy = intrinsic_matrix[1, 2]
    
    rgb_image = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    depth_image = np.zeros((image_height, image_width), dtype=np.float32)

    for point in points:
        X, Y, Z = point
        X = -X  # Invert X-axis to match the camera frame
        # Y = -Y  # Invert Y-axis to match the camera frame
        u = int(fx * X / Z + cx)
        v = int(fy * Y / Z + cy)

        # Check if the projected point is within the image bounds
        if 0 <= u < image_width and 0 <= v < image_height:
            rgb_image[v, u] = default_color  # Assign default color to the point
            depth_image[v, u] = Z

    return rgb_image, depth_image


def results_summary(success_count, total_count, success_scene, scene_count, at_least_one_success_count, no_grasp_poses_count):
    """
    Prints a summary of the results of the grasp generation process.

    Parameters:
    - success_count (int): The number of successful grasps.
    - total_count (int): The total number of grasps attempted.
    - success_scene (int): The number of scenes with at least one successful grasp.
    - scene_count (int): The total number of scenes.
    - at_least_one_success_count (int): The number of scenes with at least one successful grasp.
    - no_grasp_poses_count (int): The number of grasps where no valid pose was found.
    """
    print(f"Success rate: {success_count}/{total_count} = {success_count / total_count * 100:.2f}%")
    print(f"Success scene rate: {success_scene}/{scene_count} = {success_scene / scene_count * 100:.2f}%")
    print(f"Success rate for at least one object: {at_least_one_success_count}/{scene_count} = {at_least_one_success_count / scene_count * 100:.2f}%")
    print(f"No grasp pose found for {no_grasp_poses_count} / {total_count} = {no_grasp_poses_count / total_count * 100:.2f}% ")
    print(f"Find grasp poses but failed to grasp for {total_count - success_count - no_grasp_poses_count}/{total_count} = {(total_count - success_count - no_grasp_poses_count) / total_count * 100:.2f}%")
    print(50 * '=','\n\n')
    # print("Test finished.")
    