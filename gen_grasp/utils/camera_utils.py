import numpy as np
import open3d as o3d

def rgb_depth2pointcloud(rgb: np.ndarray, depth: np.ndarray, intrinsic: np.ndarray, max_depth=None, obj_mask=None, return_o3d=False, return_pcd_mask=False):
    if max_depth is not None:
        mask = depth < max_depth * 1000
    else:
        mask = depth > 0

    if obj_mask is not None:
        # Apply the object mask to the depth mask
        mask = mask & obj_mask

    width = rgb.shape[1]
    height = rgb.shape[0]

    # Generate pixel coordinates
    coords = np.stack(np.meshgrid(np.arange(width), np.arange(height)), axis=-1).astype(np.float32)
    coords = coords[:, ::-1] + 0.5  # Shift pixel center

    # Apply the inverse of the intrinsic matrix
    coords = np.concatenate((coords, np.ones((height, width, 1))), axis=-1)
    coords = coords @ np.linalg.inv(intrinsic).T

    # Calculate the position of each point
    position = coords * depth[..., None]

    # Apply the mask to filter the points
    valid_points = mask
    depth_filtered = -position[valid_points] / 1000.0
    rgb_filtered = rgb[valid_points]

    xyz = depth_filtered.reshape(-1, 3).copy()
    
    # Adjust axes for the target coordinate system
    xyz = xyz[:, [2, 0, 1]]
    xyz[:, 0] *= -1
    xyz[:, 1] *= -1

    # Generate the point cloud mask based on the filtered points
    point_cloud_mask = valid_points[valid_points].reshape(-1)

    if return_o3d:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(rgb_filtered / 255.0)
        if return_pcd_mask:
            return pcd, point_cloud_mask
        return pcd

    if return_pcd_mask:
        return xyz, rgb_filtered.reshape(-1, 3), point_cloud_mask
    else:
        return xyz, rgb_filtered.reshape(-1, 3)
