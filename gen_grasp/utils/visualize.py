import numpy as np
import open3d as o3d
from robot_lab import Pose
from gen_grasp.utils.matrix2pose import matrix2pose, matric2xyzeuler
from typing import List

def vis_pcd_with_normals(pcd_xyz:np.ndarray, normals, normals_scale=0.02) -> None:
    """
    Visualizes a point cloud along with its normals.

    :param pcd_xyz: Numpy array of point cloud coordinates (shape: [N, 3]).
    :param normals: Numpy array of normal vectors (shape: [N, 3]).
    :param normals_scale: Scaling factor for the length of normals in visualization.
    """
    # Create Open3D point cloud from the provided points
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcd_xyz)

    # Create line set for normals
    lines = []
    line_colors = []
    for i, normal in enumerate(normals):
        start_point = pcd_xyz[i]
        end_point = start_point + normals_scale * normal
        lines.append([i, i + len(pcd_xyz)])  # Indices in the combined points array
        line_colors.append([1, 0, 0])  # Color for the lines, e.g., red, black is [0, 0, 0]

    # Combine the points of the point cloud and the end points of the lines
    all_points = np.vstack((pcd_xyz, pcd_xyz + normals_scale * normals))

    # Create line set for normals
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(all_points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector(line_colors)

    # Visualize the point cloud and the normals
    o3d.visualization.draw_geometries([pcd, line_set])


from scipy.spatial.transform import Rotation as R
import numpy as np

def get_rotation_matrix(vec1: np.array, vec2=np.array([0, 0, 1])) -> np.array:
    # Normalize vectors
    # v1, v2 = vec1 / np.linalg.norm(vec1), vec2 / np.linalg.norm(vec2)
    """
    Compute a matrix R that rotates v1 to align with v2.
    v1 and v2 must be length-3 1d numpy arrays.
    """
    # unit vectors
    u = vec1 / np.linalg.norm(vec1)
    Ru = vec2 / np.linalg.norm(vec2)
    # dimension of the space and identity
    dim = u.size
    I = np.identity(dim)
    # the cos angle between the vectors
    c = np.dot(u, Ru)
    # a small number
    eps = 1.0e-10
    if np.abs(c - 1.0) < eps:
        # same direction
        return I
    elif np.abs(c + 1.0) < eps:
        # opposite direction
        return -I
    else:
        # the cross product matrix of a vector to rotate around
        K = np.outer(Ru, u) - np.outer(u, Ru)
        # Rodrigues' formula
        return I + K + (K @ K) / (1 + c)

def create_thick_bbox_edges(obb, cylinder_radius=0.01):
    """
    Create visual representations of a bounding box's edges using cylinders for increased visibility.
    
    Parameters:
    - obb: An Open3D axis-aligned bounding box object.
    - cylinder_radius: The radius of the cylinders used to represent the edges.
    
    Returns:
    - A list of Open3D cylinder meshes representing the bounding box edges.
    """
    corners = np.asarray(obb.get_box_points())
    lines = [[0, 1], [0, 2], [1, 4]] #, [3, 0]] #,
            #  [4, 5], [5, 6], [6, 7], [7, 4],
            #  [0, 4], [1, 5], [2, 6], [3, 7]]
    
    color = [1, 0, 0]  # Red color for the cylinders
    cylinders = []
    for line in lines:
        p1 = corners[line[0]]
        p2 = corners[line[1]]
        # set different colors according to different key:
        cylinder = create_cylinder_between_points(p1, p2, radius=cylinder_radius, color=color)
        
        if cylinder is not None:
            cylinders.append(cylinder)
        
        cylinders.append(cylinder)
    
    return cylinders

def create_cylinder_between_points(p1:np.ndarray, p2:np.ndarray, radius=0.001, resolution=20, color=[0, 1, 0]) -> o3d.geometry.TriangleMesh:
    """
    Create a cylinder mesh between two points.
    """
    # Compute the length and direction of the cylinder
    vec = p2 - p1
    length = np.linalg.norm(vec)
    if length == 0:  # Skip creating a cylinder for zero-length
        # print(f"Skipping zero-length cylinder between {p1} and {p2}")
        return None
    
    # Create a cylinder
    cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length, resolution=resolution)
    cylinder.translate(-cylinder.get_center())  # Move the cylinder's base to the origin (0,0,0)
    zxis = np.array([0, 0, 1])

    rotation_matrix = get_rotation_matrix(zxis, vec)
    # Rotate and translate the cylinder
    cylinder.rotate(rotation_matrix)
    cylinder.translate((p1 + p2) / 2)

    # Color the cylinder
    cylinder.paint_uniform_color(color)

    return cylinder


def vis_grasp_skeleton_lines(list_of_control_points: np.ndarray, pcd: List[o3d.geometry.PointCloud] = None, save: bool = False, image_path: str = None) -> None:
    """
    Visualize multiple grasp poses of a Panda gripper using Open3D with line_set

    :param list_of_control_points: A list of numpy arrays, each of shape (5, 3) representing the 5 control points for each grasp.
    :param pcd: Optional. An instance of o3d.geometry.PointCloud representing the point cloud to be visualized along with the grasp skeletons.
    :param save: Optional. A boolean indicating whether to save the visualization as an image file.
    :param image_path: Optional. A string representing the file path to save the image if save is True.
    :return: None
    """

    geometries = []

    line_color = [0, 1, 0]  # Red color for lines

    for control_points in list_of_control_points:
        # Create a PointCloud object for each set of control points
        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(control_points)

        # Define lines for each grasp
        lines = [[0, 1], [2, 4], [2, 3], [4, 5]]

        # Create a LineSet object for each set of points and lines
        line_set = o3d.geometry.LineSet()
        line_set.points = point_cloud.points
        line_set.lines = o3d.utility.Vector2iVector(lines)

        # Set the first line to be red and the remaining lines to be green
        colors = [[1, 0, 0]] + [[0, 1, 0] for _ in lines[1:]]  # First color red, others green
        line_set.colors = o3d.utility.Vector3dVector(colors)

        geometries.append(line_set)


    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=(0, 0, 0))

    if not save:
        # Create a coordinate frame
        # Visualize all grasps together
        if pcd is None:
            o3d.visualization.draw_geometries(geometries + [coord_frame])
        else:
            o3d.visualization.draw_geometries(geometries + [*pcd, coord_frame])
    else:
        """
        Visualize the point cloud and grasp skeletons, and save the view to an image file.
        """
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False)  # Set to False for off-screen rendering
        vis.add_geometry(pcd)
        if geometries is not None:
            for i in range(len(geometries)):
                vis.add_geometry(geometries[i])
        vis.add_geometry(coord_frame)

        # Capture the image
        image = vis.capture_screen_image(image_path, True)
        # o3d.io.write_image(image_path, image)

        vis.destroy_window()


def generate_color_for_key(key):
    """
    Generate a unique color for each key using a simple hash function.
    """
    np.random.seed(hash(key) & 0xFFFFFFFF)
    return np.random.rand(3).tolist()

def vis_grasp_skeleton_per_object(key_points_dict: dict, key_points_best_dict:dict = None, pcd: o3d.geometry.PointCloud = None, line_radius = 5e-4, line_radius_thick = 5e-3) -> None:
    """
    Visualize multiple grasp poses of a Panda gripper using Open3D with cylinders, which can adjust the thickness of the grasp poses

    :param key_points_dict: A dictionary of numpy arrays, each of shape (5, 3) representing the 5 control points for each grasp.
    :param best_control_point (optional): A numpy array of shape (5, 3) representing the best control points for each grasp.
    :param pcd: An optional point cloud to include in the visualization.
    :param line_radius: Radius of the lines (cylinders) representing the grasp.
    """
    geometries = []

    line_color = [0, 1, 0]  # Green color for lines
    line_color_best = [1, 0, 0] # Red color for best line

    for key, value in key_points_dict.items():

        # Generate or select a color for this key
        line_color = generate_color_for_key(key)
        # set the line_color_best a little darker than the line_color:
        line_color_best = [x * 0.5 for x in line_color]

        for i in range(len(value)):
            # Create cylinders for each line in the grasp
            for line in [[0, 1], [2, 4], [2, 3], [4, 5]]:
                p1 = value[i][line[0]]
                p2 = value[i][line[1]]
                # set different colors according to different key:
                if np.array_equal(value[i], key_points_best_dict[key][0]):
                    cylinder = create_cylinder_between_points(p1, p2, radius=line_radius_thick, color=line_color_best)
                else:
                    cylinder = create_cylinder_between_points(p1, p2, radius=line_radius, color=line_color)
                
                if cylinder is not None:
                    geometries.append(cylinder)
                # geometries.append(cylinder)
                    
    # Create a coordinate frame
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=(0, 0, 0))

    # Visualize all grasps together
    if pcd is None:
        o3d.visualization.draw_geometries(geometries + [coord_frame])
    else:
        o3d.visualization.draw_geometries(geometries + [pcd, coord_frame])


def vis_grasp_skeleton(list_of_control_points: dict, best_control_points:np.ndarray = None, pcd: o3d.geometry.PointCloud = None, line_radius = 5e-4, line_radius_thick = 1e-3) -> None:
    """
    Visualize multiple grasp poses of a Panda gripper using Open3D with cylinders, which can adjust the thickness of the grasp poses

    :param list_of_control_points: A list of numpy arrays, each of shape (5, 3) representing the 5 control points for each grasp.
    :param best_control_point (optional): A numpy array of shape (5, 3) representing the best control points for each grasp.
    :param pcd: An optional point cloud to include in the visualization.
    :param line_radius: Radius of the lines (cylinders) representing the grasp.
    """
    geometries = []

    line_color = [0, 1, 0]  # Green color for lines
    line_color_best = [1, 0, 0] # Red color for best line

    for control_points in list_of_control_points:
        # Create cylinders for each line in the grasp
        for line in [[0, 1], [2, 4], [2, 3], [4, 5]]:
            p1 = control_points[line[0]]
            p2 = control_points[line[1]]
            if np.array_equal(control_points, best_control_points):
                cylinder = create_cylinder_between_points(p1, p2, radius=line_radius_thick, color=line_color_best)
            else:
                cylinder = create_cylinder_between_points(p1, p2, radius=line_radius, color=line_color)
            
            if cylinder is not None:
                geometries.append(cylinder)
            # geometries.append(cylinder)

    # Create a coordinate frame
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=(0, 0, 0))

    # Visualize all grasps together
    if pcd is None:
        o3d.visualization.draw_geometries(geometries + [coord_frame])
    else:
        o3d.visualization.draw_geometries(geometries + [pcd, coord_frame])

import matplotlib.pyplot as plt

def visualize_object_mask_and_pixel_coords(merged_mask, pixel_coords_list):
    """
    Visualize the object mask with overlaid pixel coordinates.
    
    Parameters:
    - merged_mask: The object mask as a numpy array.
    - pixel_coords_list: A list of pixel coordinates as (u, v) tuples.
    """
    plt.figure(figsize=(10, 8))
    # print(pixel_coords_list)
    for u, v in pixel_coords_list:
        plt.scatter(u, v, color='red', s=10)  # Mark the pixel coordinates
    plt.imshow(merged_mask, cmap='jet', alpha=0.5)  # Display the object mask with semi-transparency
    plt.title("Object Mask with Grasp Points")
    plt.show()


import numpy as np
import open3d as o3d
import tqdm
from gen_grasp.utils.gripper_utils import get_control_points
from sapien import physx, Entity
import sapien
from robot_lab.sim.environs.ycb_clutter import build_actor_ycb

from robot_lab.utils.sapien_utils import get_actor_mesh
import trimesh

class GraspVisualizer:
    def __init__(self, actor: Entity = None, args = None) -> None:
        self.pcd:   o3d.geometry.PointCloud = None
        self.grasp_data:    dict = None
        self.actor:     Entity = actor
        self.npy_file_path: str = None
        self.grasp_matrixs: list[np.ndarray] = [None]
        self.grasp_poses:   list[np.ndarray] = [None]
        self.antipodal_points:  list[np.ndarray] = [None]
        self.args = args
        # self._load_grasp_data()
        self._setup_mesh_pcd()

    def visualize(self):
        """
        visualize point cloud, grasp poses and antipodal points
        """
        print(f"Visualizing the object {self.actor.name}")
        key_control_points = []

        show = []
        show.append(self.pcd)

        # Use tqdm to show the progress bar
        pbar = tqdm.tqdm(total=len(self.grasp_matrixs))
        for i in range(min(2000, len(self.grasp_matrixs))):  # Adjusted to handle cases with fewer than 2000 grasps
            # Assuming get_control_points is a function that computes control points from grasp_matrix
            key_control_points.append(get_control_points(self.grasp_matrixs[i]))
            pbar.update(1)
        pbar.close()

        if self.args.antipodal:
            for i in range(min(2000, len(self.antipodal_points))):  # Adjusted to handle cases with fewer than 2000 grasps
                # Create spheres at the antipodal points
                sphere_radius = 5e-3  # Adjust the radius as needed for visibility
                spheres = [o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius, resolution=20) for _ in self.antipodal_points[i]]
                for sphere, point in zip(spheres, self.antipodal_points[i]):
                    sphere.translate(point)
                    sphere.paint_uniform_color([1, 0, 0])  # Black color for the sphere
                show.extend(spheres)

        if self.args.mesh:
            o3d_mesh = self.get_o3d_mesh()
            show.append(o3d_mesh)

        # Assuming vis_grasp_skeleton_lines is a function for visualization
        if not self.args.not_viz_grasp_poses:
            vis_grasp_skeleton_lines(key_control_points, show)

    def set_grasp_data(self, grasp_data:dict):
        self.grasp_data = grasp_data
        self.grasp_matrixs = self.grasp_data.get('grasp_matrix')
        self.antipodal_points = self.grasp_data.get('antipodal_points')
        if self.grasp_matrixs is None:
            raise ValueError("Grasp matrix not found in the grasp data.")

    def set_grasp_matrixs(self, grasp_matrixs:List[np.ndarray]):
        self.grasp_matrixs = grasp_matrixs
        self.grasp_data = {'grasp_matrix': grasp_matrixs}
        self.grasp_poses = np.array([matrix2pose(matrix, return_pose=True) for matrix in self.grasp_matrixs])

    def set_grasp_poses(self, grasp_pose:List[Pose]):
        self.grasp_poses = grasp_pose
        self.grasp_matrixs = np.array([self.grasp_poses[i].to_transformation_matrix() for i in range(len(self.grasp_poses))])

    def set_antipodal_points(self, antipodal_points:List[np.ndarray]):
        self.antipodal_points = antipodal_points
        self.grasp_data = {'antipodal_points': antipodal_points}

    def load_grasp_data(self, npy_file_path:str = None):
        """
        - grasp_data (for single object): dict
        - grasp_matrixs: list[np.ndarray]
        - grasp_poses: list[Pose]
        - antipodal_points: list[np.ndarray]

        - grasp_data = {'grasp_matrix': grasp_matrixs, 'antipodal_points': antipodal_points}
        """
        self.npy_file_path = npy_file_path
        # Load the grasp data from the .npy file
        gsp_data = np.load(self.npy_file_path, allow_pickle=True)
        self.grasp_data = gsp_data.item()
        self.grasp_matrixs = self.grasp_data.get('grasp_matrix')
        self.grasp_poses = np.array([matrix2pose(matrix, return_pose=True) for matrix in self.grasp_matrixs])
        self.antipodal_points = self.grasp_data.get('antipodal_points')
        
    def vis_grasp_pose_from_npy(self, file_path: str = None):
        gsp_data = np.load(file_path, allow_pickle=True)
        grasp_matrixs:list[Pose] = gsp_data
        key_control_points = []

        pbar = tqdm.tqdm(total=len(grasp_matrixs))
        for i in range(min(2000, len(grasp_matrixs))):
            key_control_points.append(get_control_points(grasp_matrixs[i].to_transformation_matrix()))
            pbar.update(1)
        pbar.close()

        show = [self.pcd]
        vis_grasp_skeleton_lines(key_control_points, pcd=show)

    def vis_grasp_pose_from_matrix_npy(self, file_path: str = None):
        gsp_data = np.load(file_path, allow_pickle=True)  # Ensure it's treated as a dictionary
        grasp_matrixs = gsp_data.item().get('grasp_matrix')
        key_control_points = []
        
        # Use tqdm to show the progress bar
        pbar = tqdm.tqdm(total=len(grasp_matrixs))
        for i in range(min(2000, len(grasp_matrixs))):
            key_control_points.append(get_control_points(grasp_matrixs[i]))
            pbar.update(1)
        pbar.close()

        show = [self.pcd]
        vis_grasp_skeleton_lines(key_control_points, pcd = show)

    def generate_ycb_point_cloud(self, scene: sapien.pysapien.Scene, model_id:str='065-a_cups'):
        self.actor = build_actor_ycb(model_id=model_id, scene=scene)
        self.actor.set_pose(Pose(p=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0)))

        return self.actor
    
    def vis_pcd(self):
        o3d.visualization.draw_geometries([self.pcd])
    
    def get_o3d_mesh(self) -> o3d.geometry.TriangleMesh:

        self.o3d_mesh = o3d.geometry.TriangleMesh()
        self.o3d_mesh.vertices = o3d.utility.Vector3dVector(self.mesh.vertices)
        self.o3d_mesh.triangles = o3d.utility.Vector3iVector(self.mesh.faces)

        self.o3d_mesh.compute_vertex_normals()

        return self.o3d_mesh
        
        # Create a point cloud object with normals
        o3d.visualization.draw_geometries([pcd, self.o3d_mesh], point_show_normal=True)

    def get_mesh_from_file(self, file_path:str):

        self.o3d_mesh = o3d.io.read_triangle_mesh(file_path)

        return self.o3d_mesh
        # Create a point cloud object with normals
        o3d.visualization.draw_geometries([self.pcd, o3d_mesh], point_show_normal=True)


    def _setup_mesh_pcd(self, number_of_points:int = 2048):
        assert self.actor is not None
        self.mesh = get_actor_mesh(self.actor, transform=False)

        import trimesh
        tri_mesh = trimesh.Trimesh(vertices=self.mesh.vertices, faces=self.mesh.faces)
        # tri_mesh.show()
        self.pcd = o3d.geometry.PointCloud()

        # file_path = '/home/sulab/project/gen_grasp/gen_grasp/sampling/zigzag.STL'
        # mesh = trimesh.load_mesh(file_path)       

        # Sample points and their corresponding face indices
        sampled_points, face_indices = trimesh.sample.sample_surface_even(self.mesh, number_of_points)
        # self.pcd.points = o3d.utility.Vector3dVector(sampled_points)
        triangle_normals = tri_mesh.face_normals[face_indices]
        # self.pcd.normals = o3d.utility.Vector3dVector(triangle_normals)

        # pcd_points = np.asarray(self.pcd.points)
        # pcd_normals = np.asarray(self.pcd.normals)

        mat = self.actor.get_pose().to_transformation_matrix()
        transformed_points = sampled_points @ mat[:3, :3].T + mat[:3, 3]
        transformed_normals = triangle_normals @ mat[:3, :3].T

        self.pcd.points = o3d.utility.Vector3dVector(transformed_points)
        self.pcd.normals = o3d.utility.Vector3dVector(transformed_normals)

