import os
import argparse
import numpy as np
import open3d as o3d
import tqdm
import json
from pathlib import Path
import trimesh
from typing import Tuple

# sapien imports
import sapien
from sapien.pysapien.physx import PhysxMaterial

# robolab imports
from robot_lab import Pose
from robot_lab.utils.sapien_utils import get_actor_mesh
from robot_lab.sim import Simulator
from robot_lab.planner.grasp.grasp_api import compute_antipodal_contact_points

# my own imports
from gen_grasp.planner.grasp.grasp_api import get_gripper_in_sim, initialize_grasp_poses, augment_grasp_poses  # corresponds to the gripper
from gen_grasp.utils.gripper_utils import get_control_points  # corresponds to the gripper
from gen_grasp.utils.path import PACKAGE_ASSET_DIR
from gen_grasp.utils.visualize import GraspVisualizer
from gen_grasp.utils.collision_checker import CollisionChecker
from gen_grasp.utils import matrix2pose

from sapien.core import Entity
from typing import List


class GraspPoseBase:
    def __init__(self, sim:Simulator, gsp_object:Entity, args: argparse.Namespace):
        self.args = args
        self.sim = sim
        self.robot = self.sim.robot
        self.gsp_object = gsp_object
        self.gsp_visualizer = None 
        self.n_angles = 10  # Number of angles for grasp pose augmentation
        self.model_db = self._load_model_info()
        self.gripper_links = self.robot.articulation.get_links()
        self.collision_link_names = ['panda_hand', 'panda_leftfinger', 'panda_rightfinger']
        self._set_visualizer()
        self._set_up_collision_checher()
        

    def _load_model_info(self) -> dict:
        with open(Path(PACKAGE_ASSET_DIR) / 'data' / 'mani_skill2_ycb' / "info_pick_v0.json") as f:
            return json.load(f)
        
    def _set_visualizer(self) -> None:
        self.gsp_visualizer = GraspVisualizer(self.gsp_object, args=self.args)


    def _set_up_collision_checher(self):
        self.collision_checker = CollisionChecker()
        for link in self.gripper_links[-3:]:
            print(f"Link {link.name} has been added to the collision checker.")
            self.collision_checker.add_link(link)

    def _interpolate_vertex_normals(self, mesh: trimesh.Trimesh, sampled_points: np.ndarray, face_indices: np.ndarray) -> np.ndarray:
        """
        Interpolates the vertex normals for a given mesh at the specified sampled points.

        :param mesh (Mesh): The mesh object containing vertices and vertex normals.
        :param sampled_points (ndarray): An array of sampled points.
        :param face_indices (ndarray): An array of face indices corresponding to the sampled points.

        Returns:
            ndarray: An array of interpolated vertex normals for each sampled point.
        """
        # Retrieve the vertex indices for each face
        vertex_indices = mesh.faces[face_indices]

        # Retrieve the vertices and vertex normals
        vertices = mesh.vertices
        vertex_normals = mesh.vertex_normals

        # Initialize an array to hold the interpolated normals
        interpolated_normals = np.zeros((len(sampled_points), 3))

        for i, (point, face_index) in enumerate(zip(sampled_points, face_indices)):
            # Get the vertex indices for this face
            indices = vertex_indices[i]

            # Get the vertices of the triangle
            v0, v1, v2 = vertices[indices]
            # Compute the areas for barycentric coordinates
            area = np.linalg.norm(np.cross(v1 - v0, v2 - v0)) / 2
            area0 = np.linalg.norm(np.cross(v1 - point, v2 - point)) / 2
            area1 = np.linalg.norm(np.cross(v2 - point, v0 - point)) / 2
            area2 = np.linalg.norm(np.cross(v0 - point, v1 - point)) / 2

            # Compute barycentric coordinates
            barycentric = np.array([area0, area1, area2]) / area

            # Interpolate the normal using barycentric coordinates
            interpolated_normals[i] = np.sum(vertex_normals[indices] * barycentric[:, np.newaxis], axis=0)

            # Normalize the interpolated normal
            interpolated_normals[i] /= np.linalg.norm(interpolated_normals[i])

        return interpolated_normals

    def _setup_or_reset_gsp_object(self, model_id: str)-> sapien.Entity:
        # Assuming self.sim is already initialized
        if self.gsp_object is not None:
            self.sim._scene.remove_actor(self.gsp_object)

        self.gsp_object:sapien.Entity = self._build_actor_ycb(model_id=model_id, scene=self.sim._scene)
        self.gsp_object.set_pose(Pose(p=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0)))

        return self.gsp_object
    def _process_actor_mesh(self):
        # Placeholder for mesh processing logic
        mesh = get_actor_mesh(self.gsp_object, transform=False)
        return mesh

    def _sample_mesh_surface(self, mesh)-> Tuple[np.ndarray, np.ndarray]:
        # Placeholder for mesh sampling logic
        sampled_points, face_indices = trimesh.sample.sample_surface_even(mesh, 2048)
        self.sampled_point_cloud = sampled_points
        self.face_indices = face_indices

        return sampled_points, face_indices

    def _compute_normal_and_transform(self, mesh, sampled_points, face_indices, use_triangle_normals = True) -> o3d.geometry.PointCloud:
        # Placeholder for normal computation based on user preference
        tri_mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces)
        self.pcd = o3d.geometry.PointCloud()

        self.pcd.points = o3d.utility.Vector3dVector(sampled_points)

        
        if use_triangle_normals:
            triangle_normals = tri_mesh.face_normals[face_indices]
            self.pcd.normals = o3d.utility.Vector3dVector(triangle_normals)
        else:
            # use the vertex normals
            interpolated_normals = self._interpolate_vertex_normals(tri_mesh, sampled_points, face_indices)
            self.pcd.normals = o3d.utility.Vector3dVector(interpolated_normals)

        # Transform point cloud points and normals to world coordinate
        mat = self.gsp_object.get_pose().to_transformation_matrix()
        pcd_points = np.asarray(self.pcd.points)
        pcd_normals = np.asarray(self.pcd.normals)

        # Apply transformation
        transformed_points = pcd_points @ mat[:3, :3].T + mat[:3, 3]
        transformed_normals = pcd_normals @ mat[:3, :3].T

        # Update point cloud with transformed points and normals
        self.pcd.points = o3d.utility.Vector3dVector(transformed_points)
        self.pcd.normals = o3d.utility.Vector3dVector(transformed_normals)
        
        return self.pcd

    def compute_antipodal_points(self, sampled_points, normals) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Placeholder for antipodal contact point computation
        row, col, score = compute_antipodal_contact_points(sampled_points, normals, max_width=0.08, score_thresh=0.97)
        self.row = row
        self.col = col
        self.score = score
        print("row, col, score", len(row), len(col), len(score))
        return row, col, score

    def initialize_and_augment_grasp_poses(self, sampled_points, row, col) -> np.ndarray:
        # Placeholder for grasp pose initialization and augmentation
        grasp_poses, closing_dists = initialize_grasp_poses(sampled_points, row, col)
        angles = np.linspace(0, 2 * np.pi, (self.n_angles+1))
        grasp_poses = augment_grasp_poses(grasp_poses, angles)

        grasp_poses = np.reshape(grasp_poses, [-1, 4, 4])
        closing_dists = np.repeat(closing_dists, (self.n_angles+1), axis=0)
        gripper, root_to_tcp = get_gripper_in_sim(self.sim, remove_articulation=False)
        self.root_to_tcp = root_to_tcp

        return grasp_poses
    

    def collision_check_func(self):
        contact = []
        dist = []

        self.collision_checker.update_world()

        for name in self.collision_link_names:
            _dist, _contact = self.collision_checker.collide(self.gsp_object.name, name)
            dist.append(_dist)
            contact.extend(_contact)

        if len(contact) == 0:
            print(f"No collision detected for this action :)\n")    
        else:
            print(f"Collision detected for this action  >.<\n")

        return dist, contact


class GraspPoseGenerator(GraspPoseBase):
    def __init__(self, sim: Simulator, gsp_object: Entity, args: argparse.Namespace):
        super().__init__(sim, gsp_object, args)

    def generate_grasp_poses(self, collision_free = False) -> Tuple[np.ndarray, np.ndarray]:
        self.collision_checker.add_entity(self.gsp_object)
        self.mesh = self._process_actor_mesh()

        # Guard clause if mesh processing fails
        if self.mesh is None:
            print("Mesh processing failed.")
            return

        sampled_points, face_indices = self._sample_mesh_surface(self.mesh)
        self.pcd = self._compute_normal_and_transform(self.mesh, sampled_points, face_indices)
        
        self.normals = np.asarray(self.pcd.normals)
        self.point_cloud_xyz = np.asarray(self.pcd.points)

        row, col, score = self.compute_antipodal_points(self.point_cloud_xyz, self.normals)
        self.grasp_poses = self.initialize_and_augment_grasp_poses(self.point_cloud_xyz, row, col)
        print("grasp_poses", self.grasp_poses.shape)

        self.grasp_data = self._get_obj_grasp_data(self.grasp_poses)

        if collision_free:
            self.grasp_data = self.filter_collision_free_grasp_poses()
        
        self.collision_checker.del_entity(self.gsp_object)

        print(f"Grasp pose generation completed for {self.gsp_object.name}.")
        return self.grasp_data

    def visualize_grasp_poses(self, collision_free = False,  top_k:int = 10) -> None:
        # Placeholder for grasp pose visualization
        # Implement visualization logic here
        print("pose of the object: ", self.gsp_object.get_pose())
        self._set_visualizer()

        if collision_free:
            self.gsp_visualizer.set_antipodal_points(self.grasp_data['collision_free_antipodal_points'][:top_k])
            self.gsp_visualizer.set_grasp_matrixs(self.grasp_data['collision_free_grasp_matrixs'][:top_k])
        else:
            self.gsp_visualizer.set_antipodal_points(self.grasp_data['antipodal_points'][:top_k])
            self.gsp_visualizer.set_grasp_matrixs(self.grasp_data['grasp_matrixs'][:top_k])

        self.gsp_visualizer.visualize()
    
    def _get_obj_grasp_data(self, grasp_poses: np.ndarray) -> np.ndarray:
        # Use tqdm to show the progress bar
        self.grasp_data = {}
        grasp_matrix = []
        pbar = tqdm.tqdm(total=len(grasp_poses))
        for i in range(len(grasp_poses)):
            grasp_matrix.append(grasp_poses[i] @ self.root_to_tcp)
            pbar.update(1)
        pbar.close()
        self.grasp_matrixs = np.array(grasp_matrix)

        antipodal_points_list = []
        print(len(grasp_poses))
        for i in range(len(grasp_poses)):
            antipodal_points = np.array([self.point_cloud_xyz[self.row[i//(self.n_angles+1)]], self.point_cloud_xyz[self.col[i//(self.n_angles+1)]]])
            antipodal_points_list.append(antipodal_points)
        self.antipodal_points = np.array(antipodal_points_list)
    
        self.grasp_data['grasp_matrixs'] = self.grasp_matrixs
        self.grasp_data['antipodal_points'] = self.antipodal_points

        return self.grasp_data

    def _get_world_grasp_data(self) -> dict:
        
        T_w_obj = self.gsp_object.get_pose().to_transformation_matrix()  # Transform point cloud to world coordinate
        model_id = self.gsp_object.name
        mesh = get_actor_mesh(self.gsp_object, transform=False)
        assert mesh is not None

        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)

        o3d_mesh.compute_vertex_normals()
        pcd = o3d_mesh.sample_points_poisson_disk(number_of_points=2048)
        
        self.goal_poses_w = []
        self.grasp_matrixs_w = []
        self.key_control_points = []
        self.antipodal_points_w_lst = []

        pbar = tqdm.tqdm(total=len(self.grasp_matrixs))
        for i in range(len(self.grasp_matrixs)):
            trans_grasp_matrix = T_w_obj @ self.grasp_matrixs[i]
            pose = matrix2pose(trans_grasp_matrix, return_pose=True)
            self.goal_poses_w.append(pose)
            self.grasp_matrixs_w.append(trans_grasp_matrix)
            self.key_control_points.append(get_control_points(trans_grasp_matrix))
            _anti_points = []
            for pair in self.antipodal_points[i]:
                _anti_points.append(pair @ T_w_obj[:3, :3].T + T_w_obj[:3, 3])
            self.antipodal_points_w_lst.append(np.array(_anti_points))
            pbar.update(1)
        pbar.close()

        self.grasp_data['grasp_matrixs_world'] = np.array(self.grasp_matrixs_w)
        self.grasp_data['key_control_points_world'] = np.array(self.key_control_points)  # visualzation
        self.grasp_data['target_pose_world'] = np.array(self.goal_poses_w)  # policy
        self.grasp_data['antipodal_points_world'] = np.array(self.antipodal_points_w_lst)  # visualzation

        return self.grasp_data

    def filter_collision_free_grasp_poses(self) -> np.ndarray:
        self.grasp_data = self._get_world_grasp_data()
        collision_free_grasp_poses = []
        collision_free_antipodal_points = []
        collision_free_grasp_matrixs = []

        for i in range(len(self.grasp_data['target_pose_world'])):
            self.robot.articulation.set_pose(self.grasp_data['target_pose_world'][i])
            dist, contact = self.collision_check_func()
            if len(contact) == 0:
                collision_free_antipodal_points.append(self.grasp_data['antipodal_points'][i])
                collision_free_grasp_matrixs.append(self.grasp_data['grasp_matrixs'][i])
        # for key, value in self.grasp_data.items():
        #     for i in range(len(value)):
        #         self.robot.articulation.set_pose(self.grasp_data['target_pose_world'][i])
        #         dist, contact = self.collision_check_func()
        #         if len(contact) == 0:
        #             collision_free_grasp_poses.append(self.grasp_data['target_pose']) 
        #             collision_free_antipodal_points.append(self.grasp_data['antipodal_points'])
            
        self.grasp_data['collision_free_grasp_matrixs'] = np.array(collision_free_grasp_matrixs)
        self.grasp_data['collision_free_antipodal_points'] = np.array(collision_free_antipodal_points)
    
        return self.grasp_data
    
    def save_grasp_data(self, file_name:str) -> None:
        """
        :param file_name:  "/path/to/file.npy"
        """
        np.save(file_name, self.grasp_data)
        print(f"Grasp data saved to {file_name}.")
