import time
import argparse
import numpy as np
import os
import open3d as o3d
import tqdm
import transforms3d
from typing import Tuple, Optional, Dict, cast, List

from gen_grasp.utils.path import PACKAGE_ASSET_DIR
from pathlib import Path

import sapien
from sapien import PhysxMaterial
from sapien.core import Scene
from sapien import physx, Entity

from robotics import Pose
from robotics.sim.sensors import CameraConfig
from robotics.utils.sapien_utils import get_actor_mesh
from robotics.sim.environs.ycb_clutter import YCBConfig, YCBClutter
from robotics.sim.entity import Composite

from robotics.sim import Simulator, SimulatorConfig, CameraConfig
from gen_grasp.sim.robot.franka_gripper import Franka_Gripper
from gen_grasp.utils.gripper_utils import get_control_points
from gen_grasp.utils import matrix2pose, matric2xyzeuler
from gen_grasp.utils.record import VideoRecorder
from gen_grasp.utils.collision_checker import CollisionChecker
from gen_grasp.utils.visualize import GraspVisualizer
from gen_grasp.utils.utils import ensure_dir_exists, record_video

class GraspSimulation:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.sim, self.robot, self.ycb_clutter = self.setup_simulation()
        self.collision_checker = CollisionChecker()
        self.video_recorder = None  # Will be initialized later if needed
        self.gsp_visualizer = None  # Will be initialized later
        self.args = self._parse_arguments()

    def _parse_arguments(self):
        parser = argparse.ArgumentParser()
        parser.add_argument('--fix_base', action='store_true')
        parser.add_argument('--real', action='store_true')
        parser.add_argument('--unbounded', action='store_true')
        parser.add_argument('--not_view', action='store_true')
        parser.add_argument('--save_video', action='store_true')
        parser.add_argument('--not_infer_gsp', action='store_true', help='infer the grasp pose using Contact_graspNet')
        parser.add_argument('--not_viz_pcd', action='store_true', help='visualize the point cloud in the world coordinate')
        parser.add_argument('--not_viz_grasp_poses', action='store_true', help='visualize the grasp poses')
        parser.add_argument('--not_set_qpos', action='store_true', help='move the gripper using euler angles with PD controller')
        parser.add_argument('--load_path', default=os.getcwd() + '/gen_mobile_grasp/policy/pytorch_contactnet/checkpoints/current.pth')
        parser.add_argument('--config_path', default=os.getcwd() + '/gen_mobile_grasp/policy/pytorch_contactnet/model/')
        parser.add_argument('--model', default='sg_score')
        parser.add_argument('--pos_weight', type=float, default=1.0)
        parser.add_argument('--save_name', type=str, default='scene_001')
        parser.add_argument('--seed', type=int, default=1, help='random seed')
        parser.add_argument('--threshold', type=float, default=0.85, help='threshold for grasp success in Contact_graspNet')
        parser.add_argument('--not_save', action='store_true', help='save the point cloud in npy file')
        parser.add_argument('--collect_data', action='store_true', help='collect the data for training the Contact_graspNet')
        parser.add_argument('--lift_height', type=float, default=0.3, help='the height to lift the object')
        parser.add_argument('--record_video', action='store_true', help='record the video for the simulation')
        parser.add_argument('--gravity', default=-9.8, type=float, help='z-axis gravity')
        parser.add_argument('--grasp_pose', default=True, help='use the grasp pose')
        parser.add_argument('--antipodal', default=True, help='use the antipodal points')
        parser.add_argument('--mesh', default=False, help='use the mesh')
        parser.add_argument('--not_record_video', action='store_true', help='record the video for the simulation')
        return parser.parse_args()
    
    def _setup_simulation(self):
        self.robot = Franka_Gripper(60)
        quat = transforms3d.euler.euler2quat(0, np.pi/4, 0, axes='rxyz')
        camera = CameraConfig(width=1080, height=1920, fov=0.785, p=(-1.0, 0.0, 1.4), q=quat, look_at=(-1., -0.2, 0.2))
        elements = {}

        self.sim = Simulator(SimulatorConfig(viewer_camera=camera), robot=self.robot, elements=elements, add_ground=False)
        self.sim._set_gravity(np.array([0.0, 0.0, self.args.gravity]))
        self.sim.reset()

        return self.sim, self.robot

    def load_raw_grasp_data(self, gsp_data_path:str, gsp_objects: List[Entity]) -> dict:
        self.grasp_data = np.load(gsp_data_path, allow_pickle=True) 
        grasp_matrixs: List = self.grasp_data.item().get('grasp_matrix')  # object frame
        antipodal_points = self.grasp_data.item().get('antipodal_points')  # object frame
    
    def get_grasp_data(self, gsp_objects: List[Entity]) -> dict:
        gsp_object = gsp_objects[0]
        T_w_obj = gsp_object.get_pose().to_transformation_matrix()  # Transform point cloud to world coordinate
        model_id = gsp_object.name
        # pcd_points = np.asarray(pcd.points)
        # pcd_normals = np.asarray(pcd.normals)

        mesh = get_actor_mesh(gsp_object, transform=False)
        assert mesh is not None
        #grasp_posenormal = mesh.normals

        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)

        o3d_mesh.compute_vertex_normals()
        pcd = o3d_mesh.sample_points_poisson_disk(number_of_points=2048)

        grasp_data = {}
        goal_poses_w = []
        grasp_matrixs_w = []
        key_control_points = []
        antipodal_points_w_lst = []

        pbar = tqdm.tqdm(total=len(self.grasp_data.item().get('grasp_matrix')))

        grasp_matrixs = self.grasp_data.item().get('grasp_matrix')  
        antipodal_points = self.grasp_data.item().get('antipodal_points')

        for i in range(len(grasp_matrixs)):
            trans_grasp_matrix = T_w_obj @ grasp_matrixs[i]
            pose = matrix2pose(trans_grasp_matrix, return_pose=True)
            goal_poses_w.append(pose)
            grasp_matrixs_w.append(trans_grasp_matrix)
            key_control_points.append(get_control_points(trans_grasp_matrix))
            _anti_points = []
            for pair in antipodal_points[i]:
                _anti_points.append(pair @ T_w_obj[:3, :3].T + T_w_obj[:3, 3])
            antipodal_points_w_lst.append(np.array(_anti_points))
            pbar.update(1)
        pbar.close()

        grasp_data['grasp_matrix'] = np.array(grasp_matrixs_w)
        grasp_data['key_control_points'] = np.array(key_control_points)  # visualzation
        grasp_data['target_pose'] = np.array(goal_poses_w)  # policy
        grasp_data['antipodal_points'] = np.array(antipodal_points_w_lst)  # visualzation

        # # save the new control points to a file:
        # vis_grasp_skeleton_lines(grasp_data['key_control_points'], pcd = pcd)
        return grasp_data

    def results_summary(self, success_count, total_count, success_scene, scene_count, at_least_one_success_count, no_grasp_poses_count):
        print(f"Success rate: {success_count}/{total_count} = {success_count / total_count * 100:.2f}%")
        print(f"Success scene rate: {success_scene}/{scene_count} = {success_scene / scene_count * 100:.2f}%")
        print(f"Success rate for at least one object: {at_least_one_success_count}/{scene_count} = {at_least_one_success_count / scene_count * 100:.2f}%")
        print(f"No grasp pose found for {no_grasp_poses_count} / {total_count} = {no_grasp_poses_count / total_count * 100:.2f}% ")
        print(f"Find grasp poses but failed to grasp for {total_count - success_count - no_grasp_poses_count}/{total_count} = {(total_count - success_count - no_grasp_poses_count) / total_count * 100:.2f}%",'\n')
        print(50 * '=')
        print("Test finished.")


    def get_actions_and_poses(self, sim: Simulator, gsp_objects: List[Entity]) -> Tuple[Dict, int]:
        """
        Goal: Infer the grasp poses and prepare the actions for the gripper.

        Args:
        - sim: the simulator
        - gsp_objects: the list of objects in the YCB clutter
        - ycb_clutter: the YCB clutter
        - args: the arguments

        Returns:
        - actions: the actions for the gripper
        - target_pose_dict: the target pose(s) for the objects
        - no_grasp_poses_count: the number of objects with no grasp poses
        """
        grasp_data = self.load_grasp_data(sim, gsp_objects, self.args)
        actions_set = {}
        no_grasp_poses_count = 0

        if not self.args.not_infer_gsp:
            target_poses_lst: np.ndarray = grasp_data['target_pose']
            antipodal_points_lst: np.ndarray  = grasp_data['antipodal_points']
            for key, target_pose in enumerate(target_poses_lst):
                action_per_object = {}
                if target_pose is not None:
                    lift_action, target_pose = self.get_lift_action(target_pose, self.args.lift_height)
                    action_per_object['target_pose'] = target_pose
                    action_per_object['lift_action'] = lift_action
                    action_per_object['antipodal_points'] = antipodal_points_lst[key]
                else:
                    no_grasp_poses_count += 1
                    action_per_object['target_pose'] = None
                    action_per_object['lift_action'] = None
                    action_per_object['antipodal_points'] = None

                actions_set[key] = action_per_object
            
        return actions_set, no_grasp_poses_count


    def get_lift_action(self, target_pose: Pose, lift_height: float) -> Tuple[Dict, Pose]:
        T_w_gp = target_pose.to_transformation_matrix()
        rotation_matrix = T_w_gp[:3, :3]
        T_w_lift = T_w_gp.copy()
        T_w_lift[:3, :3] = rotation_matrix
        T_w_lift[2, 3] += lift_height   

        T_gp_lift = np.linalg.inv(T_w_gp) @ (T_w_lift)  # convert it into gripper frame
        lift_action = np.array([T_gp_lift[0, 3], T_gp_lift[1, 3], T_gp_lift[2, 3], 0.0, 0.0, 0.0, -0.005])

        return lift_action, target_pose

    def view_and_record(self):
        if not self.args.not_view:
            self.sim.render()
        if self.args.record_video:
            record_video(self.sim, self.video_recorder)  # Assuming record_video is a function defined to handle video recording


    def simulate_until_condition(self, action: np.ndarray, condition_func) -> None:
        """
        Perform given action until a specified condition is met.
        """
        while True:
            cur_time = time.time()
            prev_qpos = self.sim.robot.articulation.get_qpos()
            self.sim.step(action)
            time.sleep(max(self.sim.dt - (time.time() - cur_time), 0.))
            cur_qpos = self.sim.robot.articulation.get_qpos()
            self.sim._scene.update_render()
            self.view_and_record(self.sim, self.video_recorder, self.args)
            if condition_func(prev_qpos, cur_qpos):
                break

    def execute_simulation_loop(self, actions_set: dict, gsp_objects: List[Entity]) -> Tuple[np.ndarray, int]:
        ensure_dir_exists(f'./records/collection_check/{self.args.save_name}')
        record_file_name = f'./records/collection_check/{self.args.save_name}/results.mp4'
        video_recorder = VideoRecorder(record_file_name, (1920, 1080), 30) if self.args.record_video else None
        gsp_visualizer = GraspVisualizer(gsp_objects[0],args=self.args)

        objs_success_lst = np.zeros(len(gsp_objects), dtype=bool)
        success_count = 0
        obj_initial_height_lst = [obj.pose.p[2] for obj in gsp_objects]

        condition_func = lambda prev_qpos, cur_qpos: np.linalg.norm(cur_qpos - prev_qpos) < 5e-5

        collision_free_grasp_poses = []
        collision_free_antipodal_points = []
        collision_grasp_data = {}
        cur_record_time = time.time()

        self.articulation = self.sim.robot.articulation
        obj_name = gsp_objects[0].name

        self.articulation.set_qpos(np.array([0, 0, 0, 0, 0, 0, 0.0398, 0.0398]))


        for order_number, (key, value) in enumerate(actions_set.items()):
            gsp_visualizer.set_grasp_poses([value['target_pose']])
            gsp_visualizer.set_antipodal_points([value['antipodal_points']])
            
            names = ['panda_hand', 'panda_leftfinger', 'panda_rightfinger']

            def collision_check_func():
                contact = []
                dist = []

                self.collision_checker.update_world()

                for name in names:
                    _dist, _contact = self.collision_checker.collide(gsp_objects[0].name, name)
                    dist.append(_dist)
                    contact.extend(_contact)

                if len(contact) == 0:
                    # print(f"No collision detected for action set {order_number+1} for :)\n")    
                    collision_free_grasp_poses.append(value['target_pose']) 
                    collision_free_antipodal_points.append(value['antipodal_points'])  
                else:
                    print(f"Collision detected for object {order_number+1} >.<\n")

                return dist, contact
            

            while True:
                cur_time = time.time()
                dist, contact = collision_check_func()
                self.sim._scene.update_render()
                self.view_and_record(self.sim, video_recorder, self.args)  # viewer and record the video
                break

        
        # save the collision free grasp poses to a file:
        collision_grasp_data['grasp_poses'] = np.array(collision_free_grasp_poses)
        collision_grasp_data['antipodal_points'] = np.array(collision_free_antipodal_points)

        ensure_dir_exists(f'./gen_mobile_grasp/sampling/collision_check/{self.args.save_name}')
        np.save(f'./gen_mobile_grasp/sampling/collision_check/{self.args.save_name}/collision_free_grasp_poses.npy', np.array(collision_grasp_data))
        
        print("run time: ", time.time() - cur_record_time)
        # calculate the length of the collision free grasp poses:
        print(f"Length of the collision free grasp poses: {len(collision_free_grasp_poses)} / {len(actions_set)}")
        print("Test finished!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n")

        if video_recorder:
            video_recorder.release()

        return objs_success_lst, success_count


if __name__ == '__main__':
    main()

