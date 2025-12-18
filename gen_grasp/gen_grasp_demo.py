""" 
This is a demo file to show how to use the grasp pose generation API

The main function is generate_grasp_poses which takes in a model ID and returns the grasp poses and antipodal points.
The visualize_grasp_poses function can be used to visualize the grasp poses in the simulation.
The save_grasp_data function can be used to save the grasp data to a file.

The GenGraspPose class is the main
"""

import os
import argparse
import numpy as np
from pathlib import Path
import transforms3d

# sapien imports
import sapien

# robolab imports
from robot_lab import Pose
from robot_lab.sim import Simulator, SimulatorConfig, CameraConfig
from robot_lab.sim.environs.ycb_clutter import YCBClutter, YCBConfig

# my own imports
from gen_grasp.utils.path import PACKAGE_ASSET_DIR
from gen_grasp.sim.robot.franka_gripper import Franka_Gripper
from gen_grasp.planner.grasp.grasp_generator import GraspPoseGenerator

def setup_simulator():
    robot = Franka_Gripper(60)
    ycb = YCBClutter(keyword ='072-b_toy_airplane', config = YCBConfig())
    quat = transforms3d.euler.euler2quat(0, np.pi/4, 0, axes='rxyz')
    camera = CameraConfig(width=1080, height=1920, fov=0.785, p=(-1.0, 0.0, 1.4),q=quat, look_at=(-1., -0.2, 0.2))

    sim = Simulator(SimulatorConfig(viewer_camera=camera), robot=robot, elements={})

    return sim

def _build_actor_ycb(model_id: str, scene: sapien.Scene) -> sapien.Entity:
    builder = scene.create_actor_builder()
    model_dir = Path(PACKAGE_ASSET_DIR) / 'data' / 'mani_skill2_ycb' / "models" / model_id
    collision_file = str(model_dir / "collision.obj")
    builder.add_multiple_convex_collisions_from_file(
        filename=collision_file,
        scale=(1.0,) * 3,
        material=None,
        density=1000,
        decomposition='coacd'
    )

    visual_file = str(model_dir / "textured.obj")
    builder.add_visual_from_file(filename=visual_file, scale=(1.0,) * 3)

    actor = builder.build()
    actor.name = model_id
    return actor

def setup_or_reset_gsp_object(model_id: str, gsp_object: sapien.Entity, sim: Simulator):
    # Assuming self.sim is already initialized
    if gsp_object is not None:
        sim._scene.remove_actor(gsp_object)

    gsp_object:sapien.Entity = _build_actor_ycb(model_id=model_id, scene=sim._scene)
    gsp_object.set_pose(Pose(p=(0.0, 0.0, 0.5), q=(1.0, 0.0, 0.0, 0.0)))

    return gsp_object

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fix_base', action='store_true')
    parser.add_argument('--real', action='store_true')
    parser.add_argument('--unbounded', action='store_true')
    parser.add_argument('--not_view', action='store_true')
    parser.add_argument('--not_save', action='store_true')
    parser.add_argument('--grasp_pose', default=True, help='use the grasp pose')
    parser.add_argument('--antipodal', default=True, help='use the antipodal points')
    parser.add_argument('--mesh', default=False, help='use the mesh')
    parser.add_argument('--not_record_video', action='store_true', help='record the video for the simulation')
    parser.add_argument('--not_viz_grasp_poses', action='store_true', help='visualize the grasp poses')

    args = parser.parse_args()
    sim = setup_simulator()
    sim.reset()

    gsp_object = None

    # Check if model ID exists in the database
    model_id = '004_sugar_box'
    gsp_object = setup_or_reset_gsp_object(model_id=model_id, gsp_object=gsp_object, sim=sim)
    
    print("pose of the object: ", gsp_object.get_pose())
    gen_grasp = GraspPoseGenerator(sim, gsp_object, args)

    # Generate grasp poses
    grasp_data = gen_grasp.generate_grasp_poses(collision_free=False)

    # Visualize grasp poses
    gen_grasp.visualize_grasp_poses(top_k=-1, collision_free=False)

    # save the grasp data
    if not os.path.exists('./grasp_data'):
        os.makedirs('./grasp_data')
    file = Path('./grasp_data') / f"{model_id}.npy"
    gen_grasp.save_grasp_data(file)
    print(f"Grasp data saved to {file}")