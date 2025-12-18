import numpy as np
# from robot_lab.sim.entity import SimulatorBase
from .urdf.urdf_hub import panda_hand
from robot_lab.sim.robot.robot_base import Robot, MobileRobot#, SimulatorBase
from robot_lab.sim.robot.controller import PDJointVelController, MimicPDJointPosController, PDJointVelConfig, PDJointPosConfig, PDJointPosController
from robot_lab.sim.robot.mobile_controller import PDBaseVelController
from robot_lab.utils.sapien_utils import get_rigid_dynamic_component
from robot_lab import Pose
from sapien.physx import PhysxArticulation, PhysxRigidStaticComponent

class test_robot(Robot):
    def __init__(self, control_freq: int, balance_passive_force: bool = True, fix_root_link=True, camera_pose: Pose = Pose([0.0, 0.0, 0.65], [1,0,0,0])) -> None:
        urdf_path, urdf_tool = panda_hand()
        super().__init__(control_freq, urdf_path, {}, balance_passive_force, fix_root_link)
        self.camera_pose = camera_pose
    
    def _post_load(self, world):
        import warnings
        scene = world._scene

        if not scene.physx_system.config.enable_tgs:
            warnings.warn(
                "TGS is not enabled in scene. TGS is recommended for simulating loop joints."
            )
        if scene.physx_system.config.solver_iterations < 15:
            warnings.warn(
                f"Solver iteration ({scene.physx_system.config.solver_iterations}) of this sceen is probably too small for simulating Franka gripper"
            )
        self.robot = self.articulation
        state = self._get_state()

    def get_sensors(self):
        from ..sensors.depth_camera import StereoDepthCamera, StereoDepthCameraConfig, CameraV2, CameraConfig
        import transforms3d
        quat = transforms3d.euler.euler2quat(0, np.pi/4.8, 0, axes='rxyz')         
        self.camera_pose = Pose(p = [-0.535, 0.0, 1.2], q = quat)
        self.realsense_depth = StereoDepthCamera(StereoDepthCameraConfig(p=self.camera_pose.p,q=self.camera_pose.q,camera_type="D415"))
        return {
            'realsense_depth': self.realsense_depth, # self.realsense_depth,
        }
    
class Franka_Gripper(Robot):
    def __init__(self, control_freq: int, balance_passive_force: bool = True, fix_root_link=True, camera_pose: Pose = Pose([0.0, 0.0, 0.65], [1,0,0,0])) -> None:
        urdf_path, urdf_tool = panda_hand()

        super().__init__(control_freq, urdf_path, {}, balance_passive_force, fix_root_link)
        joints = urdf_tool.all_joints.values()
        self.gripper_joint_names = [
            "panda_finger_joint1",
            "panda_finger_joint2",
        ]
        self.gripper_stiffness = 2.5e4
        self.gripper_damping = 1e3
        self.gripper_force_limit = 1e8
        self.joint_names = ["joint_x", "joint_y", "joint_z","joint_roll", "joint_pitch", "joint_yaw"]

        self.camera_pose = camera_pose
    
    def _post_load(self, world):
        import warnings
        scene = world._scene

        if not scene.physx_system.config.enable_tgs:
            warnings.warn(
                "TGS is not enabled in scene. TGS is recommended for simulating loop joints."
            )

        # if scene.physx_system.config.solver_iterations < 15:
        #     warnings.warn(
        #         f"Solver iteration ({scene.physx_system.config.solver_iterations}) of this sceen is probably too small for simulating Franka gripper"
        #     )
        self.robot = self.articulation
        # state = self._get_state()
        self.root_init_pose = Pose([0.0, 0.0, 1.4], [1, 0, 0, 0])
        self.robot.set_pose(self.root_init_pose)
        self.set_qpos(np.array([0, 0, 0, 0, 0, 0, 0.039, 0.039]))
        self._setup_controller()

    def _setup_controller(self):
        qlimits = self.articulation.get_qlimits()
        self.arm_lower_limit = qlimits[0]
        self.arm_upper_limit = qlimits[1]
        
        # register gripper controller
    
        self.register_controller(
            'arm', PDJointPosController(
                PDJointPosConfig(
                    lower=[-3.14] * len(self.joint_names),
                    upper=[3.14] * len(self.joint_names),
                    stiffness=3.5e3,#3e4,
                    damping=2e2,#1.6e3,
                    friction=1e-1,
                    force_limit=1e6,
                ), 
                self, self.joint_names
            )
        )
        
        self.register_controller(
            'gripper', MimicPDJointPosController(
                PDJointPosConfig(
                    -0.01,
                    0.04,
                    stiffness=self.gripper_stiffness,
                    damping=self.gripper_damping,
                    force_limit=self.gripper_force_limit,
                    normalize_action=False,
                ), 
                self, self.gripper_joint_names
            )
        )

    def get_ros_plugins(self):
        from robot_lab.sim.ros_plugins.ros_plugin import ArmServo
        return [ArmServo(self.controllers['arm'])]
    
    # def get_proprioception(self):
    #     state = self._get_state()
    #     state['robot_root_pose'] = np.concatenate([state['robot_root_pose'].p, state['robot_root_pose'].q])
    #     return state

    def get_sensors(self):
        # self.lidar = self.build_lidar(base='robot/rplidar_link')

        from robot_lab.sim.sensors.depth_camera import StereoDepthCamera, StereoDepthCameraConfig, CameraV2, CameraConfig
        import transforms3d
        quat = transforms3d.euler.euler2quat(0, np.pi/4.8, 0, axes='rxyz')        
        # self.depth = StereoDepthCamera(StereoDepthCameraConfig(p=(0.2, 0, 0.05), base=f'robot/base_link'))
        # self.realsense_depth =  CameraV2(CameraConfig(p=(0.739, -0.30, 0.865),q=( 0.6830127, 0.1830127, 0.6830127, -0.1830127), base=f'robot/panda_link0')) 
        # single object on the ground: -0.535, 0.0, 0.7
        # cluttered scene: -0.535, 0.0, 1.2       
        self.camera_pose = Pose(p = [-0.535, 0.0, 1.2], q = quat)
        self.realsense_depth = StereoDepthCamera(StereoDepthCameraConfig(p=self.camera_pose.p,q=self.camera_pose.q,camera_type="D415"))
        
        # self.realsense_depth2 = StereoDepthCamera(StereoDepthCameraConfig(p=(0.739, 0.30, 0.865),q=( 0.6830127, 0.1830127, 0.6830127, -0.1830127), base=f'robot/panda_link0'))
        return {
            # 'realsense_depth': self.realsense_depth, # self.realsense_depth,
        }

    import numpy
    
    def set_qpos(self, qpos:numpy.ndarray) -> None: 
        self.robot.set_qpos(qpos)

    def gen_pcd(self, n=1000):
        from robot_lab.utils.sapien_utils import get_actor_mesh
        points = []
        for actor in self._actors:
            if get_rigid_dynamic_component(actor) is None:
                continue
            mesh = get_actor_mesh(actor)
            if mesh is None:
                continue
            points.append(mesh.sample(n))
        return np.concatenate(points, axis=0)

    @property
    def ee_name(self):
        return 'panda_hand'

    @property
    def base_name(self):
        return 'panda_hand'
    