from robot_lab.sim import Simulator, SimulatorConfig, CameraConfig
from sapien import physx, Entity
import mplib
# from mplib.planning_world import (
#     PlanningWorld,
#     WorldCollisionResult,
#     WorldDistanceResult,
# )

# from mplib.sapien_utils.conversion import SapienPlanningWorld

'''
class CollisionChecker_LHY:
    """
    check the collision between the robot and the object

    Args:
    - sim: the simulator
    """
    def __init__(self, sim: Simulator):
        self.sim = sim
        self.articulation = sim.robot.articulation
        self.move_group = self.articulation.name
        self.sapien_planning_world = SapienPlanningWorld(sim._scene, planned_articulation_names=[self.move_group]) 
        # self._setup_planner(sim)

    def check_collision(self, object, articulation) -> list[WorldCollisionResult]:
        # Set the gripper to the target pose
        ret = self.sapien_planning_world.check_collision(object, articulation)
        # print(f"Collision: {ret}")
        return ret
    
    def _setup_planner(self, sim: Simulator):
        self.planner = mplib.Planner(
            urdf=sim.robot.get_urdf_path(),
            srdf=sim.robot.get_srdf_path(),
            user_link_names=sim.robot.robot_link_ids,
            user_joint_names=sim.robot.robot_joint_names,
            move_group=self.move_group,
            joint_vel_limits=[0.5] * sim.robot.dof-2,
            joint_acc_limits=[0.5] * sim.robot.dof-2)
    
    def update(self,update_attached_object: bool = True):
        self.sapien_planning_world.update_from_simulation(update_attached_object)


    def distance_to_collision(self, object: Entity, articulation) -> list[WorldDistanceResult]:
        dist = self.sapien_planning_world.distance_to_collision(object, articulation)
        return dist.min_distance
'''

import mplib
# from mplib.sapien_utils.utils import get_planning_world, update_planning_world, convert_sapien_col_shape, PlanningWorld
from mplib import Pose
from mplib import PlanningWorld
from mplib.collision_detection import WorldCollisionResult, WorldDistanceResult
import numpy as np
from typing import cast, Any, Optional
from mplib.collision_detection import fcl
from transforms3d.euler import euler2quat
from mplib.collision_detection.fcl import Box, Capsule, CollisionObject, Convex, Cylinder, CollisionResult
from sapien import Scene, Entity
from sapien.physx import PhysxArticulation, PhysxRigidBaseComponent, PhysxArticulationLinkComponent
from sapien import Pose

from sapien.physx import (
    PhysxArticulation,
    PhysxArticulationLinkComponent,
    PhysxCollisionShape,
    PhysxCollisionShapeBox,
    PhysxCollisionShapeCapsule,
    PhysxCollisionShapeConvexMesh,
    PhysxCollisionShapeCylinder,
    PhysxCollisionShapePlane,
    PhysxCollisionShapeSphere,
    PhysxCollisionShapeTriangleMesh,
    PhysxRigidBaseComponent,
)

# update articulation

def shape2col_obj(shape):
    # shape = shapes[0]
    #if isinstance(component, PhysxArticulationLinkComponent):  # articulation link
    #    pose = shape.local_pose
    #else:
    #    pose = component.entity.pose * shape.local_pose
    if isinstance(shape, PhysxCollisionShapeBox):
        collision_geom = Box(side=shape.half_size * 2)
    elif isinstance(shape, PhysxCollisionShapeConvexMesh):
        # assert np.allclose(
        #     shape.scale, 1.0
        # ), f"Not unit scale {shape.scale}, need to rescale vertices?"

        collision_geom = Convex(vertices=shape.vertices * shape.scale, faces=shape.triangles)

    elif isinstance(shape, PhysxCollisionShapeCapsule) or isinstance(shape, PhysxCollisionShapeCylinder):
        raise NotImplementedError("Capsule requires a different implementation.")
    elif isinstance(shape, PhysxCollisionShapePlane):
        raise NotImplementedError(
            "Support for Plane collision is not implemented yet in mplib, "
            "need fcl::Plane"
        )
    elif isinstance(shape, PhysxCollisionShapeSphere):
        raise NotImplementedError(
            "Support for Sphere collision is not implemented yet in mplib, "
            "need fcl::Sphere"
        )
    elif isinstance(shape, PhysxCollisionShapeTriangleMesh):
        # NOTE: see mplib.fcl.Triangle
        raise NotImplementedError(
            "Support for TriangleMesh collision is not implemented yet."
        )
    else:
        raise TypeError(f"Unknown shape type: {type(shape)}")

    return CollisionObject(collision_geom, Pose())


class CollisionShape:
    def __init__(self, shape: PhysxCollisionShape, local_pose: Pose, fcl_col_obj: Any, entity: Optional[Entity] = None) -> None:
        self.shape = shape
        self.local_pose = local_pose
        self.fcl_col_obj = fcl_col_obj
        self.entity = entity

class CollisionChecker:
    def __init__(self) -> None:
        self.planning_world = PlanningWorld([], [])
        self.col_shapes: dict[str, list[CollisionShape]] = {}

    def add_entity(self, entity: Entity):
        if entity.name in self.col_shapes:
            return
        component = entity.find_component_by_type(PhysxRigidBaseComponent)
        assert (
            component is not None
        ), f"No PhysxRigidBaseComponent found in {entity.name}: {entity.components=}"

        component = cast(PhysxRigidBaseComponent, component)
        shapes = component.collision_shapes

        assert len(shapes) > 0, "No collision shapes found in entity"

        col_shape: list[CollisionShape] = []
        for idx, shape in enumerate(shapes):
            shape.local_pose
            col_obj = shape2col_obj(shape)
            name = entity.name + f"_{idx}"
            self.planning_world.add_object(name, col_obj)
            col_obj = self.planning_world.get_object(name)
            col_shape.append(CollisionShape(shape, shape.local_pose, col_obj, entity))
        self.col_shapes[entity.name] = col_shape

            
    def update_entity(self, name: str, pose: Optional[Pose]=None):
        for shape in self.col_shapes[name]:
            pose = pose or (shape.entity.get_pose() if shape.entity else None)
            # shape.local_pose = pose
            assert pose is not None, f"Pose is None for {name}"
            pose = pose * shape.local_pose
            shape.fcl_col_obj.set_transformation(
                np.hstack((pose.p, pose.q))
            )
    def add_link(self, link: PhysxArticulationLinkComponent):
        shapes = link.collision_shapes
        assert len(shapes) > 0, "No collision shapes found in link"
        
        col_shape: list[CollisionShape] = []
        for idx, shape in enumerate(shapes):
            col_obj = shape2col_obj(shape)
            name = link.entity.name + f"_{idx}"
            self.planning_world.add_object(name, col_obj)
            col_obj = self.planning_world.get_object(name)
            col_shape.append(CollisionShape(shape, shape.local_pose, col_obj, link.entity))
        self.col_shapes[link.entity.name] = col_shape

    def del_link(self, link: PhysxArticulationLinkComponent):
        if link.entity.name in self.col_shapes:
            for idx, shape in enumerate(self.col_shapes[link.entity.name]):
                name = link.entity.name + f"_{idx}"
                self.planning_world.remove_object(name)  
            del self.col_shapes[link.entity.name]

    def del_entity(self, entity: Entity):
        if entity.name in self.col_shapes:
            for idx, shape in enumerate(self.col_shapes[entity.name]):
                name = entity.name + f"_{idx}"
                self.planning_world.remove_object(name)
            del self.col_shapes[entity.name]
    
    def del_name(self, name: str):
        if name in self.col_shapes:
            for shape in self.col_shapes[name]:
                self.planning_world.remove_object(shape.entity.name)
            del self.col_shapes[name]
            
    def collide(self, A: str, B: str):
        """
        Args:
        - A: entity name
        - B: entity name

        Returns:
        - distance: float
        - contacts: list[CollisionResult]
        """
        A_shapes = self.col_shapes[A]
        B_shapes = self.col_shapes[B]
        contacts: list[CollisionResult] = []
        distance = np.inf
        for A_shape in A_shapes:
            for B_shape in B_shapes:
                result = fcl.collide(A_shape.fcl_col_obj, B_shape.fcl_col_obj)
                contacts += result.get_contacts()
                result = fcl.distance(A_shape.fcl_col_obj, B_shape.fcl_col_obj)
                distance = min(distance, result.min_distance)
        return distance, contacts

    def update_world(self):
        for name in self.col_shapes:
            self.update_entity(name)
