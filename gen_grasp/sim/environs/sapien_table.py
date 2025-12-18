from typing import Dict, TYPE_CHECKING, Optional, Sequence
import sapien.core as sapien
import numpy as np
from ..environ import EnvironBase, SimulatorBase, EnvironConfig
from .maze import MazeGame
from .maze.utils import get_maze_env_obs
from robotics import Pose
from typing import Tuple, Optional, Dict, cast, List

class TableConfig(EnvironConfig):
    size: float = 1.5
    height: float = 0.5
    thickness: float = 0.1
    color: tuple = (0.8, 0.6, 0.4, 1.0)
    name: str = 'table'
    pose: Pose = Pose(p=[0, 0, 0.6], q=[0, 0, 0, 1])

class TableEnv(EnvironBase):
    def __init__(
        self, config: Optional[TableConfig] = None,
    ):
        self.config = config or TableConfig()
        self.base_pose = Pose(p=self.config.p, q=self.config.q)
        z_pose = self.config.height + self.config.thickness
        self.config.pose.p[2] = z_pose
        self._actors: List[sapien.Entity] = []

    def _load(self, world: SimulatorBase):
        self.create_table(world)
    
    def create_table(self, world: SimulatorBase):
        """Create a table in the given scene at the specified pose."""
        scene = world._scene
        builder = scene.create_actor_builder()
        
        # Set the render material
        render_material = sapien.render.RenderMaterial()
        render_material.set_base_color(self.config.color)
        render_material.set_roughness(0.5)
        render_material.set_metallic(0.0)

        # Tabletop
        tabletop_pose = sapien.Pose([0., 0., -self.config.thickness / 2])  # Adjust for top surface's z to be at 0
        tabletop_half_size = [self.config.size / 2, self.config.size / 2, self.config.thickness / 2]
        builder.add_box_collision(pose=tabletop_pose, half_size=tabletop_half_size)
        builder.add_box_visual(pose=tabletop_pose, half_size=tabletop_half_size, material=render_material)
        
        # Table legs
        for i in [-1, 1]:
            for j in [-1, 1]:
                leg_x = i * (self.config.size / 2 - self.config.thickness / 2)
                leg_y = j * (self.config.size / 2 - self.config.thickness / 2)
                table_leg_pose = sapien.Pose([leg_x, leg_y, -self.config.height / 2 - self.config.thickness / 2])
                table_leg_half_size = [self.config.thickness / 2, self.config.thickness / 2, self.config.height / 2]
                builder.add_box_collision(pose=table_leg_pose, half_size=table_leg_half_size)
                builder.add_box_visual(pose=table_leg_pose, half_size=table_leg_half_size, material=render_material)

        table = builder.build_static(name=self.config.name)
        table.set_pose(self.config.pose)
        return table
        

    def _get_state(self):
        raise NotImplementedError

    def _set_state(self, state):
        raise NotImplementedError

    def _get_sapien_entity(self):
        return self._actors