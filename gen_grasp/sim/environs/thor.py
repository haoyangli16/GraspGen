import logging
logging.warning("Thor env requires properly setup the ASSET dirs for ManiSkill2, see realbot/sim/environs/maniskill2_patch.py")
import os
import os.path as osp
import json
import sapien
from sapien import physx

import transforms3d
from typing import Tuple, Optional, Dict, List, Union
from pathlib import Path
from dataclasses import field
import sapien
import numpy as np
from robotics.sim.entity import SimulatorBase
from ..environ import EnvironBase, EnvironConfig
from gen_mobile_grasp.utils.path import PACKAGE_ASSET_DIR
from robotics.utils.sftp import download_if_not_exists
from . import maniskill2_patch
from mani_skill2.envs.scenes.base_env import SceneDataset, HSSDSceneAdapter, DATASET_CONFIG_DIR, SceneConfig, SceneManipulationEnv, ASSET_DIR, SCENE_SOURCE_TO_DATASET


class ThorEnvConfig(EnvironConfig):
    convex_decomposition: str = "coacd"
    scene_datasets: List[str] = field(default_factory=lambda: ["ArchitecTHOR"])
    index: int = 0


class ThorEnv(EnvironBase):
    config: ThorEnvConfig
    has_ground = True
    def __init__(self, config: ThorEnvConfig | None = None):
        config = config or ThorEnvConfig()
        super().__init__(config)
        print(os.path.abspath(os.path.join(PACKAGE_ASSET_DIR, '../../third_party/ManiSkill3/data/scene_datasets')))

        download_if_not_exists(os.path.join(PACKAGE_ASSET_DIR, '../../third_party/ManiSkill3/data/scene_datasets'), 'scene_datasets')

        self.scene_configs = []

        for scene_dataset in config.scene_datasets:
            dataset_path = SCENE_SOURCE_TO_DATASET[scene_dataset].metadata_path
            with open(osp.join(DATASET_CONFIG_DIR, dataset_path)) as f:
                scene_jsons = json.load(f)["scenes"]
            self.scene_configs += [SceneConfig(config_file=scene_json, source=scene_dataset) for scene_json in scene_jsons]


    def _load(self, world: SimulatorBase):
        print('load thor env')
        scene_cfg: SceneConfig = self.scene_configs[self.config.index]

        dataset = SCENE_SOURCE_TO_DATASET[scene_cfg.source]
        scene_adapter = dataset.adapter(convex_decomposition=self.config.convex_decomposition) # get adapter to adapt scene metadata from this source
        with open(osp.join(dataset.dataset_path, scene_cfg.config_file), "rb") as f:
            config_file = json.load(f)
        scene_adapter.create_ms2_scene(config_file, world._scene)
        self.scene_objects = scene_adapter.get_scene_objects()

    
    def _get_sapien_entity(self) -> List[sapien.Entity | physx.PhysxArticulation]:
        return self.scene_objects