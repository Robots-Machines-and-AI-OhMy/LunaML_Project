"""
Primary Author: Johnny Caulder
"""


import math
from pathlib import Path

import numpy as np
import torch
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics.mjwarp_solver import MJWarpSolver
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from .ArenaAssets import TERRAIN_NX, TERRAIN_NY, TERRAIN_STEP


ROVER_USD = Path(__file__).with_name("assets") / "lunabot_2627" / "Lunabot2627.usda"
ZED_WIDTH, ZED_HEIGHT = 672, 376
ZED_FOCAL_MM = 2.1
ZED_PITCH_DEG = 15
ZED_POSITION = (0.38, 0.0, 0.50)
vertical_aperture = 2 * ZED_FOCAL_MM * math.tan(math.radians(35))
ZED_APERTURE_MM = (vertical_aperture * ZED_WIDTH / ZED_HEIGHT, vertical_aperture)


@configclass
class RoverSceneCfg(InteractiveSceneCfg):
    # Light for optical camera
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0),
    )

    # Use our model for the rover
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(ROVER_USD)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(-2.75, -1.55, 0.12)),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=[".*_joint"],
                stiffness=0.0,
                damping=25.0,
                joint_effort_limit=30.0,
                joint_velocity_limit=30.0,
            )
        },
    )

    # Define optical camera in isaaclab wiht 10hz rate
    camera = CameraCfg(
        renderer_cfg=NewtonWarpRendererCfg(use_cuda_graph=False),
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/front_camera",
        update_period=0.1,
        update_latest_camera_pose=True,
        height=ZED_HEIGHT,
        width=ZED_WIDTH,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=ZED_FOCAL_MM,
            horizontal_aperture=ZED_APERTURE_MM[0],
            vertical_aperture=ZED_APERTURE_MM[1],
            clipping_range=(0.1, 100.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=ZED_POSITION,
            rot=(
                0.0,
                math.sin(math.radians(ZED_PITCH_DEG / 2)),
                0.0,
                math.cos(math.radians(ZED_PITCH_DEG / 2)),
            ),
            convention="world",
        ),
    )


# Helper just to add an asset to scene
def add_asset(cfg, name, spawn, position):
    setattr(cfg, name, AssetBaseCfg(
        prim_path=f"/World/{name}", spawn=spawn,
        init_state=AssetBaseCfg.InitialStateCfg(pos=position),
    ))


def create_rover_scene(arena, rocks, num_envs):
    cfg = RoverSceneCfg(num_envs=num_envs, env_spacing=0.0)
    width, length = TERRAIN_NX * TERRAIN_STEP, TERRAIN_NY * TERRAIN_STEP
    # Add a ground collision plane
    ground = sim_utils.UsdFileCfg(usd_path=str(arena / "ArenaTerrain.usda"))
    add_asset(cfg, "Ground", ground, (0, 0, 0))
    # Add boulder hazards
    for index, (x, y, _, _) in enumerate(rocks, 1):
        rock = sim_utils.UsdFileCfg(usd_path=str(arena / f"Rock{index}.usda"))
        add_asset(cfg, f"rock_{index}", rock, (x, y, 0))
    walls = (
        (-width / 2, 0, (0.15, length + 0.3, 1.0)),
        (width / 2, 0, (0.15, length + 0.3, 1.0)),
        (0, -length / 2, (width, 0.15, 1.0)),
        (0, length / 2, (width, 0.15, 1.0)),
    )
    for index, (x, y, size) in enumerate(walls):
        wall = sim_utils.CuboidCfg(
            size=size, visible=False, collision_props=sim_utils.CollisionPropertiesCfg(),
        )
        add_asset(cfg, f"platform_wall_{index}", wall, (x, y, 0.35))
    return cfg


class CpuMJWarpSolver(MJWarpSolver):
    # Read native MuJoCo contacts directly on CPU.
    contact_sensors = False

    @classmethod
    def create_contacts(cls, cfg, solver):
        if not cfg.use_mujoco_cpu or not cfg.use_mujoco_contacts:
            raise ValueError("CPU rover requires native MuJoCo CPU contacts.")
        return None


# Count a crater entry when a wheel is within 80% of the radius from the center.
# The other three wheels can hold up the chassis, so the wheel may never touch the bowl.
CRATER_ENTRY_FRACTION = 0.8


class RoverHazards:
    def __init__(self, sim, craters=()):
        """`craters` holds (x, y, width, depth) tuples from the scene layout."""
        self.solver = sim.physics_manager.backend.solver
        labels = self.solver.model.shape_label
        mapping = self.solver.mjc_geom_to_newton_shape.numpy()
        self.geom_kind = np.zeros_like(mapping)
        wheel_geoms = set()
        for world, geom in zip(*np.nonzero(mapping >= 0)):
            label = labels[mapping[world, geom]]
            if "/Robot/" in label:
                self.geom_kind[world, geom] = 1
                if "/wheel_" in label:
                    wheel_geoms.add(int(geom))
            elif label.startswith("/World/rock_"):
                self.geom_kind[world, geom] = 2
            elif label.startswith("/World/platform_wall_"):
                self.geom_kind[world, geom] = 4
        self.wheel_geoms = sorted(wheel_geoms)

        # Setting up isaaclab rendering with craters
        device = "cpu"
        if not self.solver.use_mujoco_cpu:
            data = self.solver.mjw_data
            device = data.contact.geom.device.alias
            self.device_kinds = torch.as_tensor(self.geom_kind, device=device)
            self.contact_slots = torch.arange(data.naconmax, device=device)
        craters = torch.tensor(craters, dtype=torch.float32, device=device).reshape(-1, 4)
        self.crater_centers = craters[:, :2]
        self.crater_entry_radius = craters[:, 2] / 2 * CRATER_ENTRY_FRACTION
        self.wheel_index = torch.tensor(self.wheel_geoms, device=device)

    def _in_crater(self, geom_xpos):
        """geom_xpos is (worlds, geoms, 3); returns a per-world flag."""
        wheels = geom_xpos[:, self.wheel_index, :2]
        offsets = wheels[:, :, None, :] - self.crater_centers
        inside = torch.linalg.vector_norm(offsets, dim=-1) < self.crater_entry_radius
        return inside.flatten(1).any(dim=1)

    def sample(self):
        """Return per-rover flags for boulder, crater, and wall events, in that order."""
        if self.solver.use_mujoco_cpu:
            mj_data = self.solver.mj_data
            contacts = mj_data.contact
            kinds = self.geom_kind[0, contacts.geom]
            touching = (kinds == 1).any(axis=1) & (contacts.dist <= 0)
            boulder = touching & (kinds == 2).any(axis=1)
            wall = touching & (kinds == 4).any(axis=1)
            crater = self._in_crater(torch.as_tensor(mj_data.geom_xpos, dtype=torch.float32)[None])
            return torch.tensor([[boulder.any(), bool(crater[0]), wall.any()]], dtype=torch.bool)

        # Setting all hazard flags for simulation
        data = self.solver.mjw_data
        contacts = data.contact
        worlds = wp.to_torch(contacts.worldid).long().clamp(0, data.nworld - 1)
        geoms = wp.to_torch(contacts.geom).long()
        kinds = self.device_kinds[worlds[:, None], geoms.clamp(0, self.geom_kind.shape[1] - 1)]
        active = self.contact_slots < wp.to_torch(data.nacon)
        valid_pair = ((geoms >= 0) & (geoms < self.geom_kind.shape[1])).all(dim=1)
        touching = active & valid_pair & (kinds == 1).any(dim=1) & (wp.to_torch(contacts.dist) <= 0)
        boulder = touching & (kinds == 2).any(dim=1)
        wall = touching & (kinds == 4).any(dim=1)
        flags = torch.stack((boulder, wall), dim=1).int()
        counts = flags.new_zeros((data.nworld, flags.shape[1]))
        counts.index_add_(0, worlds, flags)
        boulder, wall = (counts > 0).unbind(dim=1)
        crater = self._in_crater(wp.to_torch(data.geom_xpos))
        return torch.stack((boulder, crater, wall), dim=1)
