"""
Primary Author: Jason Dexter
"""
import torch
import torch.nn as nn

from Simulation.RoverSimulation import CAMERA_IMAGE_SIZE


MAP_CELL = 0.05            # meters per cell
MAP_HALF_EXTENT = 8.5      # the stored grid covers +-this many meters around the arena centre
MAP_WINDOW = 128           # cells per side of the window given to the policy (6.4 m)
MAP_WINDOW_AHEAD = 0.8     # window centre this far ahead of the rover, so it sees 4 m ahead and 2.4 m behind
MAP_RANGE = 5.0            # meters; farther depth is too coarse to place reliably
HEIGHT_THRESHOLD = 0.06    # meters above or below the ground plane to count as raised or sunken
MAP_CHANNELS = 3           # seen, raised, sunken

_CELLS = int(round(2 * MAP_HALF_EXTENT / MAP_CELL))


def _rotate(quat, vectors):
    """Rotate (N, P, 3) vectors by (N, 4) quaternions stored as (x, y, z, w)."""
    q, w = quat[:, None, :3], quat[:, None, 3:]
    t = 2 * torch.cross(q.expand_as(vectors), vectors, dim=-1)
    return vectors + w * t + torch.cross(q.expand_as(t), t, dim=-1)


class LocalMaps:
    def __init__(self, numRovers, device):
        # Stored as (channel, rover, y, x) so each channel flattens to a contiguous view.
        self.grid = torch.zeros((MAP_CHANNELS, numRovers, _CELLS, _CELLS), dtype=torch.uint8, device=device)
        # Rover-frame offsets of the window cells: row 0 is farthest ahead, column 0 is farthest left.
        index = (torch.arange(MAP_WINDOW, device=device) + 0.5 - MAP_WINDOW / 2) * MAP_CELL
        self.windowForward = (MAP_WINDOW_AHEAD - index)[:, None].expand(MAP_WINDOW, MAP_WINDOW)
        self.windowLeft = (-index)[None, :].expand(MAP_WINDOW, MAP_WINDOW)
        self.pixels = None

    def clear(self, envIds):
        self.grid[:, envIds] = 0

    def integrate(self, camera, depth, origins, envMask):
        """Add the current depth frame of the rovers in envMask. depth is (N, H, W) meters."""
        if not envMask.any():
            return
        numRovers, height, width = depth.shape
        if self.pixels is None:
            v, u = torch.meshgrid(
                torch.arange(height, device=depth.device),
                torch.arange(width, device=depth.device),
                indexing="ij",
            )
            # Rays leave through pixel centers, half a pixel in from each index.
            self.pixels = (u.reshape(-1) + 0.5, v.reshape(-1) + 0.5)
        u, v = self.pixels
        K = camera.data.intrinsic_matrices.torch
        fx, fy, cx, cy = K[:, 0, 0, None], K[:, 1, 1, None], K[:, 0, 2, None], K[:, 1, 2, None]
        d = depth.reshape(numRovers, -1)
        # Camera frame in ROS convention: x right, y down, z forward along the optical axis.
        points = torch.stack(((u - cx) / fx * d, (v - cy) / fy * d, d), dim=-1)
        cameraPosition = camera.data.pos_w.torch.clone()
        cameraPosition[:, :2] -= origins  # origins are (N, 2): each world's x, y offset
        points = _rotate(camera.data.quat_w_ros.torch, points) + cameraPosition[:, None]
        valid = torch.isfinite(d) & (d > 0) & (d <= MAP_RANGE) & envMask[:, None]
        ix = ((points[..., 0] + MAP_HALF_EXTENT) / MAP_CELL).floor().long()
        iy = ((points[..., 1] + MAP_HALF_EXTENT) / MAP_CELL).floor().long()
        valid &= (ix >= 0) & (ix < _CELLS) & (iy >= 0) & (iy < _CELLS)
        rover = torch.arange(numRovers, device=depth.device)[:, None].expand_as(ix)
        flat = (rover * _CELLS + iy) * _CELLS + ix
        z = points[..., 2]
        for channel, mask in enumerate((
            valid,
            valid & (z > HEIGHT_THRESHOLD),
            valid & (z < -HEIGHT_THRESHOLD),
        )):
            self.grid[channel].view(-1)[flat[mask]] = 255

    def window(self, position, heading, origins):
        """Rover-centred, heading-aligned window: (N, 3, MAP_WINDOW, MAP_WINDOW) uint8."""
        c, s = heading.cos()[:, None, None], heading.sin()[:, None, None]
        x = (position[:, 0] - origins[:, 0])[:, None, None] + self.windowForward * c - self.windowLeft * s
        y = (position[:, 1] - origins[:, 1])[:, None, None] + self.windowForward * s + self.windowLeft * c
        # grid_sample's normalized coordinates: -1..1 across the stored grid (x along width, y along height).
        sample = torch.stack((x, y), dim=-1) / MAP_HALF_EXTENT
        grid = self.grid.permute(1, 0, 2, 3).float()
        window = torch.nn.functional.grid_sample(
            grid, sample, mode="nearest", padding_mode="zeros", align_corners=False,
        )
        return window.to(torch.uint8)


NAVIGATION_FEATURES = 6


class MapObservations:
    def __init__(self, origins):
        self.origins = origins[:, :2]
        self.maps = LocalMaps(len(origins), origins.device)
        self.frame_angle = origins.new_zeros(len(origins))
        self.frame_offset = origins.new_zeros((len(origins), 2))

    def reset(self, ids, generator=None):
        self.maps.clear(ids)
        self.frame_angle[ids] = self.frame_angle[ids].uniform_(-torch.pi, torch.pi, generator=generator)
        self.frame_offset[ids] = self.frame_offset[ids].uniform_(-5, 5, generator=generator)

    def observe(self, robot, camera, goals, active):
        rgb = camera.data.output["rgb"].torch.permute(0, 3, 1, 2)
        depth = camera.data.output["distance_to_image_plane"].torch.permute(0, 3, 1, 2)
        valid = torch.isfinite(depth) & (depth >= 0.3) & (depth <= 20.0)
        nearness = 1 - (depth.clamp(0.3, 5.0) - 0.3) / (5.0 - 0.3)
        encoded = torch.where(valid, (1 + 254 * nearness) / 255, 0.0)
        rgb = nn.functional.adaptive_avg_pool2d(rgb.float(), CAMERA_IMAGE_SIZE).round().to(torch.uint8)
        encoded = nn.functional.adaptive_max_pool2d(encoded, CAMERA_IMAGE_SIZE).half()

        position = robot.data.root_pos_w.torch[:, :2]
        yaw = robot.data.heading_w.torch
        self.maps.integrate(camera, torch.where(valid, depth, 0.0)[:, 0], self.origins, active)
        local_map = self.maps.window(position, yaw, self.origins)
        dx, dy = (goals - position).unbind(dim=1)
        goal = torch.stack((dx * yaw.cos() + dy * yaw.sin(), -dx * yaw.sin() + dy * yaw.cos()), dim=1)
        x, y = position.unbind(dim=1)
        cos_frame, sin_frame = self.frame_angle.cos(), self.frame_angle.sin()
        map_position = torch.stack((x * cos_frame - y * sin_frame, x * sin_frame + y * cos_frame), dim=1)
        map_position += self.frame_offset
        distance = torch.linalg.vector_norm(goal, dim=1, keepdim=True)
        navigation = torch.cat((
            map_position * 0.1, goal / distance.clamp_min(1e-3), distance * 0.2, distance.clamp(max=1.0),
        ), dim=1)
        return rgb, encoded, local_map, navigation
