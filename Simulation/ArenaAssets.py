"""
Primary Author: Johnny Caulder
"""

import math
import random

import numpy as np


# Bounds for placing obstacles and choosing goals.
ARENA_WIDTH = 6.88
ARENA_LENGTH = 5.00
X_MIN, X_MAX = -ARENA_WIDTH / 2, ARENA_WIDTH / 2
Y_MIN, Y_MAX = -ARENA_LENGTH / 2, ARENA_LENGTH / 2
TERRAIN_STEP = 0.06  # Base grid spacing in meters.
TERRAIN_NX, TERRAIN_NY = 168, 134
# The 6 cm grid is used for collision. Subdivide visible crater cells to 1 cm.
CRATER_VISUAL_SUBDIVISIONS = 6
VISUAL_GROUND_EXTENT = 50.0  # Render-only ground extends past the collision boundary.
START_ZONE_SIZE = 2.00         # 2 m x 2 m, bottom-left corner
START_ZONE = (X_MIN, X_MIN + START_ZONE_SIZE, Y_MIN, Y_MIN + START_ZONE_SIZE)

BOULDER_COUNT_RANGE = (3, 6)
CRATER_COUNT_RANGE = (3, 6)
BOULDER_DIAMETER_RANGE = (0.2711, 0.4289)  # meters
BOULDER_HEIGHT_RANGE = (0.10, 0.50)        # meters
CRATER_WIDTH_RANGE = (0.40, 0.50)          # meters
CRATER_DEPTH_RANGE = (0.40, 0.50)          # meters

OBSTACLE_GAP = 0.30       # min free space between any two obstacles (m)
START_CLEARANCE = 0.10    # extra free space around the starting zone (m)
EDGE_MARGIN = 0.05        # keep obstacles fully inside the arena (m)

ROCK_SHAPE_COUNT = 50


def _generate_layout(seed):
    rng = random.Random(seed)
    # Sample shapes separately so changing their appearance leaves the layout intact.
    shape_rng = random.Random(seed ^ 0x5EED)
    n_craters = rng.randint(*CRATER_COUNT_RANGE)
    n_boulders = rng.randint(*BOULDER_COUNT_RANGE)
    sx0, sx1, sy0, sy1 = START_ZONE
    placed = []  # (x, y, radius)

    def place(radius):
        for _ in range(5000):
            x = rng.uniform(X_MIN + radius + EDGE_MARGIN, X_MAX - radius - EDGE_MARGIN)
            y = rng.uniform(Y_MIN + radius + EDGE_MARGIN, Y_MAX - radius - EDGE_MARGIN)
            m = radius + START_CLEARANCE
            if sx0 - m <= x <= sx1 + m and sy0 - m <= y <= sy1 + m:
                continue
            if any(math.hypot(x - px, y - py) < radius + pr + OBSTACLE_GAP for px, py, pr in placed):
                continue
            placed.append((x, y, radius))
            return x, y
        raise RuntimeError("Could not place obstacles; relax the gap/count settings.")

    # Add craters/boulders
    craters = []
    for _ in range(n_craters):
        width = rng.uniform(*CRATER_WIDTH_RANGE)
        depth = rng.uniform(*CRATER_DEPTH_RANGE)
        x, y = place(width / 2)
        craters.append((x, y, width, depth))

    boulders = []
    shapes = []  # (shape_id, yaw)
    for _ in range(n_boulders):
        diameter = rng.uniform(*BOULDER_DIAMETER_RANGE)
        height = rng.uniform(*BOULDER_HEIGHT_RANGE)
        x, y = place(diameter / 2)
        boulders.append((x, y, diameter, height))
        shapes.append((shape_rng.randrange(ROCK_SHAPE_COUNT), shape_rng.uniform(0.0, 2 * math.pi)))
    return craters, boulders, shapes


def _write_terrain_usd(path, craters):
    step = TERRAIN_STEP
    nx, ny = TERRAIN_NX, TERRAIN_NY
    x0, y0 = -nx * step / 2, -ny * step / 2

    def surface(x, y):
        z = 0.0
        for cx, cy, width, depth in craters:
            r = math.hypot(x - cx, y - cy)
            radius = width / 2
            if r < radius:
                t = r / radius
                z = min(z, -depth * (1 - t * t) ** 2)
        return x, y, z

    visible = _terrain_faces(surface, x0, y0, step, step, nx, ny, CRATER_VISUAL_SUBDIVISIONS)
    # Each collision triangle becomes one convex solid.
    pieces = _terrain_faces(surface, x0, y0, step, step, nx, ny, 1)
    bottom = -max((depth for _, _, _, depth in craters), default=0.0) - 0.10
    _write_terrain_meshes(path, visible, pieces, bottom, -x0, -y0)


def _terrain_faces(surface, x0, y0, step_x, step_y, nx, ny, subdivisions):
    points = [surface(x0 + i * step_x, y0 + j * step_y) for j in range(ny + 1) for i in range(nx + 1)]
    stride = nx + 1
    faces = []
    fine_x, fine_y = step_x / subdivisions, step_y / subdivisions
    flat = np.zeros((ny, nx), dtype=bool)
    for j in range(ny):
        for i in range(nx):
            a = j * stride + i
            b, c = a + 1, a + stride
            d = c + 1
            flat[j, i] = all(points[k][2] == 0.0 for k in (a, b, c, d))
            if not flat[j, i]:
                if subdivisions == 1:
                    faces.extend(([points[a], points[b], points[d]], [points[a], points[d], points[c]]))
                    continue
                for v in range(subdivisions):
                    for u in range(subdivisions):
                        x, y = x0 + i * step_x + u * fine_x, y0 + j * step_y + v * fine_y
                        sw, se = surface(x, y), surface(x + fine_x, y)
                        nw, ne = surface(x, y + fine_y), surface(x + fine_x, y + fine_y)
                        faces.extend(([sw, se, ne], [sw, ne, nw]))

    # Merge flat cells into rectangles to keep the CPU collider count low.
    for j in range(ny):
        for i in range(nx):
            if not flat[j, i]:
                continue
            end_i = i + 1
            while end_i < nx and flat[j, end_i]:
                end_i += 1
            end_j = j + 1
            while end_j < ny and flat[end_j, i:end_i].all():
                end_j += 1
            flat[j:end_j, i:end_i] = False
            rectangle = [points[k] for k in (
                j * stride + i, j * stride + end_i,
                end_j * stride + end_i, end_j * stride + i,
            )]
            faces.append(rectangle)
    return faces

# Needed to get the USD to load properly
def usd_header(name):
    return f"""#usda 1.0
(
    defaultPrim = "{name}"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "{name}" {{
"""


def write_mesh(file, name, points, faces, color=None, collision=None):
    file.write(f'    def Mesh "{name}"')
    if collision:
        file.write(' (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"])')
    file.write(' {\n        uniform token subdivisionScheme = "none"\n')
    if collision:
        file.write(f'        uniform token physics:approximation = "{collision}"\n')
        file.write('        bool physics:collisionEnabled = true\n')
    if color is None:
        file.write('        token visibility = "invisible"\n')
    else:
        file.write(f"        color3f[] primvars:displayColor = [{color}]\n")
    coords = ", ".join(f"({x:.5f}, {y:.5f}, {z:.5f})" for x, y, z in points)
    counts = ", ".join(str(len(face)) for face in faces)
    indices = ", ".join(str(index) for face in faces for index in face)
    file.write(f"        point3f[] points = [{coords}]\n")
    file.write(f"        int[] faceVertexCounts = [{counts}]\n")
    file.write(f"        int[] faceVertexIndices = [{indices}]\n    }}\n")


def write_surface(file, name, faces, shade):
    points, indices = [], []
    for face in faces:
        indices.append(range(len(points), len(points) + len(face)))
        points.extend(face)
    write_mesh(file, name, points, indices, color=(shade, shade, shade))


def _write_terrain_meshes(path, visible, pieces, bottom, ax, ay):
    surface_by_shade = {}
    for face in visible:
        depth = -sum(z for _, _, z in face) / len(face)
        band = round(8 * min(depth / CRATER_DEPTH_RANGE[0], 1.0))
        surface_by_shade.setdefault(band, []).append(face)

    e = VISUAL_GROUND_EXTENT
    ring = [
        [(-e, -e, 0), (e, -e, 0), (e, -ay, 0), (-e, -ay, 0)],
        [(-e, ay, 0), (e, ay, 0), (e, e, 0), (-e, e, 0)],
        [(-e, -ay, 0), (-ax, -ay, 0), (-ax, ay, 0), (-e, ay, 0)],
        [(ax, -ay, 0), (e, -ay, 0), (e, ay, 0), (ax, ay, 0)],
    ]
    with path.open("w", encoding="utf-8") as file:
        file.write(usd_header("Terrain"))
        for band, faces in surface_by_shade.items():
            write_surface(file, f"Surface_{band}", faces, round(0.18 - 0.14 * band / 8, 4))
        write_surface(file, "Surface_beyond", ring, 0.18)
        for index, top in enumerate(pieces):
            n = len(top)
            points = top + [(x, y, bottom) for x, y, _ in top]
            # Each prism has a top, a bottom, and two triangles per side.
            faces = []
            for k in range(1, n - 1):
                faces.extend([(0, k, k + 1), (n, n + k + 1, n + k)])
            for k in range(n):
                q = (k + 1) % n
                faces.extend([(k, n + k, n + q), (k, n + q, q)])
            write_mesh(file, f"TerrainPiece_{index}", points, faces, collision="convexHull")
        file.write("}\n")


_ICOSPHERE = None


def _icosphere(subdivisions=3):
    global _ICOSPHERE
    if _ICOSPHERE is not None:
        return _ICOSPHERE
    t = (1.0 + 5 ** 0.5) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
             (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [tuple(np.array(v, dtype=float) / np.linalg.norm(v)) for v in verts]
    for _ in range(subdivisions):
        cache, new_faces = {}, []

        def midpoint(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = (np.array(verts[a]) + np.array(verts[b])) / 2.0
                verts.append(tuple(m / np.linalg.norm(m)))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    _ICOSPHERE = (np.array(verts, dtype=float), np.array(faces, dtype=np.int64))
    return _ICOSPHERE


def _rock_unit_mesh(shape_id):
    rng = np.random.default_rng(10_000 + shape_id)
    dirs, faces = _icosphere()
    radius = np.ones(len(dirs))
    for _ in range(int(rng.integers(5, 11))):  # random bumps and dents
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        radius += rng.uniform(-0.30, 0.30) * np.exp(rng.uniform(2.0, 8.0) * (dirs @ axis - 1.0))
    radius *= 1.0 + rng.uniform(-0.04, 0.04, size=len(dirs))  # fine roughness
    points = dirs * np.clip(radius, 0.5, None)[:, None]
    points *= rng.uniform(0.80, 1.20, size=3)  # stretch each axis differently
    points[:, 2] = np.maximum(points[:, 2], -rng.uniform(0.35, 0.65))  # flat base
    return points, faces


def _rock_color(shape_id):
    rng = np.random.default_rng(20_000 + shape_id)
    base = rng.uniform(0.28, 0.55)
    return (base * 1.00, base * 0.93, base * 0.84)


def _write_rock_usd(path, shape_id, yaw, diameter, height):
    points, faces = _rock_unit_mesh(shape_id)
    c, s = math.cos(yaw), math.sin(yaw)
    x = c * points[:, 0] - s * points[:, 1]
    y = s * points[:, 0] + c * points[:, 1]
    z = points[:, 2]
    x = x - (x.max() + x.min()) / 2.0
    y = y - (y.max() + y.min()) / 2.0
    xy_scale = (diameter / 2.0) / np.hypot(x, y).max()  # bounding circle radius = diameter / 2
    x, y = x * xy_scale, y * xy_scale
    z = (z - z.min()) / (z.max() - z.min()) * height     # exact height, bottom at 0
    color = tuple(round(float(value), 3) for value in _rock_color(shape_id))
    with path.open("w", encoding="utf-8") as file:
        file.write(usd_header("Rock"))
        write_mesh(file, "Mesh", zip(x, y, z), faces, color=color, collision="none")
        file.write("}\n")


def build_arena_assets(asset_dir, seed):
    craters, boulders, shapes = _generate_layout(seed)
    _write_terrain_usd(asset_dir / "ArenaTerrain.usda", craters)
    for index, ((_, _, diameter, height), (shape_id, yaw)) in enumerate(zip(boulders, shapes), 1):
        _write_rock_usd(asset_dir / f"Rock{index}.usda", shape_id, yaw, diameter, height)
    return craters, boulders


# Weight goals by distance squared to give the rover more practice steering around obstacles.
# In the tested layouts, 59% of these paths were blocked, compared with 37% under uniform sampling.
GOAL_DISTANCE_POWER = 2.0
# Rovers start anywhere in the start zone at least this far from its edges, facing any direction.
START_MARGIN = 0.40

# Generate goals that aren't inside a hazard with the following few functions
def goal_candidates(position, obstacle_specs):
    import torch

    # Keep the stopping area clear of obstacle footprints and competition edges.
    clearance = 0.55
    x = torch.arange(X_MIN + clearance, X_MAX - clearance, 0.10, device=position.device)
    y = torch.arange(Y_MIN + clearance, Y_MAX - clearance, 0.10, device=position.device)
    points = torch.cartesian_prod(x, y)
    obstacles = position.new_tensor(obstacle_specs).reshape(-1, 4)
    distances = torch.linalg.vector_norm(points[:, None] - obstacles[:, :2], dim=-1)
    outside_bowls_and_rocks = (distances >= obstacles[:, 2] / 2 + clearance).all(dim=1)
    candidates = points[outside_bowls_and_rocks]
    if len(candidates) == 0:
        raise RuntimeError("No rover goals have enough clearance in this arena layout.")
    return candidates


def sample_goals(candidates, position, generator=None):
    import torch

    distances = torch.cdist(position, candidates)
    eligible = distances >= 0.6
    # An exceptionally tight layout can leave only nearby clear goals.
    fallback = ~eligible.any(dim=1, keepdim=True) & (distances == distances.amax(dim=1, keepdim=True))
    weights = torch.where(eligible, distances ** GOAL_DISTANCE_POWER, fallback.float())
    return candidates[torch.multinomial(weights, 1, generator=generator).squeeze(1)]

# Reset the scene with a new environment
def reset_rovers(scene, env_ids, generator=None):
    import torch

    robot = scene["robot"]
    data = robot.data
    scene.reset(env_ids)
    pose = data.default_root_pose.torch[env_ids].clone()
    x0, x1, y0, y1 = START_ZONE
    pose[:, 0].uniform_(x0 + START_MARGIN, x1 - START_MARGIN, generator=generator)
    pose[:, 1].uniform_(y0 + START_MARGIN, y1 - START_MARGIN, generator=generator)
    yaw = torch.empty_like(pose[:, 0]).uniform_(-math.pi, math.pi, generator=generator)
    pose[:, 3:] = 0.0  # quaternion (x, y, z, w) for a pure yaw rotation
    pose[:, 5] = (yaw / 2).sin()
    pose[:, 6] = (yaw / 2).cos()
    pose[:, :3] += scene.env_origins[env_ids]
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch[env_ids], env_ids=env_ids)
    robot.write_joint_state_to_sim_index(
        position=data.default_joint_pos.torch[env_ids],
        velocity=data.default_joint_vel.torch[env_ids],
        env_ids=env_ids,
    )
    return pose[:, :2]
