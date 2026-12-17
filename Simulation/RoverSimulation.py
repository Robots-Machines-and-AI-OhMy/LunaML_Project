"""
Primary Author: Johnny Caulder, Jason Dexter
"""

import ctypes
import os
import subprocess
import sys
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from .ArenaAssets import build_arena_assets


PHYSICS_HZ = 120
DT = 1 / PHYSICS_HZ
ACTION_STEPS = 12
ACTION_SECONDS = ACTION_STEPS * DT
ROLLOUT_ACTIONS = 128
ARENA_SECONDS = 256
ARENA_STEPS = ARENA_SECONDS * PHYSICS_HZ
WHEEL_RADIUS = 0.14796
CAMERA_IMAGE_SIZE = (94, 168)


def configure_runtime(device):
    os.environ["LIVESTREAM"] = "0"
    # Force to use CPU if the flag for cpu is set
    if device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        # Restart with CUDA hidden before the Windows graphics libraries load.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="void")
        raise SystemExit(subprocess.call([sys.executable, *sys.orig_argv[1:]], env=env))

    import torch
    import warp

    warp.init()
    if device == "cuda":
        if not (torch.cuda.is_available() and warp.is_cuda_available()):
            raise RuntimeError("CUDA is unavailable to PyTorch or Warp")
        device = "cuda:0"
    elif torch.cuda.is_available() or warp.is_cuda_available():
        raise RuntimeError("CUDA is visible during CPU-only execution")
    warp.set_device(device)
    return device


# Keep the DLL directory and library loaded while the viewer is open.
_mesa_handles = []


def prepare_software_opengl():
    # We had to do this to fix the CPU viewer of isaaclab
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    if sys.platform == "win32" and not _mesa_handles:
        mesa = Path(sys.prefix) / "mesa" / "x64"
        library = mesa / "opengl32.dll"
        if not library.is_file():
            raise RuntimeError("Run uv run Simulation/SetupSimulation.py to install the CPU viewer")
        _mesa_handles.append(os.add_dll_directory(str(mesa)))
        _mesa_handles.append(ctypes.WinDLL(str(library)))
        os.environ["PATH"] = str(mesa) + os.pathsep + os.environ.get("PATH", "")

    import pyglet
    pyglet.options["shadow_window"] = False


def close_windows():
    from pyglet import app

    for window in list(app.windows):
        window.close()
    if "imgui_bundle" in sys.modules:
        from imgui_bundle import imgui, implot

        for library in (implot, imgui):
            if library.get_current_context() is not None:
                library.destroy_context()


VIDEO_SIZE = (2560, 1440)
VIDEO_FPS = 30


class VideoRecorder:
    # Recording the simulation
    def __init__(self, path):
        self.path = path
        self.files = ExitStack()
        self.container = None
        self.frames = 0

    def capture(self, sim):
        # Four physics steps at 120 Hz give one video frame at 30 fps.
        if sim.get_physics_step_count() % 4 or not sim.visualizers:
            return
        viewer = sim.visualizers[0]
        if viewer.is_closed or not viewer.is_running():
            return

        import av

        # Create the MP4 only after the viewer has produced a frame.
        if self.container is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            output = self.files.enter_context(self.path.open("xb"))
            self.container = self.files.enter_context(av.open(output, mode="w", format="mp4"))
            self.stream = self.container.add_stream("libx264", rate=VIDEO_FPS)
            self.stream.width, self.stream.height = VIDEO_SIZE
            self.stream.pix_fmt = "yuv420p"

        image = viewer.render_rgb_array()
        frame = av.VideoFrame.from_ndarray(image.copy(), format="rgb24")
        frame = frame.reformat(width=VIDEO_SIZE[0], height=VIDEO_SIZE[1], format="yuv420p")
        frame.pts = self.frames
        self.container.mux(self.stream.encode(frame))
        self.frames += 1

    def close(self):
        try:
            if self.frames:
                self.container.mux(self.stream.encode())
        finally:
            self.files.close()
        if self.frames:
            print(f"Saved recording to {self.path}", flush=True)


@contextmanager
def open_simulation(device, arena, rocks, num_envs, viz, overview=False, recorder=None):
    cpu = device == "cpu"

    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils import instantiate
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    from .RoverScene import CpuMJWarpSolver, create_rover_scene

    # Make the mujoco physics solver
    solver = MJWarpSolverCfg(use_mujoco_cpu=cpu, integrator="implicitfast")
    if cpu:
        solver.class_type = CpuMJWarpSolver
    sim_cfg = SimulationCfg(
        dt=DT, device=device, use_fabric=False,
        physics=NewtonCfg(use_cuda_graph=not cpu, solver_cfg=solver),
    )
    with ExitStack() as windows:
        scene_cfg = create_rover_scene(arena, rocks, num_envs)
        if viz == "newton_gl":
            from isaaclab.visualizers import PerspectiveCameraCfg, SceneCameraCfg, VisualizerCfg, WindowCfg
            from isaaclab_visualizers.newton import NewtonGLBackendCfg

            if cpu:
                prepare_software_opengl()
            eye = (0, -6, 9) if overview else (1.8, -2.4, 1.5)
            size = (1100, 720)
            if recorder is not None:
                size = VIDEO_SIZE
            sim_cfg.visualizer_cfgs = [VisualizerCfg(
                backend=NewtonGLBackendCfg(enable_shadows=False, enable_picking=False),
                window=WindowCfg(size=size, fps=30),
                cameras=[
                    PerspectiveCameraCfg(eye=eye, lookat=(0, 0, 0.1)),
                    SceneCameraCfg(prim_path=scene_cfg.camera.prim_path),
                ],
            )]
        config = SimpleNamespace(sim=sim_cfg, scene=scene_cfg)
        windows.enter_context(launch_simulation(config, {"device": device, "visualizer": viz}))
        if viz == "newton_gl":
            windows.callback(close_windows)
        sim = SimulationContext(sim_cfg)
        scene = instantiate(scene_cfg)
        sim.reset()
        if recorder is not None:
            sim.add_render_callback("recording", lambda _: recorder.capture(sim))
            windows.callback(sim.remove_render_callback, "recording")
        print(f"Simulator ready on {device} with {num_envs} rover(s) sharing one arena layout", flush=True)
        yield sim, scene


def drive(sim, scene, controller, *, max_steps=None, after_action=None, realtime=False, show_goals=None):
    robot = scene["robot"]
    camera = scene["camera"]
    left = [robot.joint_names.index(f"wheel_{end}_left_joint") for end in ("front", "rear")]
    right = [robot.joint_names.index(f"wheel_{end}_right_joint") for end in ("front", "rear")]
    targets = robot.data.root_pos_w.torch.new_zeros((robot.num_instances, robot.num_joints))
    started = time.monotonic()
    steps = 0
    while sim.is_running() and (max_steps is None or steps < max_steps):
        forward, turn = controller.choose_action(camera)
        targets[:, left] = ((forward - turn).clamp(-1, 1) / WHEEL_RADIUS)[:, None]
        targets[:, right] = ((forward + turn).clamp(-1, 1) / WHEEL_RADIUS)[:, None]
        for _ in range(ACTION_STEPS):
            if not sim.is_running():
                return steps
            # Actuate the rover at velocity and update
            robot.actuators.target_command.set_velocity_index(value=targets)
            scene.write_data_to_sim()
            sim.step()
            scene.update(DT)
            controller.check_hazards()
            steps += 1
            if realtime:
                time.sleep(max(0, started + steps * DT - time.monotonic()))
        goals_changed = controller.finish_action()
        if goals_changed and show_goals is not None:
            show_goals()
        if after_action is not None:
            after_action(steps)
    return steps


@contextmanager
def open_arena(device, seed, *, num_envs=1, scoring=True, viz="none", recorder=None):
    # Open the environment
    with TemporaryDirectory(prefix="luna-arena-") as folder:
        arena = Path(folder)
        craters, rocks = build_arena_assets(arena, seed)
        with open_simulation(
            device, arena, rocks, num_envs, viz, overview=True, recorder=recorder,
        ) as (sim, scene):
            hazards = None
            if scoring:
                from .RoverScene import RoverHazards

                hazards = RoverHazards(sim, craters)
            yield sim, scene, (*craters, *rocks), hazards


def refresh_camera(sim, scene):
    sim.forward()
    scene["camera"].update(ACTION_SECONDS, force_recompute=True)


def run_training(device,backend,*,num_envs,seed,max_steps,checkpoint_updates,checkpoint,folder,report,viz="none",
):
    import torch
    from AIControllers.RoverLearning import save_checkpoint
    from AIControllers.RoverController import RoverController

    physics_steps = 0 if checkpoint is None else checkpoint["physics_steps"]
    stop_at = physics_steps + max_steps if max_steps else None
    arena = 0 if checkpoint is None else checkpoint["arena"]
    controller = None
    saved = None
    torch.manual_seed(seed)

    def save():
        nonlocal saved
        progress = (controller.updates, physics_steps)
        if saved != progress:
            path = save_checkpoint(folder, controller.checkpoint(physics_steps, arena))
            saved = progress
            print(f"Saved {path}", flush=True)

    try:
        while stop_at is None or physics_steps < stop_at:
            # Keep the simulation running until time limit
            arena_start = physics_steps
            arena_limit = ARENA_STEPS if stop_at is None else min(ARENA_STEPS, stop_at - arena_start)
            # Train on the upper half of the seed range to keep the default evaluation layouts separate.
            layout_seed = 2**31 + (seed + arena) % 2**31
            arena += 1
            with open_arena(
                device, layout_seed, num_envs=num_envs, viz=viz,
            ) as (sim, scene, obstacles, hazards):
                if controller is None:
                    controller = RoverController(scene, backend, training=True, checkpoint=checkpoint)
                    checkpoint = None
                controller.attach(scene, obstacles, hazards, layout_seed)
                refresh_camera(sim, scene)
                camera = scene["camera"]

                def optimize():
                    summary = controller.finish_rollout(camera)
                    if summary is not None:
                        report(controller.updates, arena, physics_steps, summary)
                        if controller.updates % checkpoint_updates == 0:
                            save()

                def after_action(steps):
                    nonlocal physics_steps
                    physics_steps = arena_start + steps
                    if len(controller.rollout) >= ROLLOUT_ACTIONS or steps == arena_limit:
                        optimize()

                interrupted = True
                with suppress(KeyboardInterrupt):
                    steps = drive(
                        sim, scene, controller, max_steps=arena_limit, after_action=after_action,
                        realtime=viz == "newton_gl",
                    )
                    interrupted = False
                optimize()
                if interrupted or steps < arena_limit or not sim.is_running():
                    break
    except KeyboardInterrupt:
        pass
    if controller is not None:
        save()


def evaluate_case(device, backend, checkpoint, seed, steps):
    from AIControllers.RoverController import RoverController

    with open_arena(device, seed) as (sim, scene, obstacles, hazards):
        controller = RoverController(scene, backend, training=False, checkpoint=checkpoint)
        controller.attach(scene, obstacles, hazards, seed)
        refresh_camera(sim, scene)
        actual_steps = drive(sim, scene, controller, max_steps=steps)
        if actual_steps != steps:
            raise RuntimeError(f"Simulation stopped after {actual_steps} of {steps} steps for seed {seed}.")
        return controller.metrics.read()


def view(device, path, recorder=None):
    import random

    device = configure_runtime(device)
    import torch
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    from isaaclab.sim import PreviewSurfaceCfg, SphereCfg

    from AIControllers.RoverLearning import checkpoint_model, load_checkpoint
    from AIControllers.RoverController import RoverController

    checkpoint = load_checkpoint(path)
    with open_arena(
        device, random.randrange(2**32), scoring=False, viz="newton_gl", recorder=recorder,
    ) as arena:
        sim, scene, obstacles, hazards = arena
        controller = RoverController(scene, checkpoint_model(checkpoint), training=False, checkpoint=checkpoint)
        controller.attach(scene, obstacles, hazards)
        # Make the goal visual for the simulator but not visible by camera on rover
        goal_marker = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/RoverGoal",
            markers={"goal": SphereCfg(
                radius=0.15, visual_material=PreviewSurfaceCfg(diffuse_color=(1.0, 0.25, 0.02)),
            )},
        ))
        height = controller.goals.new_full((1, 1), 0.35)

        def show_goals():
            goal_marker.visualize(translations=torch.cat((controller.goals, height), dim=1))

        show_goals()
        refresh_camera(sim, scene)
        with suppress(KeyboardInterrupt):
            drive(sim, scene, controller, realtime=True, show_goals=show_goals)
