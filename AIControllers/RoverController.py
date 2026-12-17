import torch

from Simulation.ArenaAssets import goal_candidates, reset_rovers, sample_goals
from Simulation.RoverSimulation import ACTION_SECONDS
from .localmap import MapObservations
from .MLP import MapPolicy
from .MLP_GRU import RecurrentPolicy, observe
from .RoverLearning import FORMAT, EpisodeMetrics, checkpoint_model, train_ppo
from .Transformer import LEARNING_RATE as TRANSFORMER_LEARNING_RATE, TransformerPolicy


PROGRESS_WEIGHT = 2.0
SUCCESS_REWARD = 10.0
HAZARD_PENALTY = 10.0
EPISODE_SECONDS = 30.0


class RoverController:
    def __init__(self, scene, backend, *, training, checkpoint=None):
        self.backend = backend
        self.recurrent = backend == "gru"
        position = scene["robot"].data.root_pos_w.torch[:, :2]
        self.goals = torch.empty_like(position)
        policy = {"mlp": MapPolicy, "gru": RecurrentPolicy, "transformer": TransformerPolicy}
        self.model = policy[backend]().to(position.device)
        self.model.train(training)

        self.optimizer = None
        if training:
            parameters = (
                self.model.parameters() if self.recurrent
                else self.model.actor_parameters() + self.model.critic_parameters()
            )
            learning_rate = TRANSFORMER_LEARNING_RATE if backend == "transformer" else 0.0003
            self.optimizer = torch.optim.Adam(parameters, lr=learning_rate)
        self.rollout = []
        self.updates = 0
        self.metrics = EpisodeMetrics(position)
        self.active = position.new_zeros(len(position), dtype=torch.bool)
        self.action_hazards = position.new_zeros((len(position), 3), dtype=torch.bool)
        self.goal_actions = position.new_zeros(len(position), dtype=torch.long)
        self.leg_start_distance = position.new_zeros(len(position))
        if checkpoint is not None:
            if checkpoint_model(checkpoint) != backend:
                raise ValueError(f"Checkpoint does not match --model {backend}.")
            self.model.load_state_dict(checkpoint["model"])
            if self.optimizer is not None:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.updates = checkpoint["updates"]

    def attach(self, scene, obstacles, hazards, seed=None):
        self.scene = scene
        self.hazards = hazards
        self.robot = scene["robot"]
        self.goal_candidates = goal_candidates(self.goals, obstacles)
        ids = torch.arange(len(self.goals), device=self.goals.device)
        position = self.robot.data.root_pos_w.torch[:, :2]
        self.generator = None
        self.map_generator = None
        if seed is not None:
            self.generator = torch.Generator(device=position.device).manual_seed(seed)
            self.map_generator = torch.Generator(device=position.device).manual_seed(seed + 1)
        self.map_observations = None if self.recurrent else MapObservations(scene.env_origins)
        if hazards is not None:
            position = self.respawn(ids)
        elif self.map_observations is not None:
            self.map_observations.reset(ids, self.map_generator)
        self.assign_goals(ids, position)
        # Wait one decision after a random spawn so the camera sees the new pose.
        self.active.fill_(hazards is None)
        self.action_hazards.zero_()
        self.hidden = (
            position.new_zeros((len(position), self.model.gru.hidden_size))
            if self.recurrent else None
        )
        self.previous_pose = None
        self.metrics.counts.zero_()

    def respawn(self, ids):
        if self.map_observations is not None:
            self.map_observations.reset(ids, self.map_generator)
        return reset_rovers(self.scene, ids, self.generator)

    def assign_goals(self, ids, positions):
        goals = sample_goals(self.goal_candidates, positions, self.generator)
        self.goals[ids] = goals
        self.leg_start_distance[ids] = torch.linalg.vector_norm(goals - positions, dim=1)
        self.goal_actions[ids] = 0

    def check_hazards(self):
        if self.hazards is not None:
            self.action_hazards |= self.hazards.sample()

    @torch.no_grad()
    def finish_action(self):
        position = self.robot.data.root_pos_w.torch[:, :2]
        distance = torch.linalg.vector_norm(self.goals - position, dim=1)
        reached = (distance <= 0.2) & self.active
        if self.hazards is None:
            ids = reached.nonzero().flatten()
            if len(ids):
                self.assign_goals(ids, position[ids])
            return bool(len(ids))

        self.goal_actions += self.active
        elapsed = self.goal_actions * ACTION_SECONDS
        boulder, hole, wall = (self.action_hazards & self.active[:, None]).unbind(dim=1)
        hazard = boulder | hole | wall
        success = reached & ~hazard
        timeout = (elapsed >= EPISODE_SECONDS) & self.active & ~success & ~hazard
        done = hazard | timeout
        if self.optimizer is not None:
            observation, action, log_prob, value, old_distance = self.pending
            leg_progress = (self.leg_start_distance - distance).clamp_min(0)
            reward = (
                PROGRESS_WEIGHT * (old_distance - distance)
                + SUCCESS_REWARD * success
                - 0.1 * elapsed / (elapsed + 10.0)
                - (HAZARD_PENALTY + PROGRESS_WEIGHT * leg_progress) * hazard
                + 0.99 * timeout * value  # Bootstrap when the time limit cuts a run short.
            )
            self.rollout.append((observation, action, log_prob, value, reward, done, self.active))
        self.metrics.record(done | success, success, boulder, hole, wall, timeout)
        self.action_hazards.zero_()

        ids = success.nonzero().flatten()
        if len(ids):
            self.assign_goals(ids, position[ids])
        ids = done.nonzero().flatten()
        if len(ids):
            self.assign_goals(ids, self.respawn(ids))
        self.active = ~done
        if self.recurrent:
            self.hidden = self.hidden * self.active[:, None]
        return False

    @torch.no_grad()
    def finish_rollout(self, camera):
        if not self.rollout:
            return None
        observation, _ = self.observation(camera)
        _, next_value, _ = self.predict(observation)
        rollout, self.rollout = self.rollout, []
        with torch.enable_grad():
            if not train_ppo(self.model, self.optimizer, rollout, next_value):
                return None
        self.updates += 1
        summary = self.metrics.read()
        self.metrics.counts.zero_()
        return summary

    def observation(self, camera):
        if self.recurrent:
            return observe(self.robot, camera, self.goals, self.previous_pose, self.active)
        return self.map_observations.observe(self.robot, camera, self.goals, self.active), None

    def predict(self, observation):
        if self.recurrent:
            return self.model(observation, self.hidden, self.active)
        return (*self.model(observation), None)

    @torch.no_grad()
    def choose_action(self, camera):
        observation, pose = self.observation(camera)
        distribution, value, hidden = self.predict(observation)
        if self.optimizer is not None:
            action = distribution.sample()
            distance = torch.linalg.vector_norm(self.goals - self.robot.data.root_pos_w.torch[:, :2], dim=1)
            inputs = (observation, self.hidden) if self.recurrent else observation
            self.pending = (inputs, action, distribution.log_prob(action).sum(dim=1), value, distance)
        else:
            action = distribution.mean
        self.hidden = hidden
        self.previous_pose = pose
        command = action.tanh() * self.active[:, None]
        if not self.recurrent:
            # Preserve the local-map controller's ratio between the two wheel speeds.
            command = command / command.abs().sum(dim=1, keepdim=True).clamp_min(1)
        return command.unbind(dim=1)

    def checkpoint(self, physics_steps, arena):
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "format": FORMAT,
            "backend": self.backend,
            "physics_steps": physics_steps,
            "arena": arena,
        }

