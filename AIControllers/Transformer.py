"""
Primary Author: Jason Dexter
"""

import torch
from torch import nn

from Simulation.RoverSimulation import CAMERA_IMAGE_SIZE
from .localmap import MAP_CHANNELS, MAP_WINDOW, NAVIGATION_FEATURES


TOKEN_FEATURES = 192
# The larger MLP learning rate can push transformer updates past PPO's KL limit.
LEARNING_RATE = 1e-4


class ObservationTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, TOKEN_FEATURES, kernel_size=3, stride=2, padding=1),
        )
        self.patchNorm = nn.LayerNorm(TOKEN_FEATURES)
        self.mapStem = nn.Sequential(
            nn.Conv2d(MAP_CHANNELS, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, TOKEN_FEATURES, kernel_size=3, stride=2, padding=1),
        )
        self.mapNorm = nn.LayerNorm(TOKEN_FEATURES)
        self.navigation = nn.Linear(NAVIGATION_FEATURES, TOKEN_FEATURES)
        self.navigationNorm = nn.LayerNorm(TOKEN_FEATURES)
        # Three stride-2 layers give one token per 8x8 patch, rounding up at the edges.
        height, width = CAMERA_IMAGE_SIZE
        image_tokens = ((height + 7) // 8) * ((width + 7) // 8)
        map_tokens = ((MAP_WINDOW + 7) // 8) ** 2
        self.position = nn.Parameter(torch.empty(1, 1 + image_tokens + map_tokens, TOKEN_FEATURES))
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            TOKEN_FEATURES, nhead=4, dim_feedforward=424, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(TOKEN_FEATURES)

    def forward(self, image, local_map, navigation):
        # Keep CUDA activations smaller during PPO updates.
        with torch.autocast(image.device.type, dtype=torch.bfloat16, enabled=image.is_cuda):
            patches = self.patchNorm(self.stem(2 * image - 1).flatten(2).transpose(1, 2))
            map_cells = self.mapNorm(self.mapStem(2 * local_map - 1).flatten(2).transpose(1, 2))
            nav = self.navigationNorm(self.navigation(navigation))
            tokens = torch.cat((nav.unsqueeze(1), patches, map_cells), dim=1) + self.position
            features = self.transformer(tokens)[:, 0]
        return self.norm(features.float())


class TransformerPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.camera_encoder = ObservationTransformer()
        self.actor = nn.Sequential(
            nn.Linear(TOKEN_FEATURES, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )
        self.value_camera_encoder = ObservationTransformer()
        self.critic = nn.Sequential(
            nn.Linear(TOKEN_FEATURES, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.full((2,), -0.693147))

    def forward(self, observation):
        rgb, depth, local_map, navigation = observation
        image = torch.cat((rgb.float() / 255, depth.float()), dim=1)
        local_map = local_map.float() / 255
        actor = self.camera_encoder(image, local_map, navigation)
        critic = self.value_camera_encoder(image, local_map, navigation)
        return (
            torch.distributions.Normal(self.actor(actor), self.log_std.exp()),
            self.critic(critic).squeeze(-1),
        )

    def actor_parameters(self):
        return [*self.camera_encoder.parameters(), *self.actor.parameters(), self.log_std]

    def critic_parameters(self):
        return [*self.critic.parameters(), *self.value_camera_encoder.parameters()]

    def clip_gradients(self, max_norm):
        nn.utils.clip_grad_norm_(self.actor_parameters(), max_norm)
        nn.utils.clip_grad_norm_(self.critic_parameters(), max_norm)
