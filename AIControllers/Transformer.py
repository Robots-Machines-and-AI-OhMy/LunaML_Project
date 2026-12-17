"""
Primary Author: Jason Dexter
"""

import torch
from torch import nn

from Simulation.RoverSimulation import CAMERA_IMAGE_SIZE
from .localmap import MAP_CHANNELS, MAP_WINDOW, NAVIGATION_FEATURES


# token size and learning rate
TOKEN_FEATURES = 192
# The larger MLP learning rate can push transformer updates past PPO's KL limit.
LEARNING_RATE = 1e-4


# encoder that turns camera, map, and navigation into one feature vector
class ObservationTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        # image stem; turns rgb + depth into patch tokens
        self.stem = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, TOKEN_FEATURES, kernel_size=3, stride=2, padding=1),
        )
        self.patchNorm = nn.LayerNorm(TOKEN_FEATURES)

        # map stem; turns local map into map tokens
        self.mapStem = nn.Sequential(
            nn.Conv2d(MAP_CHANNELS, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, TOKEN_FEATURES, kernel_size=3, stride=2, padding=1),
        )
        self.mapNorm = nn.LayerNorm(TOKEN_FEATURES)

        # navigation token (also used as the output token)
        self.navigation = nn.Linear(NAVIGATION_FEATURES, TOKEN_FEATURES)
        self.navigationNorm = nn.LayerNorm(TOKEN_FEATURES)

        # learned position embeddings; one per token
        # Three stride-2 layers give one token per 8x8 patch, rounding up at the edges.
        height, width = CAMERA_IMAGE_SIZE
        image_tokens = ((height + 7) // 8) * ((width + 7) // 8)
        map_tokens = ((MAP_WINDOW + 7) // 8) ** 2
        self.position = nn.Parameter(torch.empty(1, 1 + image_tokens + map_tokens, TOKEN_FEATURES))
        nn.init.trunc_normal_(self.position, std=0.02)

        # transformer layers and final norm
        layer = nn.TransformerEncoderLayer(
            TOKEN_FEATURES, nhead=4, dim_feedforward=424, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(TOKEN_FEATURES)

    def forward(self, image, local_map, navigation):
        # Keep CUDA activations smaller during PPO updates.
        with torch.autocast(image.device.type, dtype=torch.bfloat16, enabled=image.is_cuda):
            # build tokens; inputs are shifted from 0-1 to -1-1 first
            patches = self.patchNorm(self.stem(2 * image - 1).flatten(2).transpose(1, 2))
            map_cells = self.mapNorm(self.mapStem(2 * local_map - 1).flatten(2).transpose(1, 2))
            nav = self.navigationNorm(self.navigation(navigation))

            # join tokens (navigation first) and add positions
            tokens = torch.cat((nav.unsqueeze(1), patches, map_cells), dim=1) + self.position

            # run transformer; only the navigation token is kept
            features = self.transformer(tokens)[:, 0]
        return self.norm(features.float())


# actor-critic policy (transformer encoders feeding small heads)
class TransformerPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        # actor encoder and head; outputs the 2 drive actions
        self.camera_encoder = ObservationTransformer()
        self.actor = nn.Sequential(
            nn.Linear(TOKEN_FEATURES, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

        # critic encoder and head; outputs a single value estimate
        self.value_camera_encoder = ObservationTransformer()
        self.critic = nn.Sequential(
            nn.Linear(TOKEN_FEATURES, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        # learned action noise; starts at a std of 0.5 (ln 0.5)
        self.log_std = nn.Parameter(torch.full((2,), -0.693147))

    def forward(self, observation):
        # unpack observation and scale inputs to 0-1
        rgb, depth, local_map, navigation = observation
        image = torch.cat((rgb.float() / 255, depth.float()), dim=1)
        local_map = local_map.float() / 255

        # encode inputs for actor and critic separately
        actor = self.camera_encoder(image, local_map, navigation)
        critic = self.value_camera_encoder(image, local_map, navigation)

        # return action distribution and value estimate
        return (
            torch.distributions.Normal(self.actor(actor), self.log_std.exp()),
            self.critic(critic).squeeze(-1),
        )

    # parameters owned by the actor (including action noise)
    def actor_parameters(self):
        return [*self.camera_encoder.parameters(), *self.actor.parameters(), self.log_std]

    # parameters owned by the critic
    def critic_parameters(self):
        return [*self.critic.parameters(), *self.value_camera_encoder.parameters()]

    # clips actor and critic separately so one cannot starve the other
    def clip_gradients(self, max_norm):
        nn.utils.clip_grad_norm_(self.actor_parameters(), max_norm)
        nn.utils.clip_grad_norm_(self.critic_parameters(), max_norm)
