"""
Primary Author: Jason Dexter
"""

import torch
from torch import nn

from .localmap import MAP_CHANNELS, NAVIGATION_FEATURES


# actor-critic policy (convolutional encoders feeding an mlp)
class MapPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        # size of combined input; camera features + map features + navigation
        features = 16 * 4 * 7 + 8 * 16 * 16 + NAVIGATION_FEATURES

        # actor encoders (rgb + depth image, then local map)
        self.camera_encoder = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool2d((4, 7)), nn.Flatten(),
        )
        self.map_encoder = nn.Sequential(
            nn.Conv2d(MAP_CHANNELS, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 8, kernel_size=1), nn.ReLU(),
            nn.AdaptiveMaxPool2d((16, 16)),
            nn.Flatten(),
        )
        # actor head; outputs the 2 drive actions
        self.actor = nn.Sequential(
            nn.Linear(features, 368),
            nn.ReLU(),
            nn.Linear(368, 120),
            nn.ReLU(),
            nn.Linear(120, 2),
        )

        # critic encoders; same layout as actor but kept separate
        self.value_camera_encoder = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool2d((4, 7)), nn.Flatten(),
        )
        self.value_map_encoder = nn.Sequential(
            nn.Conv2d(MAP_CHANNELS, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 8, kernel_size=1), nn.ReLU(),
            nn.AdaptiveMaxPool2d((16, 16)),
            nn.Flatten(),
        )
        # critic head; outputs a single value estimate
        self.critic = nn.Sequential(
            nn.Linear(features, 368),
            nn.Tanh(),
            nn.Linear(368, 120),
            nn.Tanh(),
            nn.Linear(120, 1),
        )

        # learned action noise; starts at a std of 0.5 (ln 0.5)
        self.log_std = nn.Parameter(torch.full((2,), -0.693147))

        # shrink last actor layer so early actions start near zero
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def forward(self, observation):
        # unpack observation and scale inputs to 0-1
        rgb, depth, local_map, navigation = observation
        image = torch.cat((rgb.float() / 255, depth.float()), dim=1)
        local_map = local_map.float() / 255

        # encode inputs for actor and critic separately
        actor = torch.cat(
            (self.camera_encoder(image), self.map_encoder(local_map), navigation), dim=1,
        )
        critic = torch.cat(
            (self.value_camera_encoder(image), self.value_map_encoder(local_map), navigation), dim=1,
        )

        # return action distribution and value estimate
        return (
            torch.distributions.Normal(self.actor(actor), self.log_std.exp()),
            self.critic(critic).squeeze(1),
        )

    # parameters owned by the actor (including action noise)
    def actor_parameters(self):
        return [
            *self.camera_encoder.parameters(),
            *self.map_encoder.parameters(),
            *self.actor.parameters(),
            self.log_std,
        ]

    # parameters owned by the critic
    def critic_parameters(self):
        return [*self.critic.parameters(), *self.value_camera_encoder.parameters(), *self.value_map_encoder.parameters()]

    # clips actor and critic separately so one cannot starve the other
    def clip_gradients(self, max_norm):
        nn.utils.clip_grad_norm_(self.actor_parameters(), max_norm)
        nn.utils.clip_grad_norm_(self.critic_parameters(), max_norm)
