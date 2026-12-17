"""
Primary Author: Jason Dexter
"""

import torch
from torch import nn

from .localmap import MAP_CHANNELS, NAVIGATION_FEATURES


class MapPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        features = 16 * 4 * 7 + 8 * 16 * 16 + NAVIGATION_FEATURES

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
        self.actor = nn.Sequential(
            nn.Linear(features, 368),
            nn.ReLU(),
            nn.Linear(368, 120),
            nn.ReLU(),
            nn.Linear(120, 2),
        )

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
        self.critic = nn.Sequential(
            nn.Linear(features, 368),
            nn.Tanh(),
            nn.Linear(368, 120),
            nn.Tanh(),
            nn.Linear(120, 1),
        )
        self.log_std = nn.Parameter(torch.full((2,), -0.693147))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def forward(self, observation):
        rgb, depth, local_map, navigation = observation
        image = torch.cat((rgb.float() / 255, depth.float()), dim=1)
        local_map = local_map.float() / 255
        actor = torch.cat(
            (self.camera_encoder(image), self.map_encoder(local_map), navigation), dim=1,
        )
        critic = torch.cat(
            (self.value_camera_encoder(image), self.value_map_encoder(local_map), navigation), dim=1,
        )
        return (
            torch.distributions.Normal(self.actor(actor), self.log_std.exp()),
            self.critic(critic).squeeze(1),
        )

    def actor_parameters(self):
        return [
            *self.camera_encoder.parameters(),
            *self.map_encoder.parameters(),
            *self.actor.parameters(),
            self.log_std,
        ]

    def critic_parameters(self):
        return [*self.critic.parameters(), *self.value_camera_encoder.parameters(), *self.value_map_encoder.parameters()]

    def clip_gradients(self, max_norm):
        nn.utils.clip_grad_norm_(self.actor_parameters(), max_norm)
        nn.utils.clip_grad_norm_(self.critic_parameters(), max_norm)
