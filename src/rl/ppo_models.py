import torch
import torch.nn as nn
import numpy as np
from typing import Tuple

class MLPActor(nn.Module):
    def __init__(self, in_dim, act_dim, hid=64):    # hid increased from 64
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.Tanh(),
            nn.Linear(hid, hid), nn.Tanh(),
            nn.Linear(hid, act_dim),
        )
    def forward(self, x):
        return self.net(x)

class MLPCritic(nn.Module): # hid increased from 64
    def __init__(self, in_dim, hid=128):     # Increased hidden size
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(),  # Changed to ReLU
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, hid//2), nn.ReLU(),  # Added another layer
            nn.Linear(hid//2, 1),
        )
        # Initialize weights for better value prediction
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(self, x):
        return self.net(x)

class PPODispatcherModel:
    """
    Problem-agnostic wrapper; we keep the name so existing imports work.
    """
    def __init__(self, actor, critic, encode_obs, max_aoi=None, device="cpu"):
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.encode_obs = encode_obs
        self.max_aoi = max_aoi
        self.device = device

    def _enc(self, s):
        arr = self.encode_obs(s)
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device).unsqueeze(0)

    def value(self, s):
        with torch.no_grad():
            return float(self.critic(self._enc(s)).item())

    def act(self, s, deterministic=False):
        with torch.no_grad():
            logits = self.actor(self._enc(s))
            if deterministic:
                return int(torch.argmax(logits, dim=-1).item())
            dist = torch.distributions.Categorical(logits=logits)
            return int(dist.sample().item()) 