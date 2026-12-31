#rl_model.py
import torch
import torch.nn as nn


# -------- ACTOR --------
class Actor(nn.Module):
    def __init__(self, emb_dim=32):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(emb_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, edge_emb):
        return self.net(edge_emb).squeeze(-1)  # (N,)


# -------- CRITIC --------
class Critic(nn.Module):
    def __init__(self, emb_dim=32):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(emb_dim + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, edge_emb, action):
        x = torch.cat([edge_emb, action.unsqueeze(-1)], dim=-1)
        return self.net(x).squeeze(-1)  # (N,)
