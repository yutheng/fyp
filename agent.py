# agent.py
#
# DDPG-style actor-critic with PER-EDGE credit assignment.
#
# Changes vs the previous version (all standard DDPG ingredients that were
# missing — the reward and the networks in rl_model.py are unchanged):
#
#   1. REPLAY BUFFER. Every transition (state, action, per-edge reward,
#      next state) is stored and the agent trains on random mini-batches of
#      past transitions, several times per step. Before, each experience
#      was used ONCE and thrown away, so a 1000-episode run gave the actor
#      only ~77 gradient steps (154 learning episodes / actor every 2nd).
#
#   2. EXPLORATION NOISE (training only). The critic learns Q(edge, action)
#      and the actor follows dQ/d(action). If the agent always plays exactly
#      its own deterministic action, the critic never sees what a HIGHER or
#      LOWER price would have earned, so that slope is meaningless and the
#      actor cannot learn which way to move. A small Gaussian perturbation
#      of the played action fixes this. deploy.py never adds noise.
#
#   3. TARGET NETWORKS (soft-updated copies of actor and critic) give the
#      critic a stable bootstrap target — the usual DDPG stabiliser once
#      the same data is replayed many times.
#
#   4. CLASS-BALANCED ACTOR UPDATE. In real traffic ~40 of 42 links are
#      calm in almost every state, so an unweighted update is dominated by
#      "price lower" and the shared actor priced EVERY link ~0 (observed in
#      training: unhealthy 0.000 vs healthy 0.009). Each link's term in the
#      actor loss is weighted by its risk class: risky links (risk > 0.30)
#      count `risky_weight` times more, so the rare risky links are not
#      outvoted. Down links (risk = -1) get weight 0 — their cost is
#      hard-overridden by the safe layer, nothing to learn.
#
#   5. ANTI-SATURATION PENALTY. The actor ends in a sigmoid, which is flat
#      near 0 and 1; once a price sinks into the flat part its gradient
#      vanishes and it can never come back up. A small penalty on the
#      pre-sigmoid value (logit^2) keeps prices on the learnable part of
#      the curve. Low prices (e.g. 0.05) are still allowed.
#
#   bc_weight (default 0 = OFF, pure RL) adds an optional TD3+BC-style term
#   pulling each price toward the link's risk. Not needed in testing —
#   only enable it if pure RL fails, and then describe the method as
#   "RL guided by imitation".
import copy
import os
import random

import torch
import torch.optim as optim
from rl_model import Actor, Critic


class ReplayBuffer:
    """Fixed-size FIFO of (emb, action, per-edge reward, next_emb)."""

    def __init__(self, capacity=5000):
        self.capacity = capacity
        self.data = []
        self.pos = 0

    def push(self, emb, action, reward, next_emb, weight, risk):
        item = (emb.detach().clone(), action.detach().clone(),
                reward.detach().clone(), next_emb.detach().clone(),
                weight.detach().clone(), risk.detach().clone())
        if len(self.data) < self.capacity:
            self.data.append(item)
        else:
            self.data[self.pos] = item
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.data, min(batch_size, len(self.data)))
        return tuple(torch.stack(x) for x in zip(*batch))

    def __len__(self):
        return len(self.data)


class Agent:
    def __init__(self, emb_dim=32,
                 actor_update_freq=2,
                 actor_lr=3e-4,
                 critic_lr=1e-3,
                 buffer_size=5000,
                 batch_size=16,          # transitions per mini-batch
                                         # (each = all 42 edges)
                 updates_per_step=4,     # gradient steps per env step
                 warmup=16,              # transitions before learning
                 tau=0.01,               # target-network soft update
                 explore_sigma=0.10,     # training exploration noise
                 risky_weight=20.0,      # class balance in actor loss
                 logit_reg=0.01,         # keep sigmoid out of saturation
                 bc_weight=0.0):         # guided (TD3+BC-style) term
        self.actor  = Actor(emb_dim)
        self.critic = Critic(emb_dim)
        self.actor_target  = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        self.actor_opt  = optim.Adam(self.actor.parameters(),  lr=actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.gamma             = 0.90
        self.actor_update_freq = actor_update_freq
        self.entropy_coef      = 0.01
        self.actor_loss_clip   = 1.0

        self.buffer           = ReplayBuffer(buffer_size)
        self.batch_size       = batch_size
        self.updates_per_step = updates_per_step
        self.warmup           = warmup
        self.tau              = tau
        self.explore_sigma    = explore_sigma
        self.grad_steps       = 0      # total critic steps so far
        self.risky_weight     = risky_weight
        self.logit_reg        = logit_reg
        self.bc_weight        = bc_weight

    # ------------------------------------------------------------------

    def select_action(self, edge_emb, explore=False):
        """
        Deterministic price per edge (deploy / evaluation). With
        explore=True (training only) a small Gaussian perturbation is added
        so the critic sees the effect of nearby prices.
        """
        a = self.actor(edge_emb)
        if explore and self.explore_sigma > 0:
            a = (a + self.explore_sigma * torch.randn_like(a)).clamp(0.0, 1.0)
        return a

    def _soft_update(self, net, target):
        with torch.no_grad():
            for p, tp in zip(net.parameters(), target.parameters()):
                tp.mul_(1.0 - self.tau).add_(self.tau * p)

    def update(self, edge_emb, action, reward,
               next_edge_emb, step, per_edge_reward=None, risk=None):
        """
        Store this transition, then do `updates_per_step` gradient steps on
        random mini-batches from the replay buffer.

        `reward` is the scalar objective (logged); `per_edge_reward` is the
        (N,) vector carrying each edge's own good/bad signal (credit
        assignment — each edge's value is trained on its OWN reward). If it
        is None, the scalar is broadcast to every edge.

        Returns (mean critic loss, last actor loss or None).
        """
        if per_edge_reward is None:
            per_edge_reward = torch.full_like(action.detach(), float(reward))
        # risk: each link's true risk in [0,1] (train.py), -1 = down link
        if risk is None:
            risk = torch.zeros_like(action.detach())
        risk = risk.detach().float()
        weight = torch.where(risk > 0.30,
                             torch.full_like(risk, self.risky_weight),
                             torch.ones_like(risk))
        weight = torch.where(risk < 0, torch.zeros_like(risk), weight)
        risk = risk.clamp(min=0.0)
        self.buffer.push(edge_emb, action, per_edge_reward, next_edge_emb,
                         weight, risk)

        if len(self.buffer) < self.warmup:
            return 0.0, None                    # still collecting

        critic_losses, actor_loss_display = [], None
        for _ in range(self.updates_per_step):
            emb, act, rew, nxt, w, risk = self.buffer.sample(self.batch_size)

            # ---- Critic (per edge) ----
            with torch.no_grad():
                next_act = self.actor_target(nxt)
                target = rew + self.gamma * self.critic_target(nxt, next_act)
            current = self.critic(emb, act)
            critic_loss = (current - target).pow(2).mean()
            self.critic_opt.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(),
                                           max_norm=1.0)
            self.critic_opt.step()
            critic_losses.append(critic_loss.item())
            self.grad_steps += 1

            # ---- Actor (deterministic policy gradient, per edge) ----
            # maximising the per-edge critic pushes each edge's price in
            # the direction ITS OWN reward favours (risky -> up,
            # healthy -> down)
            if self.grad_steps % self.actor_update_freq == 0:
                a = self.actor(emb)
                q = self.critic(emb, a)
                wsum = w.sum()
                # class-balanced deterministic policy gradient
                pg_loss = -(w * q).sum() / wsum.clamp(min=1e-6)
                if self.bc_weight > 0:
                    lam = self.bc_weight * q.abs().mean().detach()
                    pg_loss = pg_loss + lam * (w * (a - risk) ** 2).sum() / wsum
                # anti-saturation: keep prices off the flat sigmoid ends
                logit = torch.logit(a, eps=1e-4)
                pg_loss = pg_loss + self.logit_reg * (logit ** 2).mean()
                eps = 1e-6
                entropy = -(a * (a + eps).log()
                            + (1 - a) * (1 - a + eps).log()).mean()
                actor_loss = pg_loss - self.entropy_coef * entropy
                self.actor_opt.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(),
                                               max_norm=1.0)
                self.actor_opt.step()
                actor_loss_display = float(actor_loss.detach().clamp(
                    -self.actor_loss_clip, self.actor_loss_clip))

            self._soft_update(self.critic, self.critic_target)
            self._soft_update(self.actor, self.actor_target)

        return (sum(critic_losses) / len(critic_losses),
                actor_loss_display)

    # ------------------------------------------------------------------

    def save(self, path='./models/'):
        os.makedirs(path, exist_ok=True)
        torch.save(self.actor.state_dict(),
                   f'{path}actor.pth')
        torch.save(self.critic.state_dict(),
                   f'{path}critic.pth')
        print("[Agent] Models saved ✅")

    def load(self, path='./models/'):
        self.actor.load_state_dict(
            torch.load(f'{path}actor.pth'))
        self.critic.load_state_dict(
            torch.load(f'{path}critic.pth'))
        self.actor_target  = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        print("[Agent] Models loaded ✅")
