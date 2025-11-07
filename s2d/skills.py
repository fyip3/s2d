
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange

class SkillPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, hid=64, discrete=True, goal_conditioned=False):
        super().__init__()
        self.discrete = discrete
        self.act_dim = act_dim
        self.goal_conditioned = goal_conditioned
        self.obs_dim = obs_dim

        # If goal-conditioned, input is [obs, goal], otherwise just obs
        input_dim = obs_dim * 2 if goal_conditioned else obs_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU(),
            nn.Linear(hid, act_dim)
        )
        # Track recent observations and actions to detect loops
        self.recent_obs_hashes = []
        self.recent_actions = []
        self.max_history = 5
        # Store goal for goal-conditioned policies
        self.current_goal = None

    def set_goal(self, goal_obs):
        """Set the goal observation for goal-conditioned policy."""
        self.current_goal = goal_obs

    def act(self, obs_np, goal_obs=None):
        self.eval()

        # Use stored goal if available and not overridden
        if self.goal_conditioned:
            if goal_obs is None:
                goal_obs = self.current_goal
            if goal_obs is None:
                raise ValueError("Goal-conditioned policy requires goal observation")

            # Concatenate obs and goal
            obs_input = np.concatenate([obs_np.flatten(), goal_obs.flatten()], axis=0)
        else:
            obs_input = obs_np

        with torch.no_grad():
            # Use the device of this model's parameters (CPU/MPS/CUDA)
            dev = next(self.parameters()).device
            x = torch.tensor(obs_input, dtype=torch.float32, device=dev).unsqueeze(0)
            out = self.net(x).squeeze(0)
            if self.discrete:
                action = int(torch.argmax(out, dim=-1).item())
            else:
                return out.detach().cpu().numpy()

        # Affordance check: detect stuck loops (only for discrete actions)
        if self.discrete:
            obs_hash = hash(obs_np.tobytes())

            # Track history
            self.recent_obs_hashes.append(obs_hash)
            self.recent_actions.append(action)

            # Keep only recent history
            if len(self.recent_actions) > self.max_history:
                self.recent_obs_hashes.pop(0)
                self.recent_actions.pop(0)

            # If stuck (same obs + same action for 5 steps), force random movement
            if (len(self.recent_actions) >= self.max_history and
                len(set(self.recent_obs_hashes[-self.max_history:])) == 1 and
                len(set(self.recent_actions[-self.max_history:])) == 1):
                # For MiniGrid, force a random movement action (0=LEFT, 1=RIGHT, 2=FORWARD)
                if self.act_dim == 7:
                    action = np.random.choice([0, 1, 2])
                else:
                    action = np.random.randint(self.act_dim)
                # Clear history to give the new action a chance
                self.recent_actions.clear()
                self.recent_obs_hashes.clear()

        return action

def train_bc(replay, segs, labels, target_label, obs_dim, act_dim, steps=3000, bs=128, discrete=True, lr=3e-4, movement_only=False, segment_weights=None):
    # gather (obs -> act) pairs from segments in the target cluster
    xs, ys, sample_weights = [], [], []
    for idx, ((a,b), lab) in enumerate(zip(segs, labels)):
        if lab != target_label: continue
        seg_weight = segment_weights[idx] if segment_weights is not None else 1.0

        # For MiniGrid, optionally filter to movement actions only
        if movement_only and act_dim == 7:
            seg_obs = replay.obs[a:b+1]
            seg_act = replay.act[a:b+1]
            # Only keep transitions with movement actions (0=left, 1=right, 2=forward)
            movement_mask = (seg_act.flatten() < 3)
            if movement_mask.sum() > 0:
                xs.append(seg_obs[movement_mask])
                ys.append(seg_act[movement_mask])
                # Broadcast segment weight to all transitions in segment
                sample_weights.append(np.full(movement_mask.sum(), seg_weight, dtype=np.float32))
        else:
            xs.append(replay.obs[a:b+1])
            ys.append(replay.act[a:b+1])
            sample_weights.append(np.full(b-a+1, seg_weight, dtype=np.float32))

    if len(xs) == 0:
        return None
    X = np.concatenate(xs, axis=0)
    Y = np.concatenate(ys, axis=0)
    W = np.concatenate(sample_weights, axis=0) if sample_weights else np.ones(len(X), dtype=np.float32)

    if discrete and Y.ndim == 2:
        Y = Y.squeeze(1)

    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(Y, dtype=torch.long if discrete else torch.float32),
                       torch.tensor(W, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=bs, shuffle=True)

    pol = SkillPolicy(obs_dim, (act_dim if discrete else act_dim), hid=64, discrete=discrete)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)

    # Compute class weights for imbalanced data
    class_weights = None
    if discrete:
        # Count occurrences of each class
        unique, counts = np.unique(Y, return_counts=True)
        # Inverse frequency weighting
        total = len(Y)
        weights = np.zeros(act_dim, dtype=np.float32)
        for cls, count in zip(unique, counts):
            weights[int(cls)] = total / (len(unique) * count)
        class_weights = torch.tensor(weights, dtype=torch.float32)

        # Debug: print action distribution
        print(f"  Training cluster {target_label}: {len(Y)} samples")
        for cls, count in zip(unique, counts):
            print(f"    Action {int(cls)}: {count} ({100*count/total:.1f}%)")
        print(f"    Class weights: {weights[:len(unique)]}")

    pol.train()
    # Train for specified number of epochs
    # Cap at reasonable number to avoid extreme overfitting
    num_epochs = min(steps, 500)
    for epoch in trange(num_epochs, disable=True):
        for batch in dl:
            if len(batch) == 3:
                xb, yb, wb = batch  # With importance weights
            else:
                xb, yb = batch
                wb = None

            out = pol.net(xb)
            if discrete:
                if wb is not None:
                    # Weighted cross-entropy: scale loss by importance weights
                    loss_per_sample = nn.CrossEntropyLoss(weight=class_weights, reduction='none')(out, yb)
                    loss = (loss_per_sample * wb).mean()
                else:
                    loss = nn.CrossEntropyLoss(weight=class_weights)(out, yb)
            else:
                if wb is not None:
                    loss = (((out - yb)**2) * wb.unsqueeze(-1)).mean()
                else:
                    loss = ((out - yb)**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    pol.eval()
    return pol
