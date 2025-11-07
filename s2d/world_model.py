
import torch
import torch.nn as nn

class WorldModel(nn.Module):
    def __init__(self, obs_dim, act_dim, hid=128, emb=64, discrete_actions=True):
        super().__init__()
        self.discrete = discrete_actions
        self.emb = nn.Sequential(nn.Linear(obs_dim, emb), nn.ReLU())
        in_dim = emb + (act_dim if not discrete_actions else act_dim)
        self.dyn = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(),
            nn.Linear(hid, emb)
        )

    def forward(self, obs, act):
        z = self.emb(obs)
        if act.dim() == 1:
            act = act.unsqueeze(-1)
        x = torch.cat([z, act], dim=-1)
        pred_next_emb = self.dyn(x)
        return pred_next_emb, z

def onehot(a, n):
    y = torch.zeros((a.shape[0], n), dtype=torch.float32, device=a.device)
    y[torch.arange(a.shape[0]), a.long()] = 1.0
    return y

@torch.no_grad()
def compute_surprise(model, obs, act, next_obs, act_dim, discrete_actions=True):
    device = next(model.parameters()).device
    obs = torch.tensor(obs, dtype=torch.float32, device=device)
    next_obs = torch.tensor(next_obs, dtype=torch.float32, device=device)
    if discrete_actions:
        act = torch.tensor(act, dtype=torch.long, device=device).view(-1)
        act_vec = onehot(act, act_dim)
    else:
        act_vec = torch.tensor(act, dtype=torch.float32, device=device)
        if act_vec.dim() == 1:
            act_vec = act_vec.unsqueeze(-1)
    pred_next_emb, _ = model(obs, act_vec)
    next_emb = model.emb(next_obs)
    mse = ((pred_next_emb - next_emb) ** 2).mean(dim=-1)
    return mse.detach().cpu().numpy()

def train_world_model(model, opt, batch, act_dim, discrete_actions=True):
    obs, act, next_obs = batch

    # For discrete actions, squeeze shape [N,1] -> [N] if needed (still NumPy here)
    if discrete_actions and act.ndim == 2 and act.shape[1] == 1:
        act = act.squeeze(1)

    device = next(model.parameters()).device
    obs = torch.tensor(obs, dtype=torch.float32, device=device)
    next_obs = torch.tensor(next_obs, dtype=torch.float32, device=device)

    if discrete_actions:
        # Convert to LONG *after* making it a tensor
        act_t = torch.tensor(act, dtype=torch.long, device=device)
        act_vec = onehot(act_t, act_dim)
    else:
        act_vec = torch.tensor(act, dtype=torch.float32, device=device)
        if act_vec.dim() == 1:
            act_vec = act_vec.unsqueeze(-1)

    pred_next_emb, _ = model(obs, act_vec)
    next_emb = model.emb(next_obs)
    loss = ((pred_next_emb - next_emb) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()

