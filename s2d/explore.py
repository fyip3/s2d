
import numpy as np
import torch
from tqdm import trange
from .replay import Replay
from .world_model import WorldModel, compute_surprise, train_world_model

def epsilon_greedy_policy(obs_dim, act_dim, discrete=True, movement_bias=True):
    # simple linear policy for ε-greedy behavior
    W = np.random.randn(obs_dim, act_dim).astype(np.float32) * 0.01
    b = np.zeros((act_dim,), dtype=np.float32)

    # For MiniGrid, bias towards movement actions (0=left, 1=right, 2=forward)
    # to avoid getting stuck in toggle/pickup/drop loops
    movement_actions = [0, 1, 2] if movement_bias and act_dim == 7 else list(range(act_dim))

    def act_fn(obs, eps=0.2):
        if discrete:
            if np.random.rand() < eps:
                # Sample from movement actions with higher probability
                if movement_bias and act_dim == 7:
                    # 80% chance of movement action, 20% other
                    if np.random.rand() < 0.8:
                        return np.random.choice(movement_actions)
                return np.random.randint(act_dim)
            logits = obs @ W + b
            return int(np.argmax(logits))
        else:
            a = obs @ W + b
            return a
    return act_fn

def collect_and_train(env, episodes=300, hid=128, emb=64, seed=0, device="cpu"):
    rng = np.random.RandomState(seed)
    obs0, _ = env.reset()
    obs_vec0 = env.obs_vec(obs0)
    discrete = True  # assume discrete action envs are used
    act_dim = env.act_dim
    obs_dim = env.obs_dim

    model = WorldModel(obs_dim, act_dim, hid=hid, emb=emb, discrete_actions=discrete).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)

    replay = Replay(max_size=200000, obs_dim=obs_dim, act_dim=(1 if discrete else act_dim))
    policy = epsilon_greedy_policy(obs_dim, act_dim, discrete=discrete)

    ep_id = 0
    for ep in trange(episodes, desc="Collect+Train"):
        obs, _ = env.reset()
        t = 0
        done = False
        while not done:
            ov = env.obs_vec(obs)
            a = policy(ov, eps=0.25)
            act_vec = np.array([a], dtype=np.float32) if discrete else np.array(a, dtype=np.float32)
            next_obs, rew, term, trunc, info = env.step(a)
            nv = env.obs_vec(next_obs)
            done = bool(term or trunc)

            # surprise (online, no-grad)
            s = compute_surprise(model, ov[None], act_vec[None], nv[None], act_dim, discrete_actions=discrete)[0]

            replay.add(ov, act_vec, nv, float(done), ep_id, t, surprise=s, reward=float(rew))

            # train world model every N steps
            if replay.size >= 512 and (replay.size % 64 == 0):
                idx = rng.randint(0, replay.size, size=256)
                batch = (replay.obs[idx], replay.act[idx], replay.next_obs[idx])
                train_world_model(model, opt, batch, act_dim, discrete_actions=discrete)

            obs = next_obs
            t += 1
        ep_id += 1

    return model, replay, discrete, act_dim, obs_dim
