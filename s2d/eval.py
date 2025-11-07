
import numpy as np
from .compose import compose_episode

def eval_random(env, episodes=20):
    succ = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < 200:
            a = np.random.randint(env.act_dim) if env.discrete else np.random.uniform(-1,1,size=(env.act_dim,))
            obs, r, term, trunc, _ = env.step(a)
            done = bool(term or trunc)
            steps += 1
        succ += int(done)
    return succ / episodes

def eval_flat_bc(env, policy, episodes=20):
    succ = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < 200:
            a = policy.act(env.obs_vec(obs))
            obs, r, term, trunc, _ = env.step(a)
            done = bool(term or trunc)
            steps += 1
        succ += int(done)
    return succ / episodes

def eval_composed(env, skills, episodes=20, max_skills=3, skill_horizon=10, subgoals=None):
    succ = 0
    for _ in range(episodes):
        ok = compose_episode(env, skills, max_skills=max_skills, skill_horizon=skill_horizon, subgoals=subgoals)
        succ += int(ok)
    return succ / episodes
