
import numpy as np

class Replay:
    def __init__(self, max_size=200000, obs_dim=0, act_dim=0):
        self.max = max_size
        self.ptr = 0
        self.size = 0
        self.obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.act = np.zeros((max_size, act_dim), dtype=np.float32)
        self.next_obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.done = np.zeros((max_size,), dtype=np.float32)
        self.reward = np.zeros((max_size,), dtype=np.float32)
        self.ep = np.zeros((max_size,), dtype=np.int32)
        self.t = np.zeros((max_size,), dtype=np.int32)
        self.surprise = np.zeros((max_size,), dtype=np.float32)

    def add(self, obs, act, next_obs, done, ep, t, surprise=0.0, reward=0.0):
        idx = self.ptr % self.max
        self.obs[idx] = obs
        self.act[idx] = act
        self.next_obs[idx] = next_obs
        self.done[idx] = done
        self.reward[idx] = reward
        self.ep[idx] = ep
        self.t[idx] = t
        self.surprise[idx] = surprise
        self.ptr += 1
        self.size = min(self.size + 1, self.max)

    def get_episode_indices(self):
        # returns dict ep_id -> [indices]
        out = {}
        for i in range(self.size):
            e = int(self.ep[i])
            out.setdefault(e, []).append(i)
        return out
