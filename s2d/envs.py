
import gymnasium as gym
import numpy as np

try:
    import minigrid  # noqa: F401  (ensures registration)
    from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper
except Exception:
    RGBImgPartialObsWrapper = None
    ImgObsWrapper = None

class EnvWrapper:
    def __init__(self, env_id: str, seed: int = 0):
        self.env_id = env_id
        self.env = gym.make(env_id)
        self.env.reset(seed=seed)
        self.discrete = isinstance(self.env.action_space, gym.spaces.Discrete)
        self.obs_shape = self.env.observation_space.shape if hasattr(self.env.observation_space, "shape") else None

        # MiniGrid handling: use image obs
        self.use_img = False
        if "MiniGrid" in env_id:
            # Try to wrap to get a plain image
            try:
                e = gym.make(env_id)
                if RGBImgPartialObsWrapper is not None and ImgObsWrapper is not None:
                    e = RGBImgPartialObsWrapper(e)
                    e = ImgObsWrapper(e)
                self.env.close()
                self.env = e
                self.use_img = True
            except Exception:
                pass

        self.obs_dim = self._obs_to_vec(self.reset()[0]).shape[0]
        if self.discrete:
            self.act_dim = int(self.env.action_space.n)
        else:
            self.act_dim = int(np.prod(self.env.action_space.shape))

    def _obs_to_vec(self, obs):
        # For MiniGrid, obs is dict or image (H,W,3). Flatten and normalize.
        if isinstance(obs, dict) and "image" in obs:
            x = obs["image"].astype(np.float32) / 255.0
            return x.flatten()
        if isinstance(obs, np.ndarray):
            if obs.ndim > 1:
                x = obs.astype(np.float32) / 255.0 if obs.max() > 1.0 else obs.astype(np.float32)
                return x.flatten()
            return obs.astype(np.float32)
        # Fallback: try to coerce to 1D
        try:
            arr = np.array(obs, dtype=np.float32).flatten()
            return arr
        except Exception:
            raise ValueError("Unsupported observation format")

    def reset(self):
        obs, info = self.env.reset()
        return obs, info

    def step(self, action):
        # Map continuous to env if needed
        if self.discrete:
            a = int(action) if not isinstance(action, (np.ndarray, list)) else int(action[0])
        else:
            a = np.array(action, dtype=np.float32)
        return self.env.step(a)

    def obs_vec(self, obs):
        return self._obs_to_vec(obs)

    def close(self):
        self.env.close()
