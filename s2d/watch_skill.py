# s2d/watch_skill.py
import os, math, argparse, time
import numpy as np
import torch
import gymnasium as gym
from minigrid.wrappers import ImgObsWrapper, RGBImgObsWrapper, RGBImgPartialObsWrapper
from s2d.skills import SkillPolicy

try:
    from PIL import Image
except Exception:
    Image = None  # we'll pad/crop if PIL isn't available

def device_str():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"

def infer_expected_obs_dim(state_dict):
    # first Linear layer weight: [hidden, in_features]
    if "net.0.weight" in state_dict:
        return state_dict["net.0.weight"].shape[1]
    for k, v in state_dict.items():
        if k.endswith(".weight") and v.ndim == 2:
            return v.shape[1]
    raise RuntimeError("Could not infer input dimension from checkpoint.")

def make_env_matching_dim(env_name, expected_obs_dim, render=True):
    env = gym.make(env_name, render_mode="human" if render else None)
    # Match the wrapper configuration used during training in envs.py
    # Training uses RGBImgPartialObsWrapper + ImgObsWrapper for MiniGrid
    if "MiniGrid" in env_name:
        env = RGBImgPartialObsWrapper(env)
        env = ImgObsWrapper(env)
        mode = "RGBImgPartialObsWrapper+ImgObsWrapper"
    else:
        # Heuristic: <= 200 → partial view (7x7x3); otherwise full RGB frame
        if expected_obs_dim <= 200:
            env = ImgObsWrapper(env)       # obs["image"] shape (7,7,3)
            mode = "partial(7x7x3)"
        else:
            env = RGBImgObsWrapper(env)    # obs["rgb"] shape (~48x48x3, version-dependent)
            mode = "full_rgb(~48x48x3)"
    return env, mode

def resize_to_side(img_uint8, side):
    """Resize HxWxC uint8 to side×side×C using nearest neighbor."""
    if Image is None:
        # PIL not available: center pad/crop to target side
        h, w, c = img_uint8.shape
        out = np.zeros((side, side, c), dtype=np.uint8)
        # compute paste region
        y0 = max(0, (side - h) // 2); x0 = max(0, (side - w) // 2)
        y1 = min(side, y0 + h);       x1 = min(side, x0 + w)
        sy0 = max(0, (h - (y1 - y0)) // 2); sx0 = max(0, (w - (x1 - x0)) // 2)
        out[y0:y1, x0:x1] = img_uint8[sy0:sy0+(y1-y0), sx0:sx0+(x1-x0)]
        return out
    # Use PIL
    pil = Image.fromarray(img_uint8)
    pil = pil.resize((side, side), Image.NEAREST)
    return np.asarray(pil, dtype=np.uint8)

def obs_vec_from_obs(obs, expected_side):
    """Get ndarray image from env obs, resize to expected_side if needed, then flatten & normalize."""
    if isinstance(obs, dict):
        x = obs.get("rgb", obs.get("image"))
    else:
        x = obs
    x = np.asarray(x)
    # If values are not uint8, try to bring to uint8 range for resizing
    if x.dtype != np.uint8:
        # if already 0..1 floats, scale; else clip
        if x.max() <= 1.0:
            x_uint8 = (x * 255.0).clip(0, 255).astype(np.uint8)
        else:
            x_uint8 = x.clip(0, 255).astype(np.uint8)
    else:
        x_uint8 = x

    h, w = x_uint8.shape[:2]
    if h != expected_side or w != expected_side:
        x_uint8 = resize_to_side(x_uint8, expected_side)

    x = x_uint8.astype(np.float32) / 255.0
    return x.flatten()

def watch_skill(env_name="MiniGrid-Empty-8x8-v0",
                skill_path="outputs/skill_0.pt",
                steps=300, fps=30):
    dev = device_str()
    if not os.path.exists(skill_path):
        raise FileNotFoundError(f"Model file not found: {skill_path}")

    # Load checkpoint and infer expected input size (e.g., 9408 → 56x56x3)
    state = torch.load(skill_path, map_location=dev)
    expected_obs_dim = infer_expected_obs_dim(state)
    expected_side = int(round(math.sqrt(expected_obs_dim / 3.0)))

    env, mode = make_env_matching_dim(env_name, expected_obs_dim, render=True)
    obs, _ = env.reset()
    act_dim = env.action_space.n

    pol = SkillPolicy(expected_obs_dim, act_dim, hid=64, discrete=True)
    pol.load_state_dict(state)
    pol.to(dev); pol.eval()

    print(f"[VIEW] env={env_name} mode={mode} expected_dim={expected_obs_dim} "
          f"(side={expected_side}) device={dev} pil={'yes' if Image else 'no'}")
    print(f"[VIEW] loaded {os.path.basename(skill_path)}")

    dt = 1.0 / max(1, fps)
    done, t = False, 0
    while not done and t < steps:
        try:
            env.render()
        except Exception:
            pass

        ovec = obs_vec_from_obs(obs, expected_side)
        # Safety check:
        if ovec.size != expected_obs_dim:
            raise RuntimeError(f"After resize, obs dim {ovec.size} != expected {expected_obs_dim}. "
                               "Check wrappers and expected_side calc.")

        a = pol.act(ovec)
        obs, reward, terminated, truncated, _ = env.step(a)
        done = bool(terminated or truncated)
        t += 1
        time.sleep(dt)

    try:
        env.close()
    except Exception:
        pass

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="MiniGrid-Empty-8x8-v0")
    ap.add_argument("--skill", default="outputs/skill_0.pt")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    watch_skill(args.env, args.skill, steps=args.steps, fps=args.fps)
