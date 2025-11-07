
import numpy as np

def find_spikes(zscores, z_thresh=2.0, min_gap=8):
    spikes = []
    last = -10**9
    for t in range(1, len(zscores)-1):
        if zscores[t] > z_thresh and zscores[t] >= zscores[t-1] and zscores[t] >= zscores[t+1]:
            if (t - last) >= min_gap:
                spikes.append(t)
                last = t
    return spikes

def smooth_and_zscore(x, ema_alpha=0.9, window=1024):
    x = np.asarray(x, dtype=np.float32)
    ema = np.zeros_like(x)
    v = 0.0
    for i in range(len(x)):
        v = ema_alpha * v + (1-ema_alpha) * x[i]
        ema[i] = v
    w = min(window, len(x))
    mu = ema[:w].mean()
    sig = ema[:w].std() + 1e-6
    z = (ema - mu) / sig
    return ema, z

def extract_segments(replay, spikes, win=6, gamma=0.99):
    segs = []
    subgoals = []  # Track terminal states as subgoals
    ep2idx = replay.get_episode_indices()
    flat_idx = []
    for ep, idxs in sorted(ep2idx.items(), key=lambda kv: kv[0]):
        flat_idx.extend(sorted(idxs))
    flat_idx = np.array(flat_idx, dtype=np.int32)

    for sp in spikes:
        a = max(0, sp - win)
        b = min(len(flat_idx)-1, sp + win)

        # keep terminal segments; just note if terminal occurs
        sub = flat_idx[a:b+1]
        seg_done = (replay.done[sub].max() > 0)

        # filter "stuck" frames
        seg_obs = replay.obs[sub]
        obs_var = seg_obs.var(axis=0).mean()
        if obs_var < 1e-5:   # slightly looser threshold
            continue

        # Loop filter: check if observations are too similar (agent stuck in loop)
        # Compare consecutive obs to detect if agent is not making progress
        if len(seg_obs) >= 5:
            # Check if last 5 observations are nearly identical
            recent_obs = seg_obs[-5:]
            recent_var = recent_obs.var(axis=0).mean()
            if recent_var < 1e-5:
                continue  # Skip segments where agent is stuck in tight loop

        # Action diversity: reward segments with varied actions
        seg_actions = replay.act[sub].flatten()
        unique_actions = len(np.unique(seg_actions))
        action_diversity = unique_actions / max(len(seg_actions), 1)

        # Affordance check: penalize segments with repetitive invalid actions
        # Detect if same action repeats 5+ times consecutively
        max_consecutive = 1
        if len(seg_actions) >= 5:
            current_consecutive = 1
            for i in range(1, len(seg_actions)):
                if seg_actions[i] == seg_actions[i-1]:
                    current_consecutive += 1
                    max_consecutive = max(max_consecutive, current_consecutive)
                else:
                    current_consecutive = 1

        # Penalize segments with long action repetitions (likely invalid actions)
        repetition_penalty = 0.0
        if max_consecutive >= 5:
            repetition_penalty = 0.5 * (max_consecutive - 4)  # Penalty grows with repetition

        # Compute segment score
        seg_rewards = replay.reward[sub]
        discounts = gamma ** np.arange(len(seg_rewards))
        discounted_return = (seg_rewards * discounts).sum()
        obs_diversity = obs_var

        # Combined score: reward + diversity + action variety - repetition penalty
        score = discounted_return + obs_diversity + 0.5 * action_diversity - repetition_penalty

        # Only keep segments with positive score
        if score > 0:
            segs.append((flat_idx[a], flat_idx[b], float(score)))

            # Extract terminal state as subgoal if segment ends at done state
            # or has high reward (indicating progress toward goal)
            if seg_done or discounted_return > 0.5:
                terminal_obs = replay.obs[flat_idx[b]]  # Last observation in segment
                subgoals.append({
                    'obs': terminal_obs,
                    'score': score,
                    'reward': discounted_return,
                    'is_terminal': seg_done
                })

    return segs, subgoals

def per_episode_zscores(replay, ema_alpha=0.9):
    """Compute an EMA-smoothed z-score within each episode separately."""
    ep2idx = replay.get_episode_indices()
    z = np.zeros(replay.size, dtype=np.float32)
    for _, idxs in ep2idx.items():
        idxs = np.array(sorted(idxs), dtype=np.int32)
        s = replay.surprise[idxs].astype(np.float32)
        # EMA
        ema = np.zeros_like(s)
        v = 0.0
        for i in range(len(s)):
            v = ema_alpha * v + (1 - ema_alpha) * s[i]
            ema[i] = v
        mu = np.mean(ema)
        sig = np.std(ema) + 1e-6
        z[idxs] = (ema - mu) / sig
    return z

def top_n_spaced_peaks(zscores, n=12, min_gap=8):
    """Pick the top-N local maxima in zscores with spacing."""
    idx_order = np.argsort(zscores)[::-1]  # highest first
    picked = []
    for t in idx_order:
        if len(picked) >= n:
            break
        if t <= 0 or t >= len(zscores) - 1:
            continue
        if not (zscores[t] >= zscores[t-1] and zscores[t] >= zscores[t+1]):
            continue
        if all(abs(t - p) >= min_gap for p in picked):
            picked.append(t)
    picked.sort()
    return picked