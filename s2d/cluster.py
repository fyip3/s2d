
import numpy as np
from sklearn.cluster import KMeans

def segment_features(replay, seg, obs_emb_fn):
    a, b = seg
    obs_a = replay.obs[a]
    obs_b = replay.obs[b]
    z0 = obs_emb_fn(obs_a[None]).squeeze(0)
    z1 = obs_emb_fn(obs_b[None]).squeeze(0)
    d = z1 - z0
    length = float(b - a + 1)
    msur = float(replay.surprise[a:b+1].mean())
    feats = np.concatenate([d, d**2, np.array([length, msur], dtype=np.float32)], axis=0)
    return feats

def build_segment_dataset(replay, segs, obs_emb_fn):
    X = []
    for seg in segs:
        X.append(segment_features(replay, seg, obs_emb_fn))
    return np.stack(X, axis=0)

def kmeans_segments(X, k=6, min_cluster_size=20, seed=0):
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(X)
    keep = []
    for c in range(k):
        if (labels == c).sum() >= min_cluster_size:
            keep.append(c)
    mask = np.isin(labels, keep)
    return labels, km, mask

def compute_feasibility_weights(replay, segs, labels, obs_emb_fn):
    """Weight segments by terminal state consistency within clusters."""
    weights = np.ones(len(segs), dtype=np.float32)

    for c in np.unique(labels):
        cluster_mask = (labels == c)
        cluster_segs = [seg for seg, m in zip(segs, cluster_mask) if m]
        cluster_indices = np.where(cluster_mask)[0]

        if len(cluster_segs) < 2:
            continue

        # Extract terminal embeddings
        terminal_embs = []
        for seg in cluster_segs:
            _, b = seg
            obs_b = replay.obs[b]
            z_b = obs_emb_fn(obs_b[None]).squeeze(0)
            terminal_embs.append(z_b)

        terminal_embs = np.stack(terminal_embs, axis=0)
        mean_terminal = terminal_embs.mean(axis=0)

        # Weight by distance to mean (closer = higher)
        for i, (idx, z_b) in enumerate(zip(cluster_indices, terminal_embs)):
            dist = np.linalg.norm(z_b - mean_terminal)
            feasibility = np.exp(-dist / 2.0)
            weights[idx] = feasibility

    return weights
