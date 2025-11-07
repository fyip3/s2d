import os
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .args import get_args
from .envs import EnvWrapper
from .explore import collect_and_train
from .segment import smooth_and_zscore, find_spikes, extract_segments, \
                     per_episode_zscores, top_n_spaced_peaks
from .cluster import build_segment_dataset, kmeans_segments, compute_feasibility_weights
from .skills import train_bc, SkillPolicy
from .eval import eval_random, eval_flat_bc, eval_composed


def main():
    args = get_args()
    os.makedirs(args.save_dir, exist_ok=True)
    env = EnvWrapper(args.env, seed=args.seed)

    # MPS on Apple Silicon → else CUDA → else CPU
    device = (
        "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    # 1) Collect data + train world model + compute surprise online
    model, replay, discrete, act_dim, obs_dim = collect_and_train(
        env, episodes=args.episodes, hid=args.hid, emb=args.emb, seed=args.seed, device=device
    )

    # 2) Compute per-episode z-scores (more sensitive than global); then find spikes
    z = per_episode_zscores(replay, ema_alpha=0.9)
    spikes = find_spikes(z, z_thresh=args.zthresh, min_gap=args.min_gap)

    # Fallback: if too few spikes, take the top-N spaced peaks even if below threshold
    min_needed = max(3, min(args.k, 8))
    if len(spikes) < min_needed:
        fallback = top_n_spaced_peaks(z, n=max(min_needed, args.k), min_gap=args.min_gap)
        if len(fallback) > len(spikes):
            print(f"[INFO] Using fallback top-N peaks: {len(fallback)} (was {len(spikes)})")
            spikes = fallback

    # 3) Extract segments with quality scores and subgoals
    segs_with_scores, subgoals = extract_segments(replay, spikes, win=args.win, gamma=0.99)
    if len(segs_with_scores) < args.min_cluster_size:
        print(f"[WARN] Too few segments ({len(segs_with_scores)}). Try lowering zthresh or increasing episodes.")

    # Separate segments and scores
    if len(segs_with_scores) > 0:
        segs = [(a, b) for a, b, _ in segs_with_scores]
        seg_scores = np.array([score for _, _, score in segs_with_scores])
        print(f"[INFO] Segment scores: min={seg_scores.min():.3f}, mean={seg_scores.mean():.3f}, max={seg_scores.max():.3f}")
        print(f"[INFO] Extracted {len(subgoals)} subgoals from high-quality segments")
    else:
        segs, seg_scores = [], np.array([])
        subgoals = []

    # 4) Build features and cluster
    model.eval()

    @torch.no_grad()
    def obs_emb_fn(obs_batch_np):
        x = torch.tensor(obs_batch_np, dtype=torch.float32).to(device)
        return model.emb(x).cpu().numpy()

    if len(segs) > 0:
        X = build_segment_dataset(replay, segs, obs_emb_fn)
        labels, km, mask = kmeans_segments(
            X, k=args.k, min_cluster_size=args.min_cluster_size, seed=args.seed
        )
        # Filter segments, labels, and scores
        segs_f = [s for s, m in zip(segs, mask) if m]
        labels_f = labels[mask]
        scores_f = seg_scores[mask]

        # Compute feasibility weights (terminal state consistency within clusters)
        feasibility_weights = compute_feasibility_weights(replay, segs_f, labels_f, obs_emb_fn)

        # Combine quality scores with feasibility weights
        # Final weight = quality_score * feasibility
        combined_weights = scores_f * feasibility_weights
        scores_f = combined_weights
        print(f"[INFO] Feasibility weights: min={feasibility_weights.min():.3f}, mean={feasibility_weights.mean():.3f}, max={feasibility_weights.max():.3f}")
    else:
        segs_f, labels_f, scores_f = [], np.array([]), np.array([])

    print(f"[INFO] segments total={len(segs)}, kept={len(segs_f)} across clusters={len(set(labels_f)) if len(labels_f)>0 else 0}")

    # 5) Train skills (BC) per cluster with importance weighting
    skills = []
    if len(segs_f) > 0:
        for c in sorted(set(labels_f.tolist())):
            # Get scores for this cluster
            cluster_mask = (labels_f == c)
            cluster_scores = scores_f[cluster_mask]
            cluster_segs = [s for s, m in zip(segs_f, cluster_mask) if m]

            pol = train_bc(
                replay, cluster_segs, labels_f[cluster_mask], c, obs_dim, act_dim,
                steps=args.skill_steps, bs=128, discrete=discrete,
                segment_weights=cluster_scores
            )
            if pol is not None:
                skills.append(pol)
        print(f"[INFO] Trained skills: {len(skills)}")

    # 6) Flat BC baseline (train one policy on all data) for comparison
    flat_pol = None
    try:
        flat_pol = SkillPolicy(obs_dim, (act_dim if discrete else act_dim), hid=64, discrete=discrete)
        flat_pol.to(device)
        X_all = torch.tensor(replay.obs[:replay.size], dtype=torch.float32, device=device)
        if discrete:
            Y_all = torch.tensor(replay.act[:replay.size].squeeze(1), dtype=torch.long, device=device)
        else:
            Y_all = torch.tensor(replay.act[:replay.size], dtype=torch.float32, device=device)
        opt = torch.optim.Adam(flat_pol.parameters(), lr=3e-4)
        for it in range(800):
            out = flat_pol.net(X_all)
            loss = (nn.CrossEntropyLoss()(out, Y_all) if discrete else ((out - Y_all) ** 2).mean())
            opt.zero_grad(); loss.backward(); opt.step()
    except Exception as e:
        print("[WARN] Flat BC baseline training failed:", e)

    # 7) Evaluate
    rand_sr = eval_random(env, episodes=10)
    print(f"[EVAL] Random success: {rand_sr:.3f}")
    if flat_pol is not None:
        flat_sr = eval_flat_bc(env, flat_pol, episodes=10)
        print(f"[EVAL] Flat-BC success: {flat_sr:.3f}")
    if len(skills) > 0:
        comp_sr = eval_composed(env, skills, episodes=10, max_skills=8, skill_horizon=10, subgoals=subgoals)
        print(f"[EVAL] Composed-skills success: {comp_sr:.3f}")
    else:
        print("[EVAL] No skills to evaluate.")

    os.makedirs(args.save_dir, exist_ok=True)
    for i, pol in enumerate(skills):
        torch.save(pol.state_dict(), os.path.join(args.save_dir, f"skill_{i}.pt"))
    if flat_pol is not None:
        torch.save(flat_pol.state_dict(), os.path.join(args.save_dir, "flat_bc.pt"))
    # Save subgoals for later use in composition
    if len(subgoals) > 0:
        np.savez(os.path.join(args.save_dir, "subgoals.npz"),
                 obs=np.array([sg['obs'] for sg in subgoals]),
                 scores=np.array([sg['score'] for sg in subgoals]),
                 rewards=np.array([sg['reward'] for sg in subgoals]),
                 is_terminal=np.array([sg['is_terminal'] for sg in subgoals]))
    print(f"[SAVE] wrote models to {args.save_dir}")


if __name__ == "__main__":
    main()
