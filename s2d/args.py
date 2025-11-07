
import argparse

def get_args():
    p = argparse.ArgumentParser(description="S2D: Surprise-to-Skills Distillation")
    p.add_argument("--env", type=str, default="MiniGrid-Empty-8x8-v0")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=6, help="KMeans clusters")
    p.add_argument("--min_cluster_size", type=int, default=20)
    p.add_argument("--win", type=int, default=6, help="segment window half-size")
    p.add_argument("--zthresh", type=float, default=2.0, help="z-score threshold for spikes")
    p.add_argument("--min_gap", type=int, default=8, help="min steps between spikes")
    p.add_argument("--skill_steps", type=int, default=3000, help="BC steps per skill")
    p.add_argument("--hid", type=int, default=128)
    p.add_argument("--emb", type=int, default=64)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--save_dir", type=str, default="outputs")
    return p.parse_args()
