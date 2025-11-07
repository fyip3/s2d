
# S²D: Surprise-to-Skills Distillation

This repository implements the full pipeline for **Surprise-to-Skills Distillation (S²D)**:
- Learn a small **world model** to predict next observation embeddings.
- Use **surprise** (prediction error) to **segment** trajectories around spikes.
- **Cluster** segments and **distill skills** via behavior cloning.
- **Compose** skills to solve new goals.
- Evaluate against baselines.

## Quick Start

### 1) Install dependencies
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run
```bash
python -m s2d.run --env MiniGrid-Empty-8x8-v0 --episodes 200 --k 6
```
You can also try:
```bash
python -m s2d.run --env MiniGrid-Empty-16x16-v0 --episodes 400 --k 8
```

### Notes
- Default environment uses **MiniGrid** (discrete, lightweight). If you prefer, switch to `CartPole-v1` with `--env CartPole-v1` (composition is less meaningful).
- The composer is greedy and does not require environment state cloning.
- For a faster first pass, reduce episodes (e.g., `--episodes 120`).

## Project Layout

```
s2d/
  __init__.py
  args.py
  envs.py
  replay.py
  world_model.py
  explore.py
  segment.py
  cluster.py
  skills.py
  compose.py
  eval.py
  run.py
```

## Repro Tips
- If segmentation is noisy, increase `--zthresh` (default 2.0) and `--min_gap` (default 8).
- If clusters are tiny, reduce `--k` or increase `--min_cluster_size`.
- For skills, start with BC-only (`--skill_steps 3000`) then optionally enable a short PPO fine-tune (not necessary for baseline results).

## License
MIT
