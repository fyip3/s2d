
import numpy as np

def goal_dist(env, obs_vec):
    # For MiniGrid-Empty, we approximate goal as bottom-right cell; this is heuristic.
    # Users are encouraged to adapt this to their env.
    # If obs encodes agent position (not in default), this function should be replaced.
    # Fallback: use negative of reward potential: unknown -> return a dummy decreasing function.
    return np.linalg.norm(obs_vec) * 0.0  # neutral if we don't have a goal signal

def success(env, obs):
    # If env exposes success, use it; otherwise rely on termination.
    return False

def obs_distance(obs1, obs2):
    """Compute L2 distance between two observations."""
    return np.linalg.norm(obs1.flatten() - obs2.flatten())

def find_nearest_subgoal(current_obs, subgoals, already_reached):
    """Find the nearest subgoal that hasn't been reached yet."""
    if not subgoals or len(subgoals) == 0:
        return None

    best_idx = None
    best_dist = float('inf')

    for i, sg in enumerate(subgoals):
        if i in already_reached:
            continue
        dist = obs_distance(current_obs, sg['obs'])
        # Weight by score (prefer high-quality subgoals) and distance
        weighted_dist = dist / (1.0 + sg['score'])
        if weighted_dist < best_dist:
            best_dist = weighted_dist
            best_idx = i

    return best_idx

def compose_episode(env, skills, max_skills=3, skill_horizon=10, discrete=True, subgoals=None):
    obs, info = env.reset()
    reached_subgoals = set()

    for skill_step in range(max_skills):
        current_obs_vec = env.obs_vec(obs)

        # Strategy: if we have subgoals, pick skill that moves us toward nearest unvisited subgoal
        # Otherwise fall back to reward-based greedy selection
        best_skill = None
        best_score = -1e9

        if subgoals and len(subgoals) > 0:
            # Find nearest unreached subgoal
            target_sg_idx = find_nearest_subgoal(current_obs_vec, subgoals, reached_subgoals)

            if target_sg_idx is not None:
                target_obs = subgoals[target_sg_idx]['obs']

                # Evaluate each skill: which one gets us closest to target subgoal?
                for sk in skills:
                    # Simulate skill execution
                    o = obs
                    cum_reward = 0.0
                    final_obs = None

                    for _ in range(skill_horizon):
                        ov = env.obs_vec(o)
                        a = sk.act(ov)
                        o2, r, term, trunc, _ = env.step(a)
                        cum_reward += float(r)
                        final_obs = env.obs_vec(o2)
                        o = o2
                        if term or trunc:
                            break

                    # Score = reward + progress toward subgoal
                    if final_obs is not None:
                        initial_dist = obs_distance(current_obs_vec, target_obs)
                        final_dist = obs_distance(final_obs, target_obs)
                        progress = initial_dist - final_dist  # Positive if we got closer
                        score = cum_reward + 2.0 * progress  # Weight progress heavily
                    else:
                        score = cum_reward

                    if score > best_score:
                        best_score = score
                        best_skill = sk
            else:
                # All subgoals reached, fall back to reward maximization
                best_skill = None

        # Fallback: greedy reward-based selection (original behavior)
        if best_skill is None:
            for sk in skills:
                o = obs
                cum = 0.0
                for _ in range(skill_horizon):
                    ov = env.obs_vec(o)
                    a = sk.act(ov)
                    o2, r, term, trunc, _ = env.step(a)
                    cum += float(r)
                    o = o2
                    if term or trunc:
                        break
                if cum > best_score:
                    best_score = cum
                    best_skill = sk

        # Execute the chosen skill for real
        for _ in range(skill_horizon):
            ov = env.obs_vec(obs)
            a = best_skill.act(ov)
            obs, r, term, trunc, _ = env.step(a)

            # Check if we reached any subgoal
            if subgoals and len(subgoals) > 0:
                current_obs_vec = env.obs_vec(obs)
                for i, sg in enumerate(subgoals):
                    if i not in reached_subgoals:
                        if obs_distance(current_obs_vec, sg['obs']) < 0.1:  # Threshold for "reached"
                            reached_subgoals.add(i)

            if term or trunc:
                return True

    return False
