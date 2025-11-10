
import numpy as np

def goal_dist(env, obs_vec):
    # Heuristic
    return np.linalg.norm(obs_vec) * 0.0

def success(env, obs):
    return False

def obs_distance(obs1, obs2):
    """L2 distance between observations."""
    return np.linalg.norm(obs1.flatten() - obs2.flatten())

def find_nearest_subgoal(current_obs, subgoals, already_reached):
    """Nearest unreached subgoal."""
    if not subgoals or len(subgoals) == 0:
        return None

    best_idx = None
    best_dist = float('inf')

    for i, sg in enumerate(subgoals):
        if i in already_reached:
            continue
        dist = obs_distance(current_obs, sg['obs'])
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

        best_skill = None
        best_score = -1e9

        if subgoals and len(subgoals) > 0:
            target_sg_idx = find_nearest_subgoal(current_obs_vec, subgoals, reached_subgoals)

            if target_sg_idx is not None:
                target_obs = subgoals[target_sg_idx]['obs']

                # Evaluate each skill: which gets us closest to target?
                for sk in skills:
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

                    if final_obs is not None:
                        initial_dist = obs_distance(current_obs_vec, target_obs)
                        final_dist = obs_distance(final_obs, target_obs)
                        progress = initial_dist - final_dist
                        score = cum_reward + 2.0 * progress
                    else:
                        score = cum_reward

                    if score > best_score:
                        best_score = score
                        best_skill = sk
            else:
                best_skill = None

        # Fallback: greedy reward-based selection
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

        # Execute chosen skill
        for _ in range(skill_horizon):
            ov = env.obs_vec(obs)
            a = best_skill.act(ov)
            obs, r, term, trunc, _ = env.step(a)

            # Check if reached any subgoal
            if subgoals and len(subgoals) > 0:
                current_obs_vec = env.obs_vec(obs)
                for i, sg in enumerate(subgoals):
                    if i not in reached_subgoals:
                        if obs_distance(current_obs_vec, sg['obs']) < 0.1:
                            reached_subgoals.add(i)

            if term or trunc:
                return True

    return False
