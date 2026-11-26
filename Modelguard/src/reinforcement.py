"""Bounded Q-learning helpers and worker entry point for allowlisted Gymnasium."""

import multiprocessing
import queue
import time

import numpy as np


TRAIN_EPISODE_LIMIT = 5000
EVALUATION_EPISODE_LIMIT = 200
WORKER_TIMEOUT_SECONDS = 45


def train_q_learning(env, episodes, evaluation_episodes, seed, learning_rate=0.8,
                     discount=0.95, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
    """Train/evaluate a Q table on a finite discrete observation/action environment."""
    states = getattr(getattr(env, "observation_space", None), "n", None)
    actions = getattr(getattr(env, "action_space", None), "n", None)
    if not isinstance(states, int) or not isinstance(actions, int) or states > 128 or actions > 16:
        raise ValueError("Q-learning requires a discrete environment with at most 128 states and 16 actions.")
    max_steps = min(200, int(getattr(getattr(env, "spec", None), "max_episode_steps", 200) or 200))
    q_table = np.zeros((states, actions), dtype=np.float64)
    rng = np.random.default_rng(seed)
    training_returns = []

    for episode in range(episodes):
        state, _info = env.reset(seed=seed + episode)
        episode_return = 0.0
        for _step in range(max_steps):
            if rng.random() < epsilon:
                action = int(rng.integers(actions))
            else:
                action = int(np.argmax(q_table[state]))
            next_state, reward, terminated, truncated, _info = env.step(action)
            target = float(reward)
            if not terminated:
                target += discount * float(np.max(q_table[next_state]))
            q_table[state, action] += learning_rate * (target - q_table[state, action])
            state = int(next_state)
            episode_return += float(reward)
            if terminated or truncated:
                break
        training_returns.append(episode_return)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    evaluation_returns = []
    episode_lengths = []
    successes = 0
    for episode in range(evaluation_episodes):
        state, _info = env.reset(seed=seed + 1_000_000 + episode)
        episode_return = 0.0
        length = 0
        for _step in range(max_steps):
            action = int(np.argmax(q_table[state]))
            state, reward, terminated, truncated, _info = env.step(action)
            episode_return += float(reward)
            length += 1
            if terminated or truncated:
                break
        evaluation_returns.append(episode_return)
        episode_lengths.append(length)
        successes += int(episode_return > 0)

    return {
        "q_table": q_table,
        "training_returns": training_returns,
        "evaluation_returns": evaluation_returns,
        "episode_lengths": episode_lengths,
        "successes": successes,
        "max_steps": max_steps,
    }


def evaluate_q_table(env, q_table, evaluation_episodes, seed):
    q_table = np.asarray(q_table, dtype=np.float64)
    states = getattr(getattr(env, "observation_space", None), "n", None)
    actions = getattr(getattr(env, "action_space", None), "n", None)
    if q_table.ndim != 2 or q_table.shape != (states, actions) or not np.isfinite(q_table).all():
        raise ValueError("Saved Q-table does not match the selected environment spaces.")
    max_steps = min(200, int(getattr(getattr(env, "spec", None), "max_episode_steps", 200) or 200))
    returns, lengths, successes = [], [], 0
    for episode in range(evaluation_episodes):
        state, _info = env.reset(seed=seed + 1_000_000 + episode)
        reward_sum, length = 0.0, 0
        for _step in range(max_steps):
            state, reward, terminated, truncated, _info = env.step(int(np.argmax(q_table[state])))
            reward_sum += float(reward)
            length += 1
            if terminated or truncated:
                break
        returns.append(reward_sum)
        lengths.append(length)
        successes += int(reward_sum > 0)
    return {"q_table": q_table, "training_returns": [], "evaluation_returns": returns,
            "episode_lengths": lengths, "successes": successes, "max_steps": max_steps}


def summarize_result(result, config):
    returns = np.asarray(result["evaluation_returns"], dtype=float)
    lengths = np.asarray(result["episode_lengths"], dtype=float)
    rewards = np.asarray(result["training_returns"], dtype=float)
    return {
        "environment": config["environment"], "map_size": config["map_size"],
        "algorithm": "Tabular Q-learning", "training_episodes": int(config["episodes"]),
        "evaluation_episodes": len(returns), "seed": int(config["seed"]),
        "random_slippery": bool(config["slippery"]),
        "mean_return": round(float(returns.mean()), 5), "median_return": round(float(np.median(returns)), 5),
        "std_return": round(float(returns.std(ddof=1)) if len(returns) > 1 else 0.0, 5),
        "min_return": round(float(returns.min()), 5), "max_return": round(float(returns.max()), 5),
        "mean_episode_length": round(float(lengths.mean()), 3),
        "success_rate": round(float(result["successes"] / len(returns)), 5),
        "training_reward_history": [round(float(value), 5) for value in rewards],
        "evaluation_returns": [round(float(value), 5) for value in returns],
        "episode_lengths": [int(value) for value in lengths],
        "termination_note": "Gymnasium terminated/truncated flags ended each episode; success is a positive episode return in FrozenLake.",
    }


def _gym_worker(payload, output_queue):
    try:
        try:
            import gymnasium as gym
        except ImportError as exc:
            raise RuntimeError("Gymnasium is missing. Install core dependencies with `py -3.13 -m pip install -r requirements.txt`.") from exc
        if payload["environment"] != "FrozenLake-v1":
            raise ValueError("Only the allowlisted FrozenLake-v1 environment is supported.")
        env = gym.make("FrozenLake-v1", map_name=payload["map_size"], is_slippery=payload["slippery"])
        try:
            if payload["mode"] == "evaluate":
                q_table = np.asarray(payload["q_table"], dtype=np.float64)
                result = evaluate_q_table(env, q_table, payload["evaluation_episodes"], payload["seed"])
            else:
                result = train_q_learning(env, payload["episodes"], payload["evaluation_episodes"],
                                          payload["seed"], learning_rate=payload["learning_rate"],
                                          discount=payload["discount"], epsilon=payload["epsilon"],
                                          epsilon_min=payload["epsilon_min"], epsilon_decay=payload["epsilon_decay"])
            result["summary"] = summarize_result(result, payload)
            result["q_table"] = result["q_table"].tolist()
            output_queue.put({"ok": True, "result": result})
        finally:
            env.close()
    except Exception as exc:
        output_queue.put({"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:400]}"})


def run_isolated_gym(payload, timeout=WORKER_TIMEOUT_SECONDS):
    """Run allowlisted Gymnasium operations out of process with a hard timeout."""
    context = multiprocessing.get_context("spawn")
    output_queue = context.Queue(maxsize=1)
    worker = context.Process(target=_gym_worker, args=(payload, output_queue), daemon=True)
    started = time.monotonic()
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        worker.terminate()
        worker.join(3)
        output_queue.close()
        raise ValueError(f"Environment worker exceeded the {timeout}-second time limit and was stopped.")
    try:
        outcome = output_queue.get(timeout=1)
    except queue.Empty as exc:
        raise ValueError(f"Environment worker exited without a result (exit code {worker.exitcode}).") from exc
    finally:
        output_queue.close()
    if not outcome.get("ok"):
        raise ValueError(outcome.get("error", "Environment evaluation failed."))
    result = outcome["result"]
    result["worker_seconds"] = round(time.monotonic() - started, 3)
    return result


def bounded_int(value, label, minimum, maximum):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a whole number.")
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{label} must be between {minimum} and {maximum}.")
    return parsed


def bounded_float(value, label, minimum, maximum):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number.")
    if not np.isfinite(parsed) or parsed < minimum or parsed > maximum:
        raise ValueError(f"{label} must be between {minimum} and {maximum}.")
    return parsed
