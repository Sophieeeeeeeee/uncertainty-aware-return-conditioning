import numpy as np


def iter_bc_samples(dataset, episode_ids):
    for episode in dataset.iterate_episodes(episode_ids):
        observations = np.asarray(episode.observations[:-1], dtype=np.float32)
        actions = np.asarray(episode.actions, dtype=np.float32)
        yield observations, actions

def split_episode_ids(dataset, train_fraction=0.8, seed=42):
    episode_ids = np.sort(dataset.episode_indices)
    shuffled_ids = np.random.default_rng(seed).permutation(episode_ids)
    split = int(train_fraction * len(shuffled_ids))
    return shuffled_ids[:split].tolist(), shuffled_ids[split:].tolist()

def compute_return_to_go(rewards):
    return np.cumsum(rewards[::-1], dtype=np.float64)[::-1].copy()

def select_top_return_episodes(dataset, episode_ids, fraction=0.1):
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be between 0 and 1")

    ranked = []
    for episode in dataset.iterate_episodes(episode_ids):
        total_return = float(np.sum(episode.rewards, dtype=np.float64))
        ranked.append((int(episode.id), total_return))

    ranked.sort(key=lambda pair: (-pair[1], pair[0]))
    count = max(1, int(len(ranked) * fraction))
    return ranked[:count]

def slice_dt_window(episode, start, context_length=20):
    if start < 0 or context_length < 1:
        raise ValueError("start must be nonnegative and context_length must be positive")

    stop = start + context_length
    if stop > len(episode.actions):
        raise ValueError("window extends past the end of the episode")

    episode_rtg = compute_return_to_go(episode.rewards)

    return {
        "states": np.asarray(episode.observations[start:stop], dtype=np.float32),
        "actions": np.asarray(episode.actions[start:stop], dtype=np.float32),
        "returns_to_go": episode_rtg[start:stop, None].astype(np.float32),
        "timesteps": np.arange(start, stop, dtype=np.int64),
    }

def batch_dt_windows(windows, context_length=20):
    lengths = [len(window["timesteps"]) for window in windows]
    if not lengths or min(lengths) < 1 or max(lengths) > context_length:
        raise ValueError("each window must contain 1 to context_length steps")

    batch = {}
    for name, values in windows[0].items():
        shape = (len(windows), context_length, *values.shape[1:])
        batch[name] = np.zeros(shape, dtype=values.dtype)

    attention_mask = np.zeros((len(windows), context_length), dtype=bool)
    for row, (window, length) in enumerate(zip(windows, lengths)):
        for name, values in window.items():
            batch[name][row, :length] = values
        attention_mask[row, :length] = True

    batch["attention_mask"] = attention_mask
    return batch