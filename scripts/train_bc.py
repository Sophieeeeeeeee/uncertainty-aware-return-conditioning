from itertools import islice

import minari
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import argparse
from pathlib import Path

from src.udt.data import (
    iter_bc_samples,
    select_top_return_episodes,
    split_episode_ids,
)

def repeat_batches(loader):
    while True:
        yield from loader

def main():
    # default args for testing
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--dataset", default="mujoco/hopper/medium-v0")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--load-checkpoint", type=Path)
    eval_group = parser.add_mutually_exclusive_group()
    eval_group.add_argument("--eval-episodes", type=int, default=1)
    eval_group.add_argument("--eval-seeds", type=int, nargs="+")
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--top-return-fraction", type=float)
    args = parser.parse_args()

    # Validate arguments
    if args.steps < 1:
        parser.error("--steps must be at least 1")

    if args.eval_episodes < 1:
        parser.error("--eval-episodes must be at least 1")

    # Random seed
    torch.manual_seed(args.train_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = minari.load_dataset(args.dataset)
    state_dim = dataset.observation_space.shape[0]
    action_dim = dataset.action_space.shape[0]

    # BC policy
    model = nn.Sequential(
        nn.Linear(state_dim, 64),
        nn.ReLU(),
        nn.Linear(64, action_dim),
        nn.Tanh(),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    if args.load_checkpoint is not None:
        model.load_state_dict(
            torch.load(args.load_checkpoint, map_location=device, weights_only=True)
        )
        print(f"Loaded checkpoint: {args.load_checkpoint}")
    else:
        train_ids, _ = split_episode_ids(dataset)

        # Filter top-return episodes
        if args.top_return_fraction is not None:
            selected = select_top_return_episodes(
                dataset, train_ids, fraction=args.top_return_fraction
            )
            print(f"Filtered training episodes: {len(selected)} / {len(train_ids)}")
            train_ids = [episode_id for episode_id, _ in selected]

        episodes = list(iter_bc_samples(dataset, train_ids))
            # Prepare training batches
        observations, actions = zip(*episodes)
        samples = TensorDataset(
            torch.from_numpy(np.concatenate(observations)),
            torch.from_numpy(np.concatenate(actions)),
        )
        batches = DataLoader(samples, batch_size=64, shuffle=True)

        print(f"Training episodes: {len(episodes)}")
        print(f"Device: {device} | Training samples: {len(samples)}")

        # Training loop
        for step, (obs, act) in enumerate(islice(repeat_batches(batches), args.steps), start=1):
            optimizer.zero_grad()
            predictions = model(obs.to(device))
            loss = nn.functional.mse_loss(predictions, act.to(device))
            loss.backward()
            optimizer.step()
            print(f"Step {step:02d} | Loss: {loss.item():.4f}")

        # Save checkpoint and evaluate
        if args.checkpoint is not None:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.checkpoint)
            print(f"Saved checkpoint: {args.checkpoint}")

    model.eval()
    env = dataset.recover_environment()

    episode_returns = []
    eval_seeds = args.eval_seeds or range(42, 42 + args.eval_episodes)

    # Evaluation loop
    try:
        with torch.inference_mode():
            for eval_seed in eval_seeds:
                obs, _ = env.reset(seed=eval_seed)
                episode_return = 0.0
                steps = 0

                while True:
                    obs_tensor = torch.as_tensor(
                        obs, dtype=torch.float32, device=device
                    )
                    action = model(obs_tensor).cpu().numpy()
                    obs, reward, terminated, truncated, _ = env.step(action)
                    episode_return += reward
                    steps += 1

                    if terminated or truncated:
                        break

                episode_returns.append(episode_return)
                print(f"Seed {eval_seed} | Steps: {steps} | Return: {episode_return:.2f}")
    finally:
        env.close()

    print(f"Mean return over {len(episode_returns)} episodes: {np.mean(episode_returns):.2f}")
    if len(episode_returns) > 1:
        print(f"Return std: {np.std(episode_returns, ddof=1):.2f}")
        print(f"Return P25: {np.percentile(episode_returns, 25):.2f}")

if __name__ == "__main__":
    main()