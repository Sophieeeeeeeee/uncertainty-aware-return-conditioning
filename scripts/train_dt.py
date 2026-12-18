import argparse

import minari
import numpy as np
import torch
from torch import nn
from pathlib import Path

from yaml import parser

from src.udt.data import batch_dt_windows, slice_dt_window, split_episode_ids, compute_return_to_go
from src.udt.dt import DecisionTransformer

class FixedTargetEnsemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def predict_members(self, **batch):
        predictions = [member(**batch) for member in self.members]
        return torch.stack(predictions, dim=0)

    def forward(self, **batch):
        return self.predict_members(**batch).mean(dim=0)

@torch.inference_mode()
def evaluate_dt(
    model, env, device, target_return, context_length, seed=42, *,
    rtg_lambda=0.0, disagreement_scale=None, rtg_bounds=None,
    constant_rtg_reduction=0.0,
):
    model.eval()
    obs, _ = env.reset(seed=seed)
    observations = [obs]
    actions = []
    returns_to_go = [target_return]
    placeholder = np.zeros(env.action_space.shape, dtype=np.float32)
    episode_return = 0.0
    rtg_reductions = []
    clipped_steps = 0
    adjust_rtg = rtg_lambda > 0 or constant_rtg_reduction > 0

    while True:
        start = max(0, len(observations) - context_length)
        window = {
            "states": np.asarray(observations[start:], dtype=np.float32),
            "actions": np.asarray(actions[start:] + [placeholder], dtype=np.float32),
            "returns_to_go": np.asarray(
                returns_to_go[start:], dtype=np.float32
            )[:, None],
            "timesteps": np.arange(start, len(observations), dtype=np.int64),
        }
        batch = {
            name: torch.from_numpy(values).to(device)
            for name, values in batch_dt_windows([window], context_length).items()
        }

        current = len(window["timesteps"]) - 1
        log_initial_disagreement = isinstance(model, FixedTargetEnsemble) and not actions
        mean_action = None
        reduction = constant_rtg_reduction
        if rtg_lambda > 0 or log_initial_disagreement:
            member_actions = model.predict_members(**batch)[:, 0, current]
            mean_action = member_actions.mean(dim=0)
            disagreement = (
                (member_actions - mean_action).square().sum(dim=-1).mean().item()
            )
            if rtg_lambda > 0:
                reduction = rtg_lambda * (disagreement / disagreement_scale)

        base_rtg = returns_to_go[-1]
        conditioned_rtg = base_rtg
        if adjust_rtg:
            rtg_min, rtg_max = rtg_bounds
            proposed_rtg = base_rtg - reduction
            conditioned_rtg = float(np.clip(proposed_rtg, rtg_min, rtg_max))
            rtg_reductions.append(base_rtg - conditioned_rtg)
            clipped_steps += int(proposed_rtg < rtg_min or proposed_rtg > rtg_max)

            # Condition only this prediction on the adjusted RTG.
            adjusted_rtg = batch["returns_to_go"].clone()
            adjusted_rtg[0, current, 0] = conditioned_rtg
            adjusted_batch = {**batch, "returns_to_go": adjusted_rtg}
            mean_action = model(**adjusted_batch)[0, current]
        elif mean_action is None:
            mean_action = model(**batch)[0, current]

        if log_initial_disagreement:
            print(
                f"Seed {seed} | Initial disagreement: {disagreement:.6f}"
                f" | RTG: {base_rtg:.2f} -> {conditioned_rtg:.2f}"
            )
        action = mean_action.cpu().numpy()

        obs, reward, terminated, truncated, _ = env.step(action)
        actions.append(action)
        episode_return += reward

        if terminated or truncated:
            if rtg_reductions:
                median, p95 = np.percentile(rtg_reductions, [50, 95])
                print(
                    f"Seed {seed} | RTG reduction P50: {median:.2f} | P95: {p95:.2f}"
                    f" | Clipped: {clipped_steps}/{len(rtg_reductions)}"
                    f" ({clipped_steps / len(rtg_reductions):.1%})"
                )
            return len(actions), episode_return

        observations.append(obs)
        returns_to_go.append(returns_to_go[-1] - reward)

@torch.inference_mode()
def inspect_held_out_disagreement(model, dataset, device, context_length):
    model.eval()
    _, held_out_ids = split_episode_ids(dataset)
    scores = []

    for episode in dataset.iterate_episodes(held_out_ids):
        length = len(episode.actions)
        trajectory = slice_dt_window(episode, start=0, context_length=length)

        # For this first pass, sample one window every 10 steps.
        ends = range(1, length + 1, 10)
        windows = [
            {
                name: values[max(0, end - context_length):end]
                for name, values in trajectory.items()
            }
            for end in ends
        ]
        batch = {
            name: torch.from_numpy(values).to(device)
            for name, values in batch_dt_windows(windows, context_length).items()
        }

        # Each window contributes the prediction for its last valid step.
        last_steps = batch["attention_mask"].sum(dim=1) - 1
        rows = torch.arange(len(windows), device=device)
        member_actions = model.predict_members(**batch)[:, rows, last_steps]
        mean_actions = member_actions.mean(dim=0)
        disagreement = (member_actions - mean_actions).square().sum(dim=-1).mean(dim=0)
        scores.extend(disagreement.cpu().tolist())

    print(f"Held-out episodes: {len(held_out_ids)} | Sampled windows: {len(scores)}")
    print(f"Mean disagreement: {np.mean(scores):.6f}")
    for percentile in (50, 90, 95, 99):
        print(f"P{percentile}: {np.percentile(scores, percentile):.6f}")

def main():
    # default args for testing
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--dataset", default="mujoco/hopper/medium-v0")
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--target-return", type=float, default=3650.0)
    load_group = parser.add_mutually_exclusive_group()
    load_group.add_argument("--load-checkpoint", type=Path)
    load_group.add_argument("--load-ensemble", type=Path, nargs=3)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--inspect-disagreement", action="store_true")
    rtg_group = parser.add_mutually_exclusive_group()
    rtg_group.add_argument("--rtg-lambda", type=float, default=0.0)
    rtg_group.add_argument("--constant-rtg-reduction", type=float, default=0.0)
    parser.add_argument("--disagreement-scale", type=float)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--subset-seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.train_fraction <= 1:
        parser.error("--train-fraction must be between 0 and 1")
    if args.inspect_disagreement and args.load_ensemble is None:
        parser.error("--inspect-disagreement requires --load-ensemble")
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if not np.isfinite(args.rtg_lambda) or args.rtg_lambda < 0:
        parser.error("--rtg-lambda must be finite and nonnegative")
    if not np.isfinite(args.constant_rtg_reduction) or args.constant_rtg_reduction < 0:
        parser.error("--constant-rtg-reduction must be finite and nonnegative")
    if args.constant_rtg_reduction > 0 and args.load_ensemble is None:
        parser.error("--constant-rtg-reduction requires --load-ensemble")
    if args.rtg_lambda > 0:
        if args.load_ensemble is None:
            parser.error("--rtg-lambda requires --load-ensemble")
        if (
            args.disagreement_scale is None
            or not np.isfinite(args.disagreement_scale)
            or args.disagreement_scale <= 0
        ):
            parser.error("--disagreement-scale must be finite and positive")

    # Random seed
    torch.manual_seed(args.train_seed)
    rng = np.random.default_rng(args.train_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load dataset and prepare training data
    dataset = minari.load_dataset(args.dataset)
    train_ids, _ = split_episode_ids(dataset)

    if args.train_fraction < 1.0:
        subset_rng = np.random.default_rng(args.subset_seed)
        shuffled_ids = subset_rng.permutation(train_ids)

        count = max(1, int(len(train_ids) * args.train_fraction))
        train_ids = shuffled_ids[:count].tolist()

    print(
        f"Training fraction: {args.train_fraction:.0%} | "
        f"Selected episodes: {len(train_ids)}"
    )
    state_dim = dataset.observation_space.shape[0]
    action_dim = dataset.action_space.shape[0]
    context_length = 20
    model = DecisionTransformer(state_dim=state_dim, action_dim=action_dim).to(device)
    if args.load_checkpoint is not None:
        model.load_state_dict(
            torch.load(args.load_checkpoint, map_location=device, weights_only=True)
        )
        print(f"Loaded checkpoint: {args.load_checkpoint}")
    elif args.load_ensemble is not None:
        members = []
        for path in args.load_ensemble:
            member = DecisionTransformer(state_dim=state_dim, action_dim=action_dim).to(device)
            member.load_state_dict(
                torch.load(path, map_location=device, weights_only=True)
            )
            members.append(member)
            print(f"Loaded ensemble member: {path}")

        model = FixedTargetEnsemble(members)
    else:
        trajectories = [
            slice_dt_window(episode, start=0, context_length=len(episode.actions))
            for episode in dataset.iterate_episodes(train_ids)
        ]

        # Compute sampling probabilities
        lengths = np.array([len(trajectory["actions"]) for trajectory in trajectories])
        sampling_weights = lengths
        if args.bootstrap:
            num_trajectories = len(trajectories)
            sampled_indices = rng.integers(
                0, num_trajectories, size=num_trajectories
            )
            episode_counts = np.bincount(
                sampled_indices, minlength=num_trajectories
            )
            sampling_weights = lengths * episode_counts

        probabilities = sampling_weights / sampling_weights.sum()

        batch_size = 16
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        print(f"Device: {device} | Training episodes: {len(trajectories)}")

        # Train DT
        for step in range(1, args.steps + 1):
            indices = rng.choice(len(trajectories), size=batch_size, p=probabilities)
            windows = []
            for index in indices:
                end = int(rng.integers(1, lengths[index] + 1))
                start = max(0, end - context_length)
                windows.append({
                    name: values[start:end]
                    for name, values in trajectories[index].items()
                })

            batch = {
                name: torch.from_numpy(values).to(device)
                for name, values in batch_dt_windows(windows, context_length).items()
            }
            valid_steps = batch["attention_mask"]

            optimizer.zero_grad()
            predictions = model(**batch)
            loss = nn.functional.mse_loss(
                predictions[valid_steps], batch["actions"][valid_steps]
            )
            assert torch.isfinite(loss), "DT training loss is not finite"
            loss.backward()
            optimizer.step()

            if step == 1 or step % 5000 == 0 or step == args.steps:
                print(f"Step {step} | Loss: {loss.item():.4f}")

        if args.checkpoint is not None:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.checkpoint)
            print(f"Saved checkpoint: {args.checkpoint}")

    if args.inspect_disagreement:
        inspect_held_out_disagreement(model, dataset, device, context_length)
        return

    rtg_bounds = None
    if args.rtg_lambda > 0 or args.constant_rtg_reduction > 0:
        train_rtg = np.concatenate([
            compute_return_to_go(episode.rewards)
            for episode in dataset.iterate_episodes(train_ids)
        ])
        rtg_bounds = (float(train_rtg.min()), float(train_rtg.max()))
        print(f"Training RTG bounds: {rtg_bounds}")

    env = dataset.recover_environment()
    episode_returns = []
    try:
        print(f"Target return: {args.target_return:.2f}")
        for seed in args.eval_seeds:
            steps, episode_return = evaluate_dt(
                model, env, device, args.target_return, context_length,
                seed=seed,
                rtg_lambda=args.rtg_lambda,
                disagreement_scale=args.disagreement_scale,
                rtg_bounds=rtg_bounds,
                constant_rtg_reduction=args.constant_rtg_reduction,
            )
            episode_returns.append(episode_return)
            print(f"Seed {seed} | Steps: {steps} | Episode return: {episode_return:.2f}")
    finally:
        env.close()

    print(f"Mean return: {np.mean(episode_returns):.2f}")
    if len(episode_returns) > 1:
        print(f"Return std: {np.std(episode_returns, ddof=1):.2f}")
        print(f"Return P25: {np.percentile(episode_returns, 25):.2f}")

if __name__ == "__main__":
    main()
