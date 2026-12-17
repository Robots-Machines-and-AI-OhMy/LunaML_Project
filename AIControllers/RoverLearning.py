"""
Primary Author: Jason Dexter
"""
from pathlib import Path
from tempfile import NamedTemporaryFile


MODELS = ("mlp", "gru", "transformer")
FORMAT = "rover_navigation_v2"


def checkpoint_model(checkpoint):
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != FORMAT:
        raise ValueError("Expected a checkpoint in the current rover format.")
    backend = checkpoint.get("backend")
    if backend not in MODELS:
        raise ValueError(f"Unknown rover model in checkpoint: {backend}")
    if {"model", "optimizer", "updates", "physics_steps", "arena"} - checkpoint.keys():
        raise ValueError("Checkpoint is missing required training state.")
    return backend


def load_checkpoint(path, model=None):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    actual = checkpoint_model(checkpoint)
    if model is not None and model != actual:
        raise ValueError(f"{path} was saved for --model {actual}, but --model {model} was selected.")
    return checkpoint


def save_checkpoint(folder, checkpoint):
    import torch

    snapshot = folder / f"{checkpoint['backend']}{checkpoint['updates']}.pt"
    folder.mkdir(parents=True, exist_ok=True)
    # Finish writing the temporary file before replacing the checkpoint.
    with NamedTemporaryFile(dir=folder, prefix=f".{snapshot.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(snapshot)
    finally:
        temporary.unlink(missing_ok=True)
    return snapshot


class EpisodeMetrics:
    """Count outcomes per completed goal attempt."""

    OUTCOMES = ("goal", "boulder", "hole", "wall", "timeout")

    def __init__(self, position):
        import torch

        self.counts = position.new_zeros(1 + len(self.OUTCOMES), dtype=torch.long)

    def record(self, finished, success, boulder, hole, wall, timeout):
        import torch

        self.counts += torch.stack(
            tuple(flags.sum() for flags in (finished, success, boulder, hole, wall, timeout))
        )

    def read(self):
        attempts, *counts = self.counts.tolist()
        return dict(attempts=attempts, **dict(zip(self.OUTCOMES, counts)))

    @classmethod
    def percentages(cls, summary):
        attempts = summary["attempts"]
        return {key: 100 * summary[key] / attempts if attempts else None for key in cls.OUTCOMES}

    @classmethod
    def csv_row(cls, summary):
        return {**summary, **{f"{key}_pct": value for key, value in cls.percentages(summary).items()}}

    @classmethod
    def describe(cls, summary):
        percentages = cls.percentages(summary)
        outcomes = [
            f"{key}={value:.1f}%" if value is not None else f"{key}=n/a"
            for key, value in percentages.items()
        ]
        return " | ".join([f"attempts={summary['attempts']}", *outcomes])


SEQUENCE_LENGTH = 32
MINIBATCH_SIZE = 256
PPO_EPOCHS = 4
PPO_KL_LIMIT = 1.5 * 0.015


def feed_forward_batches(model, observations, active, targets):
    import torch

    observations = tuple(torch.stack(field).flatten(0, 1) for field in zip(*observations))
    targets = [target.flatten(0, 1) for target in targets]
    valid = active.flatten().nonzero().flatten()
    for _ in range(PPO_EPOCHS):
        order = torch.randperm(len(valid), device=valid.device)
        for indices in order.split(MINIBATCH_SIZE):
            batch = valid[indices]
            inputs = tuple(field[batch] for field in observations)
            yield model(inputs), [target[batch] for target in targets]


def recurrent_batches(model, inputs, active, targets):
    import torch

    observations, hidden = map(torch.stack, zip(*inputs))
    steps, worlds = active.shape
    offsets = torch.arange(min(steps, SEQUENCE_LENGTH), device=active.device)
    starts = torch.arange(0, steps, SEQUENCE_LENGTH, device=active.device)
    # Shuffle chunks while keeping each rover's frames in time order.
    for _ in range(PPO_EPOCHS):
        order = torch.randperm(len(starts) * worlds, device=active.device)
        for batch in order.split(MINIBATCH_SIZE // SEQUENCE_LENGTH):
            start, world = starts[batch // worlds], batch % worlds
            step = start[None, :] + offsets[:, None]
            in_rollout = step < steps
            step = step.clamp_max(steps - 1)
            valid = in_rollout & active[step, world]
            if valid.any():
                frames = observations[step, world]
                features = model.sequence(frames, hidden[start, world], valid)
                yield model.action_and_value(features[valid], frames[valid]), [
                    target[step, world][valid] for target in targets
                ]


def train_ppo(model, optimizer, rollout, next_value):
    import torch
    from .MLP_GRU import RecurrentPolicy

    observations, *fields = zip(*rollout)
    actions, old_log_probs, values, rewards, done, active = map(torch.stack, fields)
    advantages = torch.zeros_like(rewards)
    advantage = torch.zeros_like(next_value)
    # Work backwards so each step can use the following step's advantage.
    for step in reversed(range(len(rollout))):
        continues = ~done[step]
        delta = rewards[step] + 0.99 * next_value * continues - values[step]
        advantage = (delta + 0.99 * 0.95 * continues * advantage) * active[step]
        advantages[step] = advantage
        next_value = values[step]

    returns = advantages + values
    valid_advantages = advantages[active]
    if not len(valid_advantages):
        return False
    if len(valid_advantages) > 1:
        advantages[active] = (
            (valid_advantages - valid_advantages.mean()) / (valid_advantages.std(unbiased=False) + 1e-8)
        )

    batches = recurrent_batches if isinstance(model, RecurrentPolicy) else feed_forward_batches
    targets = actions, old_log_probs, advantages, returns
    updated = False
    for (distribution, value), (action, old_log_prob, advantage, target_return) in batches(
        model, observations, active, targets,
    ):
        log_probs = distribution.log_prob(action).sum(dim=-1)
        log_ratio = log_probs - old_log_prob
        ratio = log_ratio.exp()
        with torch.no_grad():
            kl = ((ratio - 1) - log_ratio).mean()
        if kl > PPO_KL_LIMIT:
            break
        gain = ratio * advantage
        clipped_gain = ratio.clamp(0.8, 1.2) * advantage
        policy_loss = -torch.minimum(gain, clipped_gain).mean()
        value_loss = (value - target_return).square().mean()
        entropy = distribution.entropy().sum(dim=-1).mean()
        loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
        optimizer.zero_grad()
        loss.backward()
        model.clip_gradients(0.5)
        optimizer.step()
        updated = True
        with torch.no_grad():
            model.log_std.clamp_(-3, 0)
    return updated
