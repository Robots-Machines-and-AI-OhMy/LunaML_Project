"""
Primary Author: All

This is the main training calling file.
"""

import argparse
import csv
from pathlib import Path

from AIControllers.RoverLearning import MODELS, EpisodeMetrics, load_checkpoint
from Simulation.RoverSimulation import PHYSICS_HZ, configure_runtime, run_training


def main():
    # Get everything from command line
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=MODELS, required=True,
        help="mlp and transformer use a local obstacle map. gru uses recurrent RGB/depth features.",
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda", help="Simulation device (default: cuda).",
    )
    parser.add_argument("--num-envs", type=int, default=128, help="Number of rover worlds (default: 128).")
    parser.add_argument(
        "--viz", choices=("none", "newton_gl"), default="none", help="Visualization (default: none).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Training seed (default: 42).")
    parser.add_argument("--checkpoint-updates", type=int, default=10, help="Updates between checkpoints (default: 10).")
    parser.add_argument(
        "--max-simulated-seconds", type=int, default=0, help="Additional simulated seconds to train (default: 0, until stopped).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"), help="Output directory (default: checkpoints).")
    parser.add_argument("--resume", type=Path, help="Checkpoint to resume from.")
    args = parser.parse_args()

    # Set up all the files and load checkpoint if --resume
    project = Path(__file__).parent
    resume = project / args.resume if args.resume is not None else None
    device = configure_runtime(args.device)

    checkpoint = load_checkpoint(resume, args.model) if resume else None

    folder = project / args.output_dir / args.model
    folder.mkdir(parents=True, exist_ok=True)
    metrics = folder / "training.csv"
    print(f"Training {args.model}. Metrics and checkpoints: {folder}", flush=True)
    counts = dict.fromkeys(("attempts", *EpisodeMetrics.OUTCOMES), 0)
    # Just logging metrics during training, this was mostly a debug thing but we haven't taken it out yet
    with metrics.open("w", newline="", encoding="utf-8") as file:
        columns = ["update", "arena", "physics_steps", "simulated_seconds", *EpisodeMetrics.csv_row(counts)]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        file.flush()

        def report(update, arena, physics_steps, summary):
            seconds = physics_steps / PHYSICS_HZ
            writer.writerow({
                "update": update, "arena": arena, "physics_steps": physics_steps, "simulated_seconds": seconds,
                **EpisodeMetrics.csv_row(summary),
            })
            file.flush()
            print(
                f"[arena {arena} | update {update} | {seconds:.1f} s] {EpisodeMetrics.describe(summary)}",
                flush=True,
            )

        # And just train it
        run_training(
            device,
            args.model,
            num_envs=args.num_envs,
            seed=args.seed,
            max_steps=args.max_simulated_seconds * PHYSICS_HZ,
            checkpoint_updates=args.checkpoint_updates,
            checkpoint=checkpoint,
            folder=folder,
            report=report,
            viz=args.viz,
        )


if __name__ == "__main__":
    main()
