"""
Primary Author: All
Gavin did much of the evaluation pipeline work,
which is basically running one rover per worker and recording what happens
while setting all the seeds and stuff correctly
"""

import argparse
import csv
import sys
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path

from Simulation.RoverSimulation import PHYSICS_HZ, VIDEO_SIZE, VideoRecorder, configure_runtime, evaluate_case, view
from AIControllers.RoverLearning import EpisodeMetrics, checkpoint_model, load_checkpoint


_worker_settings = None


def _init_worker(backend, checkpoint, steps):
    global _worker_settings
    _worker_settings = (backend, checkpoint, steps)


def _evaluate_seed(seed):
    # Get evaluation from the seed
    backend, checkpoint, steps = _worker_settings
    return evaluate_case(configure_runtime("cuda"), backend, checkpoint, seed, steps)


def evaluate(args, parser):
    # Get the number of workers (concurrent evaluations) to run
    workers = min(args.workers, args.seeds)

    device = configure_runtime(args.device)
    checkpoint = load_checkpoint(args.checkpoint)

    # Load model & set seeds
    backend = checkpoint_model(checkpoint)
    output = args.output or Path(__file__).with_name("evaluations") / f"{backend}.csv"
    steps = args.seconds_per_seed * PHYSICS_HZ
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    total = dict.fromkeys(("attempts", *EpisodeMetrics.OUTCOMES), 0)

    output.parent.mkdir(parents=True, exist_ok=True)
    file = output.open("x", newline="", encoding="utf-8")

    with file:
        print(f"Evaluating {args.checkpoint} ({backend}) with {workers} worker(s). Metrics: {output}", flush=True)
        fields = ["seed", "simulated_seconds", *EpisodeMetrics.csv_row(total)]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        file.flush()

        pool_context = get_context("spawn").Pool(
            workers, initializer=_init_worker, initargs=(backend, checkpoint, steps),
        ) if workers > 1 else nullcontext()
        with pool_context as pool:
            results = pool.imap(_evaluate_seed, seeds) if pool is not None else (
                evaluate_case(device, backend, checkpoint, seed, steps) for seed in seeds
            )
            # Write the seed, how long it simulated, and all metrics
            for seed, summary in zip(seeds, results):
                writer.writerow({
                    "seed": seed,
                    "simulated_seconds": args.seconds_per_seed,
                    **EpisodeMetrics.csv_row(summary),
                })
                file.flush()
                for key in total:
                    total[key] += summary[key]
                print(f"[seed {seed}] {EpisodeMetrics.describe(summary)}", flush=True)

        # Write totals
        writer.writerow({
            "seed": "total",
            "simulated_seconds": args.seeds * args.seconds_per_seed,
            **EpisodeMetrics.csv_row(total),
        })
    print(f"[total] {EpisodeMetrics.describe(total)}", flush=True)


def watch(args, parser):
    # Recording
    recorder = VideoRecorder(args.record) if args.record else None
    view(args.device, args.checkpoint, recorder=recorder)
    if recorder:
        recorder.close()


def main():
    # Parse arguments from command line to get this to work.
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    score = commands.add_parser("evaluate", help="Score a checkpoint on fixed seeds.")
    viewer = commands.add_parser("watch", help="Watch a checkpoint drive the rover.")
    for command, run in ((score, evaluate), (viewer, watch)):
        command.set_defaults(run=run, command_parser=command)

    for command in (score, viewer):
        command.add_argument("checkpoint", type=Path, help="Path to a saved rover checkpoint.")
    score.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Simulation device (default: cpu).")
    score.add_argument("--seed-start", type=int, default=10_000, help="First evaluation seed (default: 10000).")
    score.add_argument("--seeds", type=int, default=50, help="Number of consecutive seeds (default: 50).")
    score.add_argument("--seconds-per-seed", type=int, default=900, help="Simulated seconds per seed (default: 900).")
    score.add_argument("--workers", type=int, default=1, help="CUDA evaluation processes (default: 1).")
    score.add_argument("--output", type=Path, help="Path to a new evaluation CSV (default: evaluations/<model>.csv).")
    viewer.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    viewer.add_argument("--record", type=Path, metavar="PATH", help=f"Record the viewer to a {VIDEO_SIZE[1]}p MP4")

    args = parser.parse_args()
    return args.run(args, args.command_parser)


if __name__ == "__main__":
    sys.exit(main())
