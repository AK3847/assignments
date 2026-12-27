"""Problem 1(a): one-at-a-time hyperparameter sweeps around the d8 default.

Compute stays matched: the model (d8) and num_train_sequences (600k) are fixed,
so every run sees the same 614.4M tokens. Changing batch_size changes only the
number of optimizer steps (600k / batch_size).

Launch:  uv run python -m experiments.a1_basics.p1_hyperparameters
"""

from modal_train import launch_training_jobs
from train import TrainConfig


# Bump this (e.g. "p1a-v2") if you change the sweep and rerun it, so plots and
# run names do not mix old and new runs.
EXPERIMENT_KEY = "p1a-v1"

# Each sweep varies one hyperparameter on a roughly x3 log grid (x2 for batch
# size); every other setting stays at the TrainConfig default. The default
# values themselves (lr 3e-3, bs 64, warmup 0.01, wd 0.1) come from the
# shared baseline run below, so they are not repeated here.
SWEEPS = {
    "learning_rate": [3e-4, 1e-3, 9e-3, 2.7e-2],
    "batch_size": [16, 32, 128, 256],
    "warmup_percent": [0.0, 0.003, 0.03, 0.1],
    "weight_decay": [0.0, 0.01, 0.03, 0.3, 1.0],
}

# Extra copies of the baseline (which uses seed 42) with different model and
# data seeds, to estimate the noise floor (run-to-run spread) before reading
# anything into small loss differences.
NOISE_SEEDS = [69, 96]


def p1a_config(**overrides):
    return TrainConfig(
        run_name_suffix=EXPERIMENT_KEY,
        wandb_tags=(EXPERIMENT_KEY,),
        **overrides,
    )


RUNS = [p1a_config()]  # baseline: every hyperparameter at its default
RUNS += [p1a_config(model_seed=seed, data_seed=seed) for seed in NOISE_SEEDS]
RUNS += [
    p1a_config(**{name: value})
    for name, values in SWEEPS.items()
    for value in values
]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
