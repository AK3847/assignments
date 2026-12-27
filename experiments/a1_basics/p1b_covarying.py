"""Problem 1(b): paired sweeps for hyperparameters that may co-vary.

Two grids around the d8 default, each varying learning rate together with one
other hyperparameter:

  * learning rate x batch size
  * learning rate x weight decay

Only grid points that part (a) did not already run are launched here; the
shared row and column come from the p1a-v1 runs (select them by that tag).
Compute stays matched: d8 and 600k training sequences throughout.

Launch:  uv run python -m experiments.a1_basics.p1b_covarying
"""

from modal_train import launch_training_jobs
from train import TrainConfig


EXPERIMENT_KEY = "p1b-v1"

# Learning rate x batch size. Part (a) already has lr 3e-3 at every batch size
# and every lr at batch 64, so this fills in the off-axis points. Ordered by
# priority: the core 2 x 4 block first, then the corners that test whether
# small batches want a lower lr and large batches a higher one.
LR_X_BATCH = [
    (learning_rate, batch_size)
    for batch_size in (32, 128, 256, 16)
    for learning_rate in (1e-3, 9e-3)
] + [
    (2.7e-2, 128),
    (2.7e-2, 256),
    (3e-4, 32),
    (3e-4, 16),
]

# Learning rate x weight decay. Part (a) has lr 3e-3 at every weight decay and
# every lr at weight decay 0.1. Several points share a product lr * wd with a
# part (a) run (e.g. 1e-3 x 0.3 = 3e-3 x 0.1), which tests whether AdamW's
# effective decay lr * wd is what matters.
LR_X_WEIGHT_DECAY = [
    (learning_rate, weight_decay)
    for learning_rate in (1e-3, 9e-3)
    for weight_decay in (0.03, 0.3, 1.0)
]


def p1b_config(**overrides):
    return TrainConfig(
        run_name_suffix=EXPERIMENT_KEY,
        wandb_tags=(EXPERIMENT_KEY,),
        **overrides,
    )


RUNS = [
    p1b_config(learning_rate=learning_rate, weight_decay=weight_decay)
    for learning_rate, weight_decay in LR_X_WEIGHT_DECAY
]
RUNS += [
    p1b_config(learning_rate=learning_rate, batch_size=batch_size)
    for learning_rate, batch_size in LR_X_BATCH
]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
