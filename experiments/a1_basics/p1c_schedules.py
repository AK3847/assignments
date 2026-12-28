"""Problem 1(c): learning-rate schedules and the other optimizer hyperparameters.

Every run changes a schedule or optimizer setting that parts (a) and (b) left
at its default, so none repeats an earlier run. The linear-schedule baselines
come from the p1a-v1 and p1b-v1 runs (select them by those tags).
Compute stays matched: d8 and 600k training sequences throughout.

Launch:  uv run python -m experiments.a1_basics.p1c_schedules
"""

from modal_train import launch_training_jobs
from train import TrainConfig


EXPERIMENT_KEY = "p1c-v1"

# Schedule x learning rate: does each schedule want its own peak lr?
SCHEDULES = ("cos", "constant", "wsd0.2")
LEARNING_RATES = (1e-3, 3e-3, 9e-3)

# Each entry is one run's overrides on top of the d8 default.
OTHER_RUNS = [
    # Schedule x warmup.
    dict(lr_schedule="wsd0.2", warmup_percent=0.0),
    dict(lr_schedule="wsd0.2", warmup_percent=0.1),
    # Schedule x batch size.
    dict(lr_schedule="wsd0.2", batch_size=16),
    dict(lr_schedule="wsd0.2", batch_size=256),
    # Length of the WSD decay phase (wsd0.2 at lr 3e-3 is in the grid above).
    dict(lr_schedule="wsd0.1"),
    dict(lr_schedule="wsd0.4"),
    # Other optimizer hyperparameters, on the default linear schedule.
    dict(beta2=0.99),
    dict(beta1=0.8),
    dict(beta1=0.95),
    dict(grad_norm=None),
]


def p1c_config(**overrides):
    return TrainConfig(
        run_name_suffix=EXPERIMENT_KEY,
        wandb_tags=(EXPERIMENT_KEY,),
        **overrides,
    )


RUNS = [
    p1c_config(lr_schedule=schedule, learning_rate=learning_rate)
    for schedule in SCHEDULES
    for learning_rate in LEARNING_RATES
]
RUNS += [p1c_config(**overrides) for overrides in OTHER_RUNS]


def main():
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
