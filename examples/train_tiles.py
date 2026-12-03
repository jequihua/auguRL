"""Train a tile policy for two iterations, then continue to a third."""

# --8<-- [start:train]
from tempfile import TemporaryDirectory

from tiles import build_problem

from augurl.io import RunSettings
from augurl.rl.run_training import train_run


def prepare(settings, continuing, summary):
    return build_problem, None


def show(summary):
    print(summary["iterations"], len(summary["launches"]), summary["stop_reason"])


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        settings = RunSettings(
            run_folder=folder,
            iterations=2,
            hours=1,
            num_env_runners=0,
            train_batch_size=8,
            minibatch_size=4,
            num_epochs=1,
            hidden=8,
        )
        show(train_run(settings, prepare))
        longer = settings.model_copy(update={"iterations": 3})
        show(train_run(longer, prepare, continue_run=True))
# --8<-- [end:train]
