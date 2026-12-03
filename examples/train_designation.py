"""Train a protection policy for two iterations on the forty-site landscape."""

from tempfile import TemporaryDirectory

from designation_landscape import build_problem

from augurl.families.designation.features import designation_features
from augurl.io import RunSettings
from augurl.rl.run_training import train_run


def prepare(settings, continuing, summary):
    return build_problem, designation_features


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
        summary = train_run(settings, prepare)
        print(summary["iterations"], len(summary["launches"]), summary["stop_reason"])
