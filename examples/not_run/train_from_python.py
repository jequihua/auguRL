"""Train and judge a restoration policy on a temporary case."""

from pathlib import Path
from tempfile import TemporaryDirectory

from augurl.io.synthetic import write_synthetic_case
from augurl.rl.case_judging import judge_case
from augurl.rl.case_settings import CaseTrainingSettings
from augurl.rl.case_training import train_case

if __name__ == "__main__":
    with TemporaryDirectory() as work:
        folder = Path(work)
        case = write_synthetic_case(folder / "my_case", size=30, seed=42)
        settings = CaseTrainingSettings(
            case_folder=case,
            run_folder=folder / "run",
            budget=2,
            distance=6,
            iterations=100,
            hours=1,
        )
        train_case(settings)
        judge_case(settings.run_folder, draws=3, random_plans=2)
