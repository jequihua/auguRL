"""Score a share of one case's singleton actions in a fresh interpreter."""

import pickle
import sys
from contextlib import closing
from io import TextIOWrapper
from pathlib import Path


def _main(input_path, output_path):
    try:
        from .case_features import _score_actions

        factory, actions = pickle.loads(input_path.read_bytes())
        with closing(factory()) as problem:
            objectives = _score_actions(problem, problem.initial_score, actions)
        output_path.write_bytes(pickle.dumps(objectives))
        return 0
    except BaseException as error:
        message = " ".join(str(error).splitlines())
        print(f"{type(error).__name__}: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if isinstance(sys.stderr, TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(_main(Path(sys.argv[1]), Path(sys.argv[2])))
