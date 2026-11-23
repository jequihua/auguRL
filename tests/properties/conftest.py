import os
from pathlib import Path

from hypothesis import settings
from hypothesis.configuration import set_hypothesis_home_dir

settings.register_profile("gate", derandomize=True, database=None, deadline=None, max_examples=25)
settings.register_profile("explore", derandomize=False, max_examples=500, deadline=None)
profile = "explore" if os.environ.get("AUGURL_HYPOTHESIS_PROFILE") == "explore" else "gate"
settings.load_profile(profile)
if profile == "gate":
    # Hypothesis 6 also caches local source constants independently of the example database.
    set_hypothesis_home_dir(Path(os.devnull).resolve())
