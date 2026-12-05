"""Reinforcement-learning environments, models and training."""

import os

# Ray reads this switch on its first import, before a training session starts.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
