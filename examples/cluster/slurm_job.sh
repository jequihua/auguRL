#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=17
#SBATCH --time=12:00:00

set -e
source .venv/bin/activate
python -m augurl train settings.yaml "$@"
