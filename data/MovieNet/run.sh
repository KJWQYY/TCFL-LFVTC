#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

python stage_one.py
python data/MovieNet1100/features/prepare_get_features_context.py
python stage_two.py
