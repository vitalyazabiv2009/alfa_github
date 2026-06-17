#!/bin/bash
# Usage:
#   ./run.sh train   — train model from scratch
#   ./run.sh predict — predict using saved model

set -e
cd "$(dirname "$0")"

case "${1:-train}" in
    train)
        echo "=== Training XGBoost v4 ==="
        python3 src/train.py
        ;;
    predict)
        echo "=== Predicting with saved model ==="
        python3 src/predict.py
        ;;
    *)
        echo "Usage: $0 {train|predict}"
        exit 1
        ;;
esac
