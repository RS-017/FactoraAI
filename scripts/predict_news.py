"""CLI entry point for single-article fake news inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference import ModelUnavailableError, NewsPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict fake/real news using FactoraAI.")
    parser.add_argument("--model", choices=["bilstm", "bert", "hybrid"], default="bilstm")
    parser.add_argument("--headline", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    args = parser.parse_args()

    predictor = NewsPredictor()
    try:
        result = predictor.predict(args.headline, args.text, model_name=args.model)
        print(json.dumps(result.to_dict(), indent=2))
    except ModelUnavailableError as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
