"""CLI entry point for combined ML classification + independent evidence verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

from src.verification import CombinedNewsAnalyzer


def main() -> None:
    load_dotenv(REPO_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Analyze and fact-verify a news article.")
    parser.add_argument("--headline", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--model", choices=["bilstm", "bert", "hybrid", "none"], default="bilstm")
    args = parser.parse_args()

    analyzer = CombinedNewsAnalyzer()
    selected_model = None if args.model == "none" else args.model
    result = analyzer.analyze(args.headline, args.text, model_name=selected_model)
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
