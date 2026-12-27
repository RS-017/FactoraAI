"""CLI entry point to generate cross-model comparison table."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation import build_comparison_table
from src.utils import get_paths


def main() -> None:
    paths = get_paths()
    df = build_comparison_table(paths.model_dir, paths.artifact_dir / "results" / "comparison")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
