"""Repository-wide minimum testing standard checks per registered model."""

from __future__ import annotations

import re
from pathlib import Path

from s_transformers_lib.models.registry import list_models


def _load_test_names(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return re.findall(r"^\s*def\s+(test_[a-zA-Z0-9_]+)\s*\(", text, flags=re.M)


def _count_matching(names: list[str], pattern: str) -> int:
    regex = re.compile(pattern)
    return sum(1 for n in names if regex.search(n))


def test_each_registered_model_has_dedicated_test_file() -> None:
    tests_dir = Path("tests")

    missing: list[str] = []
    for model_name in list_models():
        path = tests_dir / f"test_{model_name}.py"
        if not path.exists():
            missing.append(model_name)

    assert not missing, (
        "Missing dedicated model test files for: " + ", ".join(sorted(missing))
    )


def test_each_registered_model_satisfies_minimum_standard_patterns() -> None:
    """
    Enforces the minimum baseline using naming patterns in each model test file.

    Required categories per model:
    - init/config coverage
    - forward/shape coverage
    - train/eval coverage
    - at least one robustness check (stability or error-path)
    """
    tests_dir = Path("tests")

    patterns = {
        "init_config": r"(default|custom|config|init|creation|validate|to_dict|from_dict)",
        "forward_shape": r"(forward|output_shape|forecast|predict|shape|forward_pass)",
        "train_eval": r"(train_step|eval_step|train|eval)",
        "robustness": r"(nan|inf|invalid|error|raises|stability|extreme|zero|large|small)",
    }

    failures: list[str] = []

    for model_name in list_models():
        path = tests_dir / f"test_{model_name}.py"
        names = _load_test_names(path)

        counts = {key: _count_matching(names, pattern) for key, pattern in patterns.items()}

        missing_categories = [k for k, v in counts.items() if v == 0]
        if missing_categories:
            failures.append(
                f"{model_name}: missing categories {missing_categories} (counts={counts})"
            )

    assert not failures, "\n".join(failures)
