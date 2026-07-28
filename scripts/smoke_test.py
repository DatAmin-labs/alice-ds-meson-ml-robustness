"""Fast synthetic-data validation of the core robustness workflow."""

import json
from pathlib import Path
import sys
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alice_robustness import binary_classification_metrics, gaussian_smear  # noqa: E402


def main() -> None:
    with (ROOT / "notebooks" / "alice-ds-meson-robustness.ipynb").open(encoding="utf-8") as stream:
        assert json.load(stream).get("cells"), "Notebook contains no cells"
    features, labels = make_classification(
        n_samples=800, n_features=40, n_informative=15, n_redundant=8,
        weights=[0.75, 0.25], class_sep=1.2, random_state=42,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=42,
    )
    model = RandomForestClassifier(n_estimators=40, max_depth=8, random_state=42).fit(x_train, y_train)
    clean_probability = model.predict_proba(x_test)[:, 1]
    clean = binary_classification_metrics(y_test, clean_probability >= 0.5, clean_probability)
    smeared_features = gaussian_smear(x_test, 0.20, scales=x_train.std(axis=0), seed=42)
    smeared_probability = model.predict_proba(smeared_features)[:, 1]
    smeared = binary_classification_metrics(y_test, smeared_probability >= 0.5, smeared_probability)
    for result in (clean, smeared):
        assert all(0.0 <= value <= 1.0 for value in result.values())
    assert not np.shares_memory(features, smeared_features)
    print("ALICE robustness smoke test passed")
    print("Clean:", clean)
    print("Smeared (sigma=0.20):", smeared)


if __name__ == "__main__":
    main()
