"""Data loading and label engineering for prompt/non-prompt candidates."""

from pathlib import Path
import pandas as pd

REQUIRED_DATASETS = {
    "prompt": "prompt_ds.parquet",
    "non_prompt": "non_prompt_ds.parquet",
    "training": "data_training.parquet",
    "application": "data_application.parquet",
}


def validate_data_directory(data_dir: str | Path) -> dict[str, Path]:
    root = Path(data_dir).expanduser().resolve()
    paths = {name: root / filename for name, filename in REQUIRED_DATASETS.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Required ALICE datasets are missing:\n{formatted}")
    return paths


def load_labelled_candidates(data_dir: str | Path) -> tuple[pd.DataFrame, list[str]]:
    paths = validate_data_directory(data_dir)
    prompt = pd.read_parquet(paths["prompt"]).assign(label=1)
    non_prompt = pd.read_parquet(paths["non_prompt"]).assign(label=0)
    combined = pd.concat([prompt, non_prompt], ignore_index=True)
    excluded = {
        "fFlagMcMatchRec", "fOriginMcRec", "fFlagMcDecayChanRec",
        "fIsSelDsToKKPi", "fIsSelDsToPiKK", "fSign", "label",
    }
    features = [column for column in combined.columns if column not in excluded]
    if not features:
        raise ValueError("No modelling features remain after excluding labels and MC metadata.")
    return combined, features
