"""Cross-platform downloader for the four CERNBox Parquet datasets."""

import argparse
from pathlib import Path
from urllib.request import Request, urlopen

DATASETS = {
    "data_training.parquet": "https://cernbox.cern.ch/s/bWelV02GFrfGAcC/download",
    "data_application.parquet": "https://cernbox.cern.ch/s/ku9JRvffAusJ4Vo/download",
    "non_prompt_ds.parquet": "https://cernbox.cern.ch/s/WEeLWC9rlLrfZfJ/download",
    "prompt_ds.parquet": "https://cernbox.cern.ch/s/P98CyjgMdsPwT6O/download",
}


def download(url: str, destination: Path, *, force: bool = False) -> None:
    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"Using existing {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": "alice-robustness-portfolio/1.0"})
    with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    temporary.replace(destination)
    print(f"Downloaded {destination} ({destination.stat().st_size / 1_000_000:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for filename, url in DATASETS.items():
        download(url, args.output_dir / filename, force=args.force)


if __name__ == "__main__":
    main()
