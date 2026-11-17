"""Record the Python environment used to run the project."""

import argparse
import json
import platform
from importlib import metadata
from pathlib import Path

TRACKED_PACKAGES: tuple[str, ...] = (
    "streamlit",
    "numpy",
    "pandas",
    "scikit-learn",
    "joblib",
    "Pillow",
    "opencv-python-headless",
    "scikit-image",
    "matplotlib",
    "seaborn",
    "tqdm",
    "torch",
    "torchvision",
    "torch-directml",
    "pytest",
)


def build_environment_report(
    package_names: tuple[str, ...],
) -> dict[str, object]:
    """Return installed versions for the requested packages."""
    package_versions: dict[str, str] = {}

    for package_name in package_names:
        package_versions[package_name] = metadata.version(package_name)

    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "packages": package_versions,
    }


def write_environment_report(
    report: dict[str, object],
    output_path: str | Path,
) -> None:
    path = Path(output_path)
    
    with path.open("w", encoding="utf-8") as env_report_file:
        json.dump(report, env_report_file, indent=2)
        env_report_file.write("\n")


def generate_environment_report(output_path: str | Path) -> None:
    report = build_environment_report(TRACKED_PACKAGES)
    write_environment_report(report, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record the project's Python and package versions.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path where the JSON environment report will be written.",
    )
    args = parser.parse_args()

    generate_environment_report(args.output)


if __name__ == "__main__":
    main()
