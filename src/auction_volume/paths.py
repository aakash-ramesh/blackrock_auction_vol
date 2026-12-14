"""Locate research inputs without depending on a notebook's working directory."""

from pathlib import Path


def find_project_root():
    """Find the editable checkout, or a checkout containing the current directory."""
    source = Path(__file__).resolve()
    cwd = Path.cwd().resolve()
    for candidate in (*source.parents, cwd, *cwd.parents):
        if (candidate / "blackrock_data").is_dir() and (candidate / "notebooks").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate the project checkout. Install it with pip install -e . "
        "or run from the repository containing blackrock_data/ and notebooks/."
    )


PROJECT_ROOT = find_project_root()
