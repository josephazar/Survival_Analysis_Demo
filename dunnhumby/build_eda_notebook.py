"""Refresh the authored lesson without maintaining a second copy of its text."""
import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="python3")
    args = parser.parse_args()
    path = Path(__file__).resolve().with_name("00_EDA_and_Business_Problem.ipynb")
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, kernel_name=args.kernel, timeout=300, record_timing=False).execute(
        cwd=str(path.parent))
    nbformat.validate(notebook)
    nbformat.write(notebook, path)


if __name__ == "__main__":
    main()
