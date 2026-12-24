"""Options that the figure scripts share."""

import argparse
from pathlib import Path
from typing import Any


def parser_for(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--pdf", action="store_true", help="save each figure as PDF too, for a paper")
    return parser


def save(figure: Any, path: str | Path, pdf: bool = False, **options: Any) -> None:
    """Save as path, a .png, and with pdf next to it as .pdf. The options are those of savefig."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for file in (path, path.with_suffix(".pdf"))[:2 if pdf else 1]:
        figure.savefig(file, **options)


def letter(ax: Any, name: str, x: float, y: float, color: str) -> None:
    """The letter of a panel, such as (a), at a position in the axes from 0 to 1. Needs LaTeX, as the figures of the paper."""
    ax.text(x, y, rf"\textbf{{({name})}}", transform=ax.transAxes, fontsize=40, color=color, va="top", ha="left")
