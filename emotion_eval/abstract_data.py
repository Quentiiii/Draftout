"""Read Abstract emotion votes without resolving ambiguous votes arbitrarily."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from .data import LABELS


ABSTRACT_LABELS = LABELS["emoset"]
# Votes retain the annotation's order, which differs from the prompt label order.
ANNOTATION_LABELS = (
    "Amusement", "Anger", "Awe", "Contentment",
    "Disgust", "Excitement", "Fear", "Sadness",
)
_CSV_HEADER = (
    "", "Amusement", "Anger", "Awe", "Content",
    "Disgust", "Excitement", "Fear", "Sad",
)
_ANNOTATION_FILE = "ABSTRACT_groundTruth.csv"


@dataclass(frozen=True)
class AbstractSample:
    sample_id: str
    image_path: Path
    votes: tuple[int, ...]
    top_labels: tuple[str, ...]
    dataset: str = field(default="abstract", init=False)

    @property
    def label(self) -> str | None:
        """Return a single ground-truth label only when the largest vote is unique."""
        return self.top_labels[0] if len(self.top_labels) == 1 else None


def _image_root(root: Path) -> Path:
    root = Path(root).expanduser().resolve()
    candidates = [root, root / "testImages_abstract"]
    found = [path for path in candidates if (path / _ANNOTATION_FILE).is_file()]
    if not found:
        raise FileNotFoundError(
            f"Abstract annotations not found under {root}; expected "
            f"{_ANNOTATION_FILE} or testImages_abstract/{_ANNOTATION_FILE}"
        )
    if len(found) != 1:
        raise ValueError(f"Ambiguous Abstract annotation directories: {found}")
    return found[0].resolve()


def load_abstract(root: Path) -> list[AbstractSample]:
    """Load every annotated image in CSV order, preserving all highest-vote ties.

    ``root`` may be the dataset's ``Abstract`` directory or its extracted
    ``testImages_abstract`` directory. The CSV has single-quoted fields and CR
    line endings. No official train/test split or tie-breaking rule is assumed.
    """
    image_root = _image_root(root)
    annotation = image_root / _ANNOTATION_FILE
    if annotation.is_symlink():
        raise ValueError(f"Abstract annotation must be an ordinary file: {annotation}")
    samples: list[AbstractSample] = []
    seen: set[str] = set()
    with annotation.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle, quotechar="'", strict=True)
        try:
            header = next(rows, None)
            if header is None or tuple(header) != _CSV_HEADER:
                raise ValueError(f"Unexpected Abstract CSV header in {annotation}: {header!r}")
            for number, row in enumerate(rows, start=2):
                context = f"{annotation}, row {number}"
                if len(row) != 9:
                    raise ValueError(f"{context}: expected filename and eight vote counts")
                name = row[0]
                relative = PurePosixPath(name)
                if (
                    not name or name != name.strip() or "\\" in name or "\x00" in name
                    or relative.is_absolute() or len(relative.parts) != 1
                    or name != relative.as_posix() or name in (".", "..")
                    or relative.suffix.lower() != ".jpg"
                ):
                    raise ValueError(f"{context}: unsafe or unsupported image filename {name!r}")
                if name in seen:
                    raise ValueError(f"{context}: duplicate image ID {name!r}")
                path = image_root / name
                if path.is_symlink() or not path.resolve().is_relative_to(image_root):
                    raise ValueError(f"{context}: image path is a symlink or escapes dataset root")
                if not path.is_file():
                    raise FileNotFoundError(f"{context}: missing image {path}")
                if any(re.fullmatch(r"[0-9]+", value) is None for value in row[1:]):
                    raise ValueError(f"{context}: vote counts must be nonnegative integers")
                votes = tuple(int(value) for value in row[1:])
                if sum(votes) == 0:
                    raise ValueError(f"{context}: total vote count must be positive")
                highest = max(votes)
                top = tuple(label for label, count in zip(ANNOTATION_LABELS, votes) if count == highest)
                samples.append(AbstractSample(name, path.resolve(), votes, top))
                seen.add(name)
        except csv.Error as exc:
            raise ValueError(f"Invalid Abstract CSV in {annotation}: {exc}") from exc

    if not samples:
        raise ValueError(f"No Abstract images annotated in {annotation}")
    disk_images: set[str] = set()
    for path in image_root.rglob("*"):
        if path.suffix.lower() != ".jpg":
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Abstract image must be an ordinary file: {path}")
        disk_images.add(path.relative_to(image_root).as_posix())
    if disk_images != seen:
        raise ValueError(
            f"Abstract image/annotation coverage mismatch: "
            f"unannotated={sorted(disk_images - seen)}, missing={sorted(seen - disk_images)}"
        )
    return samples
