from __future__ import annotations

from pathlib import Path


def is_real_image_file(p: Path) -> bool:
    if p.name.startswith("._"):
        return False
    if p.name in {".DS_Store", "Thumbs.db"}:
        return False
    return p.suffix.lower() in {".jpg", ".jpeg", ".png"}


def generate_album_slug(album_folder_name: str) -> str:
    slug = album_folder_name.lower()
    slug = slug.replace(" & ", "--")
    slug = slug.replace("'", "")
    slug = slug.replace("\u2018", "")
    slug = slug.replace("\u2019", "")
    slug = slug.replace("\u201b", "")
    slug = slug.replace(" ", "-")
    return slug


def make_relative_path(image_path: Path, content_dir: Path) -> str:
    try:
        return str(image_path.relative_to(content_dir))
    except ValueError:
        return str(image_path)
