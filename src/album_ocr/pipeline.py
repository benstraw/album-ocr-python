from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import yaml

from .engines import OCREngine
from .models import OCRConfig
from .text_filters import clean_text, filter_text_lines
from .utils import generate_album_slug, is_real_image_file, make_relative_path


def preprocess_for_boxes(img_bgr: np.ndarray, cfg: OCRConfig) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    if cfg.thresh_method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 5)

    _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thr


def find_candidate_boxes(thr: np.ndarray, cfg: OCRConfig) -> list[tuple[int, int, int, int]]:
    h, w = thr.shape[:2]
    page_area = h * w
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(thr, connectivity=8)

    boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        area_frac = float(area) / float(page_area)
        if area_frac < cfg.min_box_area_frac or area_frac > cfg.max_box_area_frac:
            continue
        aspect = float(bw) / float(max(1, bh))
        if aspect < cfg.min_aspect:
            continue

        pad = int(0.01 * min(w, h))
        x0 = max(0, int(x - pad))
        y0 = max(0, int(y - pad))
        x1 = min(w, int(x + bw + pad))
        y1 = min(h, int(y + bh + pad))
        boxes.append((x0, y0, x1 - x0, y1 - y0))

    boxes.sort(key=lambda b: (b[1], b[0]))
    return _suppress_iou(boxes)


def _suppress_iou(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    merged: list[tuple[int, int, int, int]] = []
    for b in boxes:
        x, y, bw, bh = b
        x2, y2 = x + bw, y + bh

        keep = True
        for j, m in enumerate(merged):
            mx, my, mw, mh = m
            mx2, my2 = mx + mw, my + mh

            ix1 = max(x, mx)
            iy1 = max(y, my)
            ix2 = min(x2, mx2)
            iy2 = min(y2, my2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter == 0:
                continue

            union = bw * bh + mw * mh - inter
            iou = inter / max(1, union)
            if iou > 0.25:
                if bw * bh > mw * mh:
                    merged[j] = b
                keep = False
                break

        if keep:
            merged.append(b)

    return merged


def parse_album_metadata(album_dir: Path) -> dict:
    index_file = album_dir / "index.md"
    if not index_file.exists():
        return {"title": album_dir.name, "weight": 0}

    content = index_file.read_text(encoding="utf-8")
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            try:
                frontmatter = yaml.safe_load(parts[1])
                return {
                    "title": frontmatter.get("title", album_dir.name),
                    "weight": frontmatter.get("weight", 0),
                    "menus": frontmatter.get("menus", ""),
                }
            except yaml.YAMLError:
                pass

    return {"title": album_dir.name, "weight": 0}


def process_album(album_dir: Path, content_dir: Path, cfg: OCRConfig, engine: OCREngine) -> list[dict]:
    images = sorted([p for p in album_dir.iterdir() if is_real_image_file(p)])
    all_records: list[dict] = []

    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            print(f"{p.name}: unreadable (skipped)")
            continue

        boxes = find_candidate_boxes(preprocess_for_boxes(img, cfg), cfg)
        fallback_full_page = False
        if not boxes:
            ih, iw = img.shape[:2]
            boxes = [(0, 0, iw, ih)]
            fallback_full_page = True
        blocks = []

        for crop_idx, (x, y, w, h) in enumerate(boxes, 1):
            crop = img[y : y + h, x : x + w]
            ih, iw = img.shape[:2]
            area_frac = (w * h) / float(iw * ih)
            if area_frac > 0.14 and not fallback_full_page:
                continue

            is_tall = (h / float(ih)) > 0.22 and (w / float(iw)) > 0.40
            if fallback_full_page and x == 0 and y == 0 and w == iw and h == ih:
                is_tall = False
            crop_id = f"crop_{crop_idx}"
            text = engine.extract(crop, filename=p.name, crop_id=crop_id)
            text = filter_text_lines(text)
            if not text:
                continue

            block_words3 = re.findall(r"[A-Za-z]{3,}", text)
            block_words4 = [w for w in block_words3 if len(w) >= 4]

            is_valid_short_block = False
            if 8 <= len(text) <= 50 and len(block_words3) >= 1:
                has_capital = any(ch.isupper() for ch in text)
                sym = sum((not ch.isalnum()) and (not ch.isspace()) for ch in text)
                punct_ratio = sym / max(1, len(text))
                if has_capital and punct_ratio < 0.25:
                    is_valid_short_block = True

            if not is_valid_short_block and len(block_words4) < 2 and len(block_words3) < 4:
                continue

            if is_tall:
                tall_alpha = sum(ch.isalpha() for ch in text)
                if tall_alpha < 80 or (tall_alpha / max(1, len(text))) < 0.30:
                    continue

            blocks.append({"bbox": [int(x), int(y), int(x + w), int(y + h)], "text": text})

        blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        captions = [b["text"] for b in blocks]
        all_records.append(
            {
                "filename": p.name,
                "path": make_relative_path(p, content_dir),
                "blocks": blocks,
                "full_text": clean_text("\n\n".join(b["text"] for b in blocks)),
                "captions": captions,
                "caption_text": clean_text("\n\n".join(captions)),
            }
        )
        print(f"{p.name}: {len(blocks)} text blocks")

    return all_records


def process_albums_batch(content_dir: Path, search_index_path: Path, cfg: OCRConfig, engine: OCREngine) -> None:
    search_index_path.parent.mkdir(parents=True, exist_ok=True)
    album_dirs = sorted([d for d in content_dir.iterdir() if d.is_dir() and (d / "index.md").exists()], key=lambda d: d.name)

    all_search_entries: list[dict] = []
    for album_dir in album_dirs:
        metadata = parse_album_metadata(album_dir)
        album_records = process_album(album_dir, content_dir, cfg, engine)

        album_data = {
            "album": album_dir.name,
            "album_title": metadata.get("title", album_dir.name),
            "album_weight": metadata.get("weight", 0),
            "pages": album_records,
        }
        (album_dir / "ocr_captions.json").write_text(json.dumps(album_data, ensure_ascii=False, indent=2), encoding="utf-8")

        album_slug = generate_album_slug(album_dir.name)
        all_search_entries.append(
            {
                "type": "album",
                "album": album_dir.name,
                "album_title": metadata.get("title", album_dir.name),
                "album_url_slug": album_slug,
                "album_path": album_dir.name + "/",
                "searchable_text": metadata.get("title", album_dir.name),
            }
        )

        sorted_pages = sorted(album_records, key=lambda p: p.get("filename", ""))
        for idx, page in enumerate(sorted_pages):
            captions = page.get("captions", [])
            all_search_entries.append(
                {
                    "type": "page",
                    "album": album_dir.name,
                    "album_title": metadata.get("title", album_dir.name),
                    "album_url_slug": album_slug,
                    "page_filename": page.get("filename", ""),
                    "page_path": page.get("path", ""),
                    "image_index": idx,
                    "captions": captions,
                    "searchable_text": " ".join(captions) + " " + page.get("filename", ""),
                }
            )

    search_index_path.write_text(json.dumps(all_search_entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Search index: {search_index_path}")
    print(f"Total entries: {len(all_search_entries)}")


def process_single_album(input_folder: Path, output_json: Path, cfg: OCRConfig, engine: OCREngine, captions_out: Path | None = None) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    records = process_album(input_folder, input_folder.parent, cfg, engine)
    output_json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    if captions_out:
        captions = [
            {
                "filename": rec.get("filename"),
                "path": rec.get("path"),
                "captions": rec.get("captions", []),
                "caption_text": rec.get("caption_text", ""),
            }
            for rec in records
        ]
        captions_out.parent.mkdir(parents=True, exist_ok=True)
        captions_out.write_text(json.dumps(captions, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {len(records)} pages to {output_json}")
