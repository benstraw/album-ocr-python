from __future__ import annotations

import argparse
from pathlib import Path

from .engines import pick_engine
from .models import OCRConfig
from .pipeline import process_albums_batch, process_single_album


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OCR album pages to JSON. Supports single-album and batch modes."
    )
    parser.add_argument("input_folder", nargs="?", help="Input folder (album folder in single mode; content dir in batch mode)")
    parser.add_argument("output_json", nargs="?", help="Primary output JSON (single mode)")
    parser.add_argument("--batch", action="store_true", help="Process all album subfolders containing index.md")
    parser.add_argument("--search-index", default=None, help="Path for merged search index JSON (required with --batch)")
    parser.add_argument("--captions-out", default=None, help="Optional caption-only JSON output (single mode)")
    parser.add_argument("--use-llm", action="store_true", help="Use LM Studio/OpenAI-compatible vision OCR")
    parser.add_argument("--llm-port", type=int, default=1234, help="LM Studio server port")
    parser.add_argument("--llm-model", default="minicpm-v-2.6", help="LM Studio model name")
    parser.add_argument("--mock-ocr", action="store_true", help="Use deterministic mock OCR output for demos/tests")
    parser.add_argument("--psm", type=int, default=6, help="Tesseract page segmentation mode")
    parser.add_argument("--lang", default="eng", help="Tesseract language")
    parser.add_argument("--debug-filters", action="store_true", help="Verbose filter logging")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    cfg = OCRConfig(psm=args.psm, lang=args.lang, debug_filters=args.debug_filters)
    engine = pick_engine(
        cfg,
        mock_ocr=args.mock_ocr,
        use_llm=args.use_llm,
        llm_model=args.llm_model,
        llm_port=args.llm_port,
    )

    if args.batch:
        if not args.input_folder or not args.search_index:
            raise ValueError("Batch mode requires input_folder and --search-index")
        process_albums_batch(Path(args.input_folder), Path(args.search_index), cfg, engine)
        return

    if not args.input_folder or not args.output_json:
        raise ValueError("Single mode requires input_folder and output_json")

    captions_out = Path(args.captions_out) if args.captions_out else None
    process_single_album(Path(args.input_folder), Path(args.output_json), cfg, engine, captions_out)


if __name__ == "__main__":
    main()
