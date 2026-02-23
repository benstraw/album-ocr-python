# album-ocr (standalone Python project)

Standalone OCR pipeline for Hugo-style photo album archives.

This project is designed to be shared publicly without including any private album content from your main site repo.

## Features

- Batch mode for Hugo `content/` directories (album folder = contains `index.md`)
- Single-album mode
- Output-compatible JSON artifacts:
  - per album: `ocr_captions.json`
  - merged search index: `search-index.json`
- OCR backends:
  - Tesseract (default)
  - LM Studio / OpenAI-compatible vision model (`--use-llm`)
  - deterministic mock mode (`--mock-ocr`) for demos/tests

## Install

```bash
cd standalone/album-ocr-python
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Optional LLM support:

```bash
pip install -e .[llm]
```

## LLM mode (optional)

LLM OCR is only used when `--use-llm` is passed.

### Requirements

- LM Studio (or another OpenAI-compatible local server) running
- A vision model loaded (example: `minicpm-v-2.6`)
- Local API endpoint available (default expected: `http://localhost:1234/v1`)

### Batch with LLM

```bash
album-ocr --batch /path/to/content \
  --search-index /path/to/static/search/search-index.json \
  --use-llm --llm-port 1234 --llm-model minicpm-v-2.6
```

### Single-album with LLM

```bash
album-ocr /path/to/album /tmp/album.json \
  --captions-out /tmp/captions.json \
  --use-llm --llm-port 1234 --llm-model minicpm-v-2.6
```

If `--use-llm` is not provided, the tool uses Tesseract by default.

## Quick Start (safe demo)

Use sample data and mock OCR (no real OCR dependencies required):

```bash
album-ocr --batch ./sample-data/content --search-index ./sample-data/static/search/search-index.json --mock-ocr
```

Generated files:

- `sample-data/content/*/ocr_captions.json`
- `sample-data/static/search/search-index.json`

## Sample data explained

The sample JPGs in `sample-data/content/` are synthetic placeholder pages (light backgrounds with simple drawn text).
They are intentionally non-sensitive and do not come from your private album collection.

Important behavior in demo mode:

- `--mock-ocr` does **not** read real text from pixels.
- It returns deterministic caption text based on filename patterns (`*01*`, `*02*`, etc.).
- This is why different sample albums can show similar extracted caption strings in demo output.

Use real OCR backends for true extraction:

- Default (no `--mock-ocr`): Tesseract
- `--use-llm`: LM Studio/OpenAI-compatible vision OCR

## Batch mode

```bash
album-ocr --batch /path/to/content --search-index /path/to/static/search/search-index.json
```

## Single-album mode

```bash
album-ocr /path/to/album /tmp/album.json --captions-out /tmp/captions.json
```

## Architecture

- `src/album_ocr/cli.py`: CLI and mode routing
- `src/album_ocr/pipeline.py`: region detection, filtering, JSON outputs
- `src/album_ocr/engines.py`: OCR backend adapters
- `src/album_ocr/text_filters.py`: caption text cleanup and noise filtering
- `src/album_ocr/utils.py`: slug + path helpers

## Public-sharing checklist

1. Copy `standalone/album-ocr-python` into a new repo.
2. Replace sample images with non-sensitive fixtures.
3. Set maintainer metadata in `pyproject.toml`.
4. Add CI (lint + unit tests + sample run).
