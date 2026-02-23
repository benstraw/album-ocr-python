# Migration Plan

## Goal

Break OCR out of the private Hugo site into a standalone, reusable Python project.

## What this project already covers

- Compatible output shape with current site search integration
- OCR abstraction for Tesseract/LLM/mock engines
- Batch album processing for Hugo content trees

## Next production-hardening steps

1. Add regression fixtures and golden output tests.
2. Add CLI config file support for tuneable thresholds.
3. Add confidence metrics and reject-reason telemetry.
4. Add parallel processing with bounded workers.
5. Add Docker packaging for reproducible runtime.
