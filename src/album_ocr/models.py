from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OCRConfig:
    min_box_area_frac: float = 0.0008
    max_box_area_frac: float = 0.35
    min_aspect: float = 1.15
    thresh_method: str = "adaptive"
    psm: int = 6
    lang: str = "eng"
    debug_filters: bool = False


@dataclass
class RunConfig:
    input_folder: str | None = None
    output_json: str | None = None
    captions_out: str | None = None
    batch_mode: bool = False
    search_index: str | None = None
    use_llm: bool = False
    llm_port: int = 1234
    llm_model: str = "minicpm-v-2.6"
    mock_ocr: bool = False
