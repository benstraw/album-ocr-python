from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from .models import OCRConfig
from .text_filters import clean_text

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None


class OCREngine:
    def extract(self, img_bgr: np.ndarray, *, filename: str = "", crop_id: str = "") -> str:
        raise NotImplementedError


class TesseractEngine(OCREngine):
    def __init__(self, cfg: OCRConfig):
        self.cfg = cfg

    def extract(self, img_bgr: np.ndarray, *, filename: str = "", crop_id: str = "") -> str:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        config = f"--psm {self.cfg.psm} -c preserve_interword_spaces=1"
        text = pytesseract.image_to_string(bw, lang=self.cfg.lang, config=config)
        return clean_text(text)


class MockEngine(OCREngine):
    def extract(self, img_bgr: np.ndarray, *, filename: str = "", crop_id: str = "") -> str:
        name = filename.lower()
        if "01" in name:
            return "Trip to Florida, 1955\nLouise at the beach"
        if "02" in name:
            return "November, 1949\nMaine coast drive"
        return "Family photo album page"


class LMStudioEngine(OCREngine):
    def __init__(self, cfg: OCRConfig, model: str, port: int):
        if OpenAI is None:
            raise RuntimeError("openai package not installed. Install with: pip install album-ocr[llm]")
        self.cfg = cfg
        self.model = model
        self.client = OpenAI(base_url=f"http://localhost:{port}/v1", api_key="not-needed")

    def extract(self, img_bgr: np.ndarray, *, filename: str = "", crop_id: str = "") -> str:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        _, buffer = cv2.imencode(".jpg", img_rgb)
        img_base64 = base64.b64encode(buffer).decode("utf-8")

        context = f"[{filename} - {crop_id}] " if filename or crop_id else ""
        prompt = f"""{context}You are an OCR assistant. Extract the typed or handwritten caption text from this photo album page.

Output ONLY the raw caption text. DO NOT:
- Describe what you see in photos
- Say \"no caption\" or \"no visible text\"
- Add explanations or notes
- Write anything except the actual caption text

If you see no caption text, respond with just a period: .

Caption:"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}},
                    ],
                }
            ],
            max_tokens=500,
            temperature=0.1,
        )

        text = response.choices[0].message.content.strip()
        if text == ".":
            return ""
        return clean_text(text)


def pick_engine(ocr_cfg: OCRConfig, *, mock_ocr: bool = False, use_llm: bool = False, llm_model: str = "minicpm-v-2.6", llm_port: int = 1234) -> OCREngine:
    if mock_ocr:
        return MockEngine()
    if use_llm:
        return LMStudioEngine(ocr_cfg, llm_model, llm_port)
    return TesseractEngine(ocr_cfg)
