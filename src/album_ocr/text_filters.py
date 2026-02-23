from __future__ import annotations

import re


def clean_text(s: str) -> str:
    s = s.replace("\x0c", " ")
    s = s.replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n[ \t]+", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def has_excessive_repetition(text: str) -> bool:
    if len(re.findall(r"([a-zA-Z])\1{3,}", text)) >= 3:
        return True
    return re.search(r"([a-zA-Z])\1{6,}", text) is not None


def detect_llm_duplication(text: str) -> str:
    sentences = re.split(r"([.!?]\s+)", text)
    if len(sentences) < 3:
        return text

    reconstructed: list[str] = []
    for i in range(0, len(sentences), 2):
        sentence = sentences[i]
        delimiter = sentences[i + 1] if i + 1 < len(sentences) else ""
        for prev_sent in reconstructed:
            words_curr = set(re.findall(r"\b[a-zA-Z]{4,}\b", sentence.lower()))
            words_prev = set(re.findall(r"\b[a-zA-Z]{4,}\b", prev_sent.lower()))
            if words_curr and words_prev:
                overlap = len(words_curr & words_prev) / max(len(words_curr), len(words_prev))
                if overlap > 0.5:
                    return "".join(reconstructed).strip()
        reconstructed.append(sentence + delimiter)

    return "".join(reconstructed).strip()


def filter_text_lines(text: str) -> str:
    text = detect_llm_duplication(text)
    lines = [ln.strip() for ln in text.splitlines()]
    kept: list[str] = []

    for ln in lines:
        if not ln or has_excessive_repetition(ln):
            continue

        total = len(ln)
        alpha = sum(ch.isalpha() for ch in ln)
        alnum = sum(ch.isalnum() for ch in ln)
        sym = sum((not ch.isalnum()) and (not ch.isspace()) for ch in ln)

        if alpha < 4:
            continue
        if (alpha / max(1, total)) < 0.25:
            continue
        if (sym / max(1, total)) > 0.35:
            continue
        if (alnum / max(1, total)) < 0.12:
            continue

        words3 = re.findall(r"[A-Za-z]{3,}", ln)
        if not words3:
            continue
        words4 = [w for w in words3 if len(w) >= 4]
        strict_ok = (len(words4) >= 2) or (len(words3) >= 3)

        is_valid_short = False
        if len(words3) >= 1 and 8 <= total <= 50:
            has_capital = any(ch.isupper() for ch in ln)
            punct_ratio = sym / max(1, total)
            if has_capital and punct_ratio < 0.20:
                is_valid_short = True

        if strict_ok or is_valid_short:
            kept.append(ln)
            continue

        if kept:
            prev = kept[-1].rstrip()
            prev_terminal = prev[-1] in ".!?" if prev else False
            is_short_continuation = len(words3) <= 2 and total <= 24 and (alpha / max(1, total)) >= 0.50
            if is_short_continuation and not prev_terminal:
                kept.append(ln)
                continue

    return "\n".join(kept).strip()
