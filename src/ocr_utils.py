import re
import numpy as np
from PIL import Image, ImageOps

_UNIT_RE = re.compile(r"^\d+(?:\.\d+)?(?:oz|mg|ml|kg|g|lb|lbs|fl|ct|w|v|%)$", re.IGNORECASE)
_UNIT_WORDS = {"oz", "mg", "ml", "kg", "g", "lb", "lbs", "fl", "ct", "caplets", "tablets", "count", "pack", "%"}

def clean_ocr_tokens_v3(text: str, conf: float) -> str:
    raw_toks = text.strip().split()
    kept = []
    for i, raw in enumerate(raw_toks):
        tok = raw.strip(".,;:!?()[]{}\"'")
        if len(tok) < 2:
            continue
        has_alpha = any(c.isalpha() for c in tok)
        has_digit = any(c.isdigit() for c in tok)
        if has_alpha and has_digit and not _UNIT_RE.match(tok) and len(tok) >= 5:
            continue
        if tok.isascii() and tok.isdigit():
            nxt = raw_toks[i + 1].strip(".,;:").lower() if i + 1 < len(raw_toks) else ""
            if nxt in _UNIT_WORDS or (len(tok) == 4 and 1900 <= int(tok) <= 2030):
                kept.append(raw)
            continue
        n_alpha = sum(c.isalpha() for c in tok)
        if n_alpha < 2:
            continue
        if n_alpha == 2 and not (tok.isupper() and conf >= 0.80) and tok.lower() not in {"in", "on", "of", "to", "by", "or", "at", "no"}:
            continue
        kept.append(raw)
    return " ".join(kept)

def extract_ocr_v3(ocr_engine, pil_img: Image.Image, conf_thr: float = 0.60, max_words: int = 16) -> str:
    im = ImageOps.exif_transpose(pil_img).convert("RGB")
    im.thumbnail((1024, 1024), Image.Resampling.BICUBIC)
    res = ocr_engine(np.array(im))
    kept = []
    if res and getattr(res, "txts", None):
        boxes = res.boxes if getattr(res, "boxes", None) is not None else [None] * len(res.txts)
        for txt, sc, bx in zip(res.txts, res.scores, boxes):
            conf = float(sc)
            if conf < conf_thr:
                continue
            cleaned = clean_ocr_tokens_v3(txt, conf)
            if cleaned:
                arr = np.asarray(bx) if bx is not None else None
                y = float(arr[:, 1].min()) if arr is not None else 0.0
                x = float(arr[:, 0].min()) if arr is not None else 0.0
                kept.append({"clean_text": cleaned, "y": y, "x": x})
    if not kept:
        return "none"
    kept.sort(key=lambda d: (round(d["y"] / 25.0), d["x"]))
    words = " ".join(d["clean_text"] for d in kept).split()
    return " ".join(words[:max_words]) if words else "none"
