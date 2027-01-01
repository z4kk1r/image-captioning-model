import re, json
from collections import defaultdict
import numpy as np
import torch
from PIL import Image, ImageOps
import spacy
from nltk.corpus import wordnet as wn
import open_clip

from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.spice.spice import Spice

_NLP = None
def _get_nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return _NLP

GENERIC_FRAME_NOUNS = {"image", "photo", "picture", "photograph"}
UNCLEAR_PATTERN = re.compile(
    r"(too blurry|too dark|too bright|out of frame|cut off|cannot be identified|"
    r"unable to (?:tell|identify|read|describe|recognize)|quality issues|too severe|"
    r"too unclear|hard to see|cannot make out|can't make out|can't tell|cannot tell)",
    re.IGNORECASE,
)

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

def format_ocr_text(dets, conf_thr=0.60, max_words=16):
    kept = []
    for d in dets:
        conf = float(d.get("conf", 0.0))
        if conf < conf_thr:
            continue
        cleaned = clean_ocr_tokens_v3(d.get("text", ""), conf)
        if cleaned:
            kept.append({**d, "clean_text": cleaned})
    if not kept:
        return "none"
    kept.sort(key=lambda d: (round(float(d.get("y", 0.0)) / 25.0), float(d.get("x", 0.0))))
    words = " ".join(d["clean_text"] for d in kept).split()
    return " ".join(words[:max_words]) if words else "none"

def build_prompt(ocr_str):
    return f"Visible text: {ocr_str}. Alt-text:"

def load_ground_truth(ann_json_path, target_ids, ocr_cache):
    with open(ann_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    anns_by_img = defaultdict(list)
    for a in raw["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    target_set = set(target_ids)
    gt = {}
    for im in raw["images"]:
        iid = im["id"]
        if iid not in target_set:
            continue
        im_anns = anns_by_img[iid]
        n_pre = sum(1 for a in im_anns if a.get("is_precanned", False))
        valid_refs = [
            re.sub(r"\s+", " ", a["caption"]).strip()
            for a in im_anns
            if not a.get("is_precanned", False) and not a.get("is_rejected", False) and a["caption"].strip()
        ]
        ocr_rec = ocr_cache.get(str(iid), {})
        ocr_str = format_ocr_text(ocr_rec.get("dets", []))
        gt[iid] = {
            "image_id": iid,
            "file_name": im["file_name"],
            "text_detected": bool(im.get("text_detected", False)),
            "n_precanned": n_pre,
            "is_unclear_gt": n_pre >= 3,
            "is_strict_clear": n_pre == 0,
            "valid_refs": valid_refs,
            "ocr_str": ocr_str,
            "ocr_all_text": " ".join(d["text"] for d in ocr_rec.get("dets", []) if float(d.get("conf", 0)) >= 0.60),
        }
    return gt

def _clean_for_coco(s):
    s = s.encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"\s+", " ", s.lower()).strip()
    return s if re.search(r"[a-z0-9]", s) else "none"

def _extract_nouns(text):
    nlp = _get_nlp()
    doc = nlp(text.lower())
    nouns = []
    for tok in doc:
        if tok.pos_ in ("NOUN", "PROPN") and tok.is_alpha and len(tok.text) > 1:
            lemma = tok.lemma_.lower()
            if lemma not in GENERIC_FRAME_NOUNS:
                nouns.append(lemma)
    return nouns

def _expand_wordnet(nouns):
    expanded = set(nouns)
    for n in nouns:
        for syn in wn.synsets(n, pos=wn.NOUN):
            for lem in syn.lemmas():
                expanded.add(lem.name().lower().replace("_", " "))
    return expanded

def compute_coco_metrics(gts_raw, res_raw, run_spice=True):
    if not gts_raw:
        return {}
    tokenizer = PTBTokenizer()
    gts = tokenizer.tokenize(gts_raw)
    res = tokenizer.tokenize(res_raw)

    scorer_specs = [
        (Bleu, (4,), ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]),
        (Meteor, (), "METEOR"),
        (Rouge, (), "ROUGE-L"),
        (Cider, (), "CIDEr"),
    ]
    if run_spice:
        scorer_specs.append((Spice, (), "SPICE"))
    out = {}
    for cls, args, method in scorer_specs:
        try:
            scorer = cls(*args)
            score, _ = scorer.compute_score(gts, res)
            if isinstance(method, list):
                out["BLEU-4"] = round(float(score[-1]) * 100, 2)
            else:
                out[method] = round(float(score) * 100, 2)
        except Exception as e:
            print(f"  [Warning] Scorer {method} failed: {type(e).__name__}: {e}")
    return out

@torch.no_grad()
def compute_clip_scores(preds_by_id, gt_by_id, img_dir, eval_ids, batch_size=64, device="cuda:0"):
    if not eval_ids:
        return {}, {}
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", quick_gelu=True, device=device
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    clip_model.eval()

    clip_scores, ref_clip_scores = {}, {}
    for i in range(0, len(eval_ids), batch_size):
        b_ids = eval_ids[i:i + batch_size]
        imgs, cand_texts, ref_lists = [], [], []
        for iid in b_ids:
            p = ImageOps.exif_transpose(Image.open(img_dir / gt_by_id[iid]["file_name"])).convert("RGB")
            imgs.append(preprocess(p))
            cand_texts.append("A photo depicts " + preds_by_id[iid])
            ref_lists.append(["A photo depicts " + r for r in gt_by_id[iid]["valid_refs"]])

        img_t = torch.stack(imgs).to(device)
        cand_tok = tokenizer(cand_texts).to(device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            img_feat = clip_model.encode_image(img_t)
            cand_feat = clip_model.encode_text(cand_tok)
        img_feat = torch.nn.functional.normalize(img_feat.float(), dim=-1)
        cand_feat = torch.nn.functional.normalize(cand_feat.float(), dim=-1)

        cs = 2.5 * (img_feat * cand_feat).sum(dim=-1).clamp(min=0.0)

        flat_refs = [r for rl in ref_lists for r in rl]
        ref_tok = tokenizer(flat_refs).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            flat_ref_feat = clip_model.encode_text(ref_tok)
        flat_ref_feat = torch.nn.functional.normalize(flat_ref_feat.float(), dim=-1)

        idx_ptr = 0
        for j, iid in enumerate(b_ids):
            n_r = len(ref_lists[j])
            r_feats = flat_ref_feat[idx_ptr:idx_ptr + n_r]
            idx_ptr += n_r
            max_cos_cr = float((cand_feat[j:j+1] @ r_feats.T).max().clamp(min=0.0).item())
            c_val = float(cs[j].item())
            clip_scores[iid] = c_val
            ref_clip_scores[iid] = (2.0 * c_val * max_cos_cr / (c_val + max_cos_cr)) if (c_val > 0 and max_cos_cr > 0) else 0.0

    del clip_model
    torch.cuda.empty_cache()
    return clip_scores, ref_clip_scores

def evaluate_predictions(preds_by_id, gt_by_id, img_dir, run_spice=True, run_clip=True, device="cuda:0"):
    all_ids = [iid for iid in gt_by_id if iid in preds_by_id]
    valid_ids = [iid for iid in all_ids if len(gt_by_id[iid]["valid_refs"]) > 0]

    clip_s, ref_clip_s = ({}, {})
    if run_clip:
        clip_s, ref_clip_s = compute_clip_scores(preds_by_id, gt_by_id, img_dir, valid_ids, device=device)

    noun_unsup_counts, cap_has_unsup = {}, {}
    quoted_total, quoted_faithful = 0, 0
    ocr_hit_imgs, ocr_nonempty_imgs = 0, 0

    for iid in valid_ids:
        pred = preds_by_id[iid]
        gt = gt_by_id[iid]

        if not UNCLEAR_PATTERN.search(pred):
            pred_nouns = _extract_nouns(pred)
            ref_nouns = set()
            for r in gt["valid_refs"]:
                ref_nouns.update(_extract_nouns(r))
            ref_expanded = _expand_wordnet(ref_nouns)
            unsup = [n for n in pred_nouns if n not in ref_expanded]
            noun_unsup_counts[iid] = (len(unsup), len(pred_nouns))
            cap_has_unsup[iid] = 1 if len(unsup) > 0 else 0

        quotes = re.findall(r'"([^"]{2,})"|\'([^\']{2,})\'', pred)
        q_strs = [q[0] or q[1] for q in quotes]
        haystack = (gt["ocr_all_text"] + " " + " ".join(gt["valid_refs"])).lower()
        for q in q_strs:
            quoted_total += 1
            qn = re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()
            hn = re.sub(r"[^a-z0-9 ]", "", haystack)
            if qn and qn in hn:
                quoted_faithful += 1

        if gt["text_detected"] and gt["ocr_str"] != "none":
            ocr_toks = re.findall(r"[a-z0-9]{4,}", gt["ocr_str"].lower())
            if ocr_toks:
                ocr_nonempty_imgs += 1
                pred_low = pred.lower()
                if any(t in pred_low for t in ocr_toks):
                    ocr_hit_imgs += 1

    def score_slice(slice_ids):
        gts_raw = {iid: [{"caption": _clean_for_coco(r)} for r in gt_by_id[iid]["valid_refs"]] for iid in slice_ids}
        res_raw = {iid: [{"caption": _clean_for_coco(preds_by_id[iid])}] for iid in slice_ids}
        out = {"n_images": len(slice_ids)}
        out.update(compute_coco_metrics(gts_raw, res_raw, run_spice=run_spice))
        if run_clip and slice_ids:
            out["CLIPScore"] = round(float(np.mean([clip_s[i] for i in slice_ids])), 4)
            out["RefCLIPScore"] = round(float(np.mean([ref_clip_s[i] for i in slice_ids])), 4)
        s_nouns = [noun_unsup_counts[i] for i in slice_ids if i in noun_unsup_counts]
        if s_nouns:
            tot_u = sum(u for u, _ in s_nouns)
            tot_n = sum(n for _, n in s_nouns)
            s_caps = [cap_has_unsup[i] for i in slice_ids if i in cap_has_unsup]
            out["unsup_noun_pct"] = round(100.0 * tot_u / max(tot_n, 1), 2)
            out["cap_with_unsup_pct"] = round(100.0 * sum(s_caps) / len(s_caps), 2)
        out["avg_words"] = round(float(np.mean([len(preds_by_id[i].split()) for i in slice_ids])), 2)
        return out

    results = {
        "overall": score_slice(valid_ids),
        "text_detected": score_slice([i for i in valid_ids if gt_by_id[i]["text_detected"]]),
        "no_text": score_slice([i for i in valid_ids if not gt_by_id[i]["text_detected"]]),
    }

    unclear_ids = [i for i in all_ids if gt_by_id[i]["is_unclear_gt"]]
    clear_ids = [i for i in all_ids if gt_by_id[i]["is_strict_clear"]]
    unclear_hits = sum(1 for i in unclear_ids if UNCLEAR_PATTERN.search(preds_by_id[i]))
    false_unclear = sum(1 for i in clear_ids if UNCLEAR_PATTERN.search(preds_by_id[i]))

    results["behavior"] = {
        "n_total": len(all_ids),
        "n_unclear_gt": len(unclear_ids),
        "unclear_recall_pct": round(100.0 * unclear_hits / max(len(unclear_ids), 1), 2),
        "n_strict_clear": len(clear_ids),
        "false_unclear_pct": round(100.0 * false_unclear / max(len(clear_ids), 1), 2),
        "quoted_count": quoted_total,
        "quoted_faithful_pct": round(100.0 * quoted_faithful / quoted_total, 2) if quoted_total else None,
        "ocr_token_adoption_pct": round(100.0 * ocr_hit_imgs / max(ocr_nonempty_imgs, 1), 2),
    }
    return results
