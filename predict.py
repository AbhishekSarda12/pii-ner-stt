import json
import argparse
import os
import re

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from labels import ID2LABEL, label_is_pii


def bio_to_spans(text, offsets, label_ids):
    """
    Convert per-token BIO labels to character-level spans.
    This version:
    - Skips special tokens with (0, 0) offsets
    - Enforces basic BIO consistency
    """
    spans = []
    current_label = None
    current_start = None
    current_end = None

    for (start, end), lid in zip(offsets, label_ids):
        # Skip special tokens
        if start == 0 and end == 0:
            continue

        label = ID2LABEL.get(int(lid), "O")

        if label == "O":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
                current_label = None
                current_start = None
                current_end = None
            continue

        prefix, ent_type = label.split("-", 1)

        if prefix == "B":
            # Close previous span if any
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
            current_label = ent_type
            current_start = start
            current_end = end

        elif prefix == "I":
            # Continue only if same entity type is ongoing
            if current_label == ent_type and current_start is not None:
                current_end = end
            else:
                # invalid I- tag, start a new span
                if current_label is not None:
                    spans.append((current_start, current_end, current_label))
                current_label = ent_type
                current_start = start
                current_end = end

    if current_label is not None:
        spans.append((current_start, current_end, current_label))

    return spans


# --- Helper functions for precision-boosting filters ---


def normalize_email_text(span_text: str) -> str:
    """
    Turn STT-like 'name at gmail dot com' into 'name@gmail.com'
    for validation purposes only.
    """
    t = span_text.lower()

    # common STT forms
    t = t.replace(" at ", "@")
    t = t.replace(" underscore ", "_")
    t = t.replace(" dot ", ".")
    t = t.replace(" dash ", "-")

    # remove extra spaces around @ and dots
    t = re.sub(r"\s*@\s*", "@", t)
    t = re.sub(r"\s*\.\s*", ".", t)

    # collapse remaining spaces
    t = t.replace(" ", "")
    return t


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$")


def looks_like_email(span_text: str) -> bool:
    norm = normalize_email_text(span_text)
    return bool(EMAIL_RE.match(norm))


def count_digits(span_text: str) -> int:
    return len(re.sub(r"\D", "", span_text))


def looks_like_phone(span_text: str) -> bool:
    # Very lightweight check: at least 7 digits
    digits = count_digits(span_text)
    return digits >= 7


def looks_like_credit_card(span_text: str) -> bool:
    # Typical card numbers have 13–19 digits
    digits = count_digits(span_text)
    return 13 <= digits <= 19


def filter_spans(text: str, spans):
    """
    Filter predicted spans with lightweight heuristics.
    This uses regex + digit counting ONLY as helpers to
    DROP obvious false positives, not as the primary detector.
    """
    filtered = []
    for (s, e, lab) in spans:
        span_text = text[s:e]

        if lab == "EMAIL":
            if not looks_like_email(span_text):
                continue
        elif lab == "PHONE":
            if not looks_like_phone(span_text):
                continue
        elif lab == "CREDIT_CARD":
            if not looks_like_credit_card(span_text):
                continue
        # For PERSON_NAME, DATE, CITY, LOCATION we keep everything
        # from the model (no extra filters) to avoid hurting recall too much

        filtered.append((s, e, lab))

    return filtered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", default="out/dev_pred.json")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir if args.model_name is None else args.model_name
    )
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.to(args.device)
    model.eval()

    results = {}

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            uid = obj["id"]

            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            offsets = enc["offset_mapping"][0].tolist()
            input_ids = enc["input_ids"].to(args.device)
            attention_mask = enc["attention_mask"].to(args.device)

            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits[0]
                pred_ids = logits.argmax(dim=-1).cpu().tolist()

            spans = bio_to_spans(text, offsets, pred_ids)
            spans = filter_spans(text, spans)

            ents = []
            for s, e, lab in spans:
                ents.append(
                    {
                        "start": int(s),
                        "end": int(e),
                        "label": lab,
                        "pii": bool(label_is_pii(lab)),
                    }
                )
            results[uid] = ents

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote predictions for {len(results)} utterances to {args.output}")


if __name__ == "__main__":
    main()
