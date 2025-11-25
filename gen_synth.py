import json
import random
import os
from typing import List, Dict, Tuple

FIRST_NAMES = [
    "ramesh", "suresh", "rahul", "priya", "sneha", "amit", "neha",
    "arjun", "siddhi", "abhishek", "anita", "kiran", "navin", "pooja"
]

LAST_NAMES = [
    "sharma", "verma", "gupta", "patel", "iyer", "reddy", "singh",
    "yadav", "kulkarni", "das", "sarda", "banerjee", "mehta"
]

CITIES = [
    "mumbai", "delhi", "bangalore", "kolkata", "chennai", "pune",
    "hyderabad", "jaipur", "ahmedabad", "surat", "lucknow", "patna"
]

LOCATIONS = [
    "andheri east", "koramangala", "salt lake", "velachery",
    "powai", "baner", "hitech city", "malad west", "noida sector 62"
]

EMAIL_DOMAINS = [
    "gmail dot com", "yahoo dot com", "outlook dot com", "hotmail dot com"
]


def random_phone_stt() -> str:
    # Mix of digits and STT-style words like "double"
    digits = [str(random.randint(0, 9)) for _ in range(10)]
    out = []
    i = 0
    while i < len(digits):
        if i + 1 < len(digits) and random.random() < 0.2:
            out.append("double " + digits[i])
            i += 2
        else:
            if random.random() < 0.2 and digits[i] == "0":
                out.append("oh")
            else:
                out.append(digits[i])
            i += 1
    return " ".join(out)


def random_credit_card_stt() -> str:
    # 16-digit, grouped, sometimes with words
    digits = [str(random.randint(0, 9)) for _ in range(16)]
    groups = ["".join(digits[i:i+4]) for i in range(0, 16, 4)]
    # sometimes say "four two four two" style
    if random.random() < 0.4:
        groups = [" ".join(list(g)) for g in groups]
    return " ".join(groups)


def random_date_stt() -> str:
    days = list(range(1, 29))
    months = [
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december"
    ]
    years = ["twenty twenty", "twenty twenty one", "twenty twenty two", "twenty nineteen"]
    d = random.choice(days)
    m = random.choice(months)
    y = random.choice(years)
    if random.random() < 0.5:
        return f"{d} {m} {y}"
    else:
        return f"{m} {d} {y}"


def random_name() -> str:
    return random.choice(FIRST_NAMES) + " " + random.choice(LAST_NAMES)


def random_email_from_name(name: str) -> str:
    base = name.replace(" ", ".")
    domain = random.choice(EMAIL_DOMAINS)
    # STT-style "at"
    return f"{base} at {domain}"


def random_city() -> str:
    return random.choice(CITIES)


def random_location() -> str:
    return random.choice(LOCATIONS)


def build_example(i: int) -> Dict:
    """
    Build 1 synthetic training example with 1–3 entities.
    """
    template_type = random.choice(["phone", "card", "email", "mixed"])

    text_parts: List[str] = []
    entities: List[Dict] = []

    def add_span(span_text: str, label: str):
        nonlocal text_parts, entities
        start = len("".join(text_parts))
        text_parts.append(span_text)
        end = len("".join(text_parts))
        entities.append({"start": start, "end": end, "label": label})

    # Always start with some filler
    text_parts.append("hi this is customer calling ")

    if template_type == "phone":
        text_parts.append("my phone number is ")
        phone = random_phone_stt()
        add_span(phone, "PHONE")
        text_parts.append(" please call me back ")
    elif template_type == "card":
        text_parts.append("my credit card number is ")
        card = random_credit_card_stt()
        add_span(card, "CREDIT_CARD")
        text_parts.append(" and it expires soon ")
    elif template_type == "email":
        name = random_name()
        email = random_email_from_name(name)
        text_parts.append("my email id is ")
        add_span(email, "EMAIL")
        text_parts.append(" and my name is ")
        add_span(name, "PERSON_NAME")
    else:  # mixed
        name = random_name()
        email = random_email_from_name(name)
        phone = random_phone_stt()
        date = random_date_stt()
        city = random_city()
        loc = random_location()

        text_parts.append("my name is ")
        add_span(name, "PERSON_NAME")
        text_parts.append(" i am calling from ")
        add_span(city, "CITY")
        text_parts.append(" specifically ")
        add_span(loc, "LOCATION")
        text_parts.append(" my email is ")
        add_span(email, "EMAIL")
        text_parts.append(" phone number ")
        add_span(phone, "PHONE")
        text_parts.append(" and the date of travel is ")
        add_span(date, "DATE")

    full_text = "".join(text_parts).strip()
    return {
        "id": f"synth_{i:05d}",
        "text": full_text,
        "entities": entities,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/train_synth.jsonl")
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for i in range(args.n):
            ex = build_example(i)
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Wrote {args.n} synthetic examples to {args.out}")


if __name__ == "__main__":
    main()
