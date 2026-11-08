"""Build GenEval-style counting prompts for counts 1-10 in three wordings.

Each line of the output is a GenEval metadata record, so the official GenEval
evaluator can also score these images:
  {"tag": "counting", "include": [{"class": "apple", "count": 3}],
   "prompt": "a photo of three apples", "wording": "word", "count": 3, "object": "apple"}

All objects are COCO classes, because GenEval's Mask2Former detector only knows COCO.
"""
import argparse
import json

OBJECTS = ["apple", "banana", "orange", "cup", "bottle", "book",
           "chair", "car", "dog", "cat", "bird", "clock"]
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
                6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
WORDINGS = ("word", "digit", "exactly")


def noun(obj: str, n: int) -> str:
    return obj if n == 1 else obj + "s"   # every class above has a regular plural


def article(obj: str) -> str:
    return "an" if obj[0] in "aeiou" else "a"


def make_prompt(obj: str, n: int, wording: str) -> str:
    if wording == "word":
        return f"a photo of {NUMBER_WORDS[n]} {noun(obj, n)}"
    if wording == "digit":
        return f"a photo of {n} {noun(obj, n)}"
    if wording == "exactly":
        return f"a photo of exactly {NUMBER_WORDS[n]} {noun(obj, n)}"
    raise ValueError(wording)


def build(counts=range(1, 11), objects=OBJECTS, wordings=WORDINGS):
    rows = []
    for wording in wordings:
        for n in counts:
            for obj in objects:
                rows.append({
                    "tag": "counting",
                    "include": [{"class": obj, "count": n}],
                    "prompt": make_prompt(obj, n, wording),
                    "wording": wording, "count": n, "object": obj,
                })
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/prompts_extended.jsonl")
    args = ap.parse_args()
    rows = build()
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} prompts to {args.out}")
