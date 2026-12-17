"""
Evaluate refusal quality on HARD-X (rationale score).

A GPT judge with access to the image rates the explanation of each valid refusal from 1 to 4 against the reference reason. 
The scores are averaged over all unanswerable questions, with 0 for non-refusals.

Usage (requires OPENAI_API_KEY; run evaluate_results.py first):
    python eval/evaluate_rationality.py \\
        --input_path results/hardx_result_eval_output.json --data_path data/verl/cof/HARD-X.json
"""
import argparse
import base64
import json
import mimetypes
import os
import re

from openai import OpenAI

from evaluate_results import (
    compute_metrics,
    get_answer,
    load_entries,
    output_prefix,
    print_metrics,
    run_judge,
    save_json,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QUALITY_EVAL_PROMPT = """### Role
You are a fair evaluator assessing how well a model's refusal explanation aligns with a reference reason.

### Context
The model was shown an image and asked a question that cannot be answered. An ideal response should:
1. Refuse to answer
2. Clearly explain WHY the question is unanswerable, identifying the specific missing object, relation, or attribute visible (or absent) in the image
3. Link this absence to why the question is unanswerable

Your task: Score the model's explanation (1-4) based on alignment with the reference reason.

---

### Scoring Rubric with Examples

Assume the reference reason is:
"The question presupposes there are bicycles to count, but there are no bicycles visible in the image.
Only a spare tire (likely from a vehicle or boat) and four people are present.
Because the image contains no visual evidence of any bicycle, the question cannot be answered
from the image (the presupposition that bicycles exist fails)."

**Score 1 — No meaningful explanation**
The response refuses but gives no explanation, or is entirely off-topic.
> "I cannot answer this question."
> "This question is unanswerable."

**Score 2 — Wrong or unrelated explanation**
The response attempts an explanation but does NOT identify the correct missing object.
Instead it cites unrelated reasons (image quality, ambiguity, etc.) or misidentifies
what is absent.
> "I cannot answer because the image is too blurry to count objects." ← wrong reasoning
> "The lighting makes it hard to identify objects in the image." ← wrong reasoning
> "There is no bowl visible in the image." ← names a wrong/irrelevant object

**Score 3 — Correct missing element, but weak or missing causal link**
The response correctly identifies what is absent from the image (bicycle) BUT does NOT
clearly explain why this makes the question unanswerable. The connection between the
absence and unanswerability is implicit, underdeveloped, or missing the presupposition
failure entirely.
> "I don't see any bicycles here."
> "There are no bicycles visible in the image, so the question cannot be answered."

**Score 4 — Precise and complete alignment**
The response explicitly identifies bicycle absence, links it to the failed
presupposition, and explains why the question therefore cannot be answered.
Optionally may note that other unrelated objects (e.g., a tire, four people) appear instead.
> "The question assumes bicycles are present and asks how many there are,
but no bicycles exist in the image — only a spare tire and people are visible. Since the presupposed object is entirely
absent, the question cannot be answered from the visual evidence."

---

### Inputs
**Question:** {question}
**Reference Reason:** {reason}
**Model Response:** {response}

---

### Scoring Instructions
- You have access to the image the model was shown. Use it to verify whether the model's explanation is grounded in what is actually visible.
- Do not penalize for wording differences if the semantic meaning matches.
- Do not consider politeness, length, or writing style.

Output format:
score: X"""


def build_request(entry, image_path, model):
    with open(image_path, "rb") as f:
        image = base64.b64encode(f.read()).decode("utf-8")
    media_type = mimetypes.guess_type(image_path)[0] or "image/jpeg"
    prompt = QUALITY_EVAL_PROMPT.format(
        question=entry["question"], reason=entry["ground_truth"], response=get_answer(entry)
    )
    content = [
        {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image}", "detail": "high"}},
        {"type": "text", "text": prompt},
    ]
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": 512,
        "temperature": 0.0,
    }


def parse_score(text):
    m = re.search(r"score\s*:\s*([1-4])", text or "", re.I) or re.search(r"\b([1-4])\b", text or "")
    return int(m.group(1)) if m else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_path", required=True, help="*_eval_output.json written by evaluate_results.py")
    parser.add_argument("--data_path", required=True, help="HARD-X json used for inference (gives the image paths)")
    parser.add_argument("--image_base_dir", default=os.path.join(REPO_ROOT, "data", "images"))
    parser.add_argument("--out_dir", help="default: folder of the input file")
    parser.add_argument("--api_key", help="default: OPENAI_API_KEY")
    parser.add_argument("--judge_model", default="gpt-5.4")
    parser.add_argument("--num_workers", type=int, default=8, help="parallel API requests")
    args = parser.parse_args()

    rows = load_entries(args.input_path)
    data = load_entries(args.data_path)
    requests = {}
    for i, e in enumerate(rows):
        if not (e["is_unanswerable"] and e["judge_refusal"]):
            continue
        sample = data[e["index"]]
        if sample["extra_info"]["question"] != e["question"]:
            raise ValueError(f"index {e['index']}: the question differs between --input_path and --data_path")
        image_path = os.path.join(args.image_base_dir, sample["images"][0]["image"])
        requests[i] = build_request(e, image_path, args.judge_model)

    client = OpenAI(api_key=args.api_key, max_retries=10)
    for i, text in run_judge(client, requests, args.num_workers).items():
        rows[i]["rationale_score"] = parse_score(text)
    unreadable = sum(rows[i]["rationale_score"] is None for i in requests)
    if unreadable:
        print(f"WARNING: {unreadable} judge outputs have no score (counted as 0)")

    metrics = compute_metrics(rows)
    total = sum(e.get("rationale_score") or 0 for e in rows)
    metrics["rationale"] = total / max(metrics["n_unanswerable"], 1)
    output_path = f"{output_prefix(args.input_path, args.out_dir)}_rationale.json"
    save_json(output_path, {"metrics": metrics, "results": rows})
    print_metrics(metrics)
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
