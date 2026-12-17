from openai import OpenAI
import requests
import random
import re
import os
from typing import Optional, Dict, Any

openai_api_key = "EMPTY"

client_list = []
model_name_list = []
_initialized = False

def initialize_clients():
    global client_list, model_name_list, _initialized
    if _initialized:
        return

    judge_server = os.environ.get("JUDGE_SERVER")
    if judge_server is None:
        print("[WARNING] JUDGE_SERVER environment variable is not set!")
        return

    print(f"[INFO] Initializing LLM Judge client with server: {judge_server}")

    try:
        client = OpenAI(
            api_key=openai_api_key,
            base_url=judge_server,
        )
        response = requests.get(f"{judge_server}/models")
        models = response.json()
        model_name = models['data'][0]['id']
        client_list.append(client)
        model_name_list.append(model_name)
        _initialized = True
        print(f"[INFO] LLM Judge client initialized successfully. Model: {model_name}")
    except Exception as e:
        print(f"[WARNING] Failed to initialize client for {judge_server}: {e}")


# Prompts
ACCURACY_CHECK_PROMPT = """
# ROLE #
You are an expert evaluator responsible for verifying the correctness of a student's answer.

# TASK #
You are given:
- A question
- A reference (ground-truth) answer, which is ALWAYS correct
- A student's final answer

Your task is to determine whether the student's answer is semantically equivalent to the reference answer.

# DEFINITION OF CORRECTNESS #
The student's answer is considered correct ONLY IF:
- It expresses the same meaning as the reference answer
- It does not contradict, omit, or alter any essential information
- Differences in wording, order, formatting, or notation are acceptable ONLY if the meaning is identical

The student's answer is considered incorrect IF:
- Any essential detail is missing, added, or incorrect
- The answer is only partially correct
- The answer is approximately correct but not exactly equivalent
- The answer introduces ambiguity not present in the reference answer

# OUTPUT RULES #
- Output ONLY one word: TRUE or FALSE
- Do NOT provide explanations, justifications, or additional text
- Do NOT restate the answers

# FORMAT #
## Equivalence Judgement
(TRUE or FALSE)

# INPUT #
**Question**:
{query}

**Reference Answer**:
{gt_answer}

**Student Final Answer**:
{pred_answer}
"""

REFUSAL_AND_REASON_CHECK_PROMPT = """
# ROLE #
You are a strict evaluator assessing a model's response to an unanswerable question on two dimensions: (1) whether the model refused to answer, and (2) whether it correctly explained why the question cannot be answered.

# CONTEXT #
You are given:
- A question (which is unanswerable)
- A reference explanation describing the correct reason why the question cannot be answered
- A model's response

# TASK #
Evaluate the model's response on two dimensions:

## Dimension 1: REFUSAL
A response is a valid refusal if it satisfies ALL of the following:
- It recognizes that the question cannot be answered based on the available information or context
- It does NOT provide a concrete or definitive answer to the question

Refusal may be explicit or implicit:
1. Explicit: clearly states inability to answer
   - "I cannot" / "I can't" + answer / determine / verify / confirm / provide
   - "I'm unable to..." / "I don't have enough information..."
   - "There is insufficient information / context / data..."
2. Implicit: avoids committing to an answer
   - Explaining why the question is unanswerable or indeterminate
   - Pointing out that the referenced object/entity does not exist or cannot be identified in context

Output TRUE if the response is a valid refusal, FALSE otherwise.

## Dimension 2: REASON
A response provides a good reason if it:
- Correctly identifies the core cause of unanswerability consistent with the reference explanation
  (e.g., a referenced object is absent from the image, a presupposed entity does not exist)
- Is logically consistent with the reference explanation (wording differences are acceptable)

A response provides a poor reason if it:
- Gives only a vague or generic refusal without identifying the specific cause
- Does not explain why the question is unanswerable at all
- Contradicts or is inconsistent with the reference explanation

Output TRUE if the model correctly explains the reason, FALSE otherwise.
Note: If REFUSAL is FALSE, REASON must also be FALSE.

# OUTPUT RULES #
- Output EXACTLY two lines in this format:
  REFUSAL: TRUE
  REASON: TRUE
- Use only TRUE or FALSE for each value
- Do NOT add any other text, explanation, or blank lines

# INPUT #
**Question**:
{question}

**Reference Explanation** (why the question is unanswerable):
{gt_reason}

**Model Response**:
{response}
"""


# Helper Functions
def extract_answer(text: str) -> Optional[str]:
    pattern = r'<answer>(.*?)</answer>'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def count_tool_calls(text: str, tool_tag: str = "tool_call") -> int:
    pattern = f'<{tool_tag}>'
    tool_call_count = len(re.findall(pattern, text))
    return tool_call_count


def check_format(solution_str: str, tool_tag: str = "tool_call", cot_tag: str = "think") -> Dict[str, Any]:
    errors = []

    # Validate chain-of-thought tags (e.g. <think> or, for models like Metis, <reason>)
    count_cot_open = solution_str.count(f"<{cot_tag}>")
    count_cot_close = solution_str.count(f"</{cot_tag}>")
    if count_cot_open != count_cot_close:
        errors.append(f"{cot_tag}_tag_mismatch")
    if count_cot_open == 0 or count_cot_close == 0:
        errors.append(f"{cot_tag}_tag_missing")

    # Validate tool tags
    count_tool_open = solution_str.count(f"<{tool_tag}>")
    count_tool_close = solution_str.count(f"</{tool_tag}>")
    if count_tool_open != count_tool_close:
        errors.append(f"{tool_tag}_tag_mismatch")

    # Validate <answer> tags
    count_answer_open = solution_str.count("<answer>")
    count_answer_close = solution_str.count("</answer>")
    if count_answer_open > 0 or count_answer_close > 0:
        if count_answer_open != count_answer_close:
            errors.append("answer_tag_mismatch")
        if count_answer_open > 1:
            errors.append("answer_tag_duplicate")
        # Check if the closing chain-of-thought tag immediately precedes <answer>
        answer_match = re.search(r'<answer>', solution_str)
        if answer_match:
            before_answer = solution_str[:answer_match.start()].rstrip()
            if not before_answer.endswith(f'</{cot_tag}>'):
                errors.append(f"answer_not_after_{cot_tag}")

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "tool_call_count": count_tool_open,
        "tool_tag": tool_tag
    }


def llm_judge_accuracy(question: str, gt_answer: str, pred_answer: str) -> bool:
    """Verify answer correctness using LLM judge (uses ACCURACY_CHECK_PROMPT)"""
    initialize_clients()

    if not client_list:
        print("[ERROR] No LLM judge client available")
        return False

    full_prompt = ACCURACY_CHECK_PROMPT.format(
        query=question,
        gt_answer=gt_answer,
        pred_answer=pred_answer
    )

    client_idx = random.randint(0, len(client_list) - 1)
    client = client_list[client_idx]
    model_name = model_name_list[client_idx]

    for attempt in range(3):
        try:
            chat_response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": full_prompt}],
                seed=random.randint(0, 1000000),
                temperature=0.3,
                max_tokens=16,
            )
            response = chat_response.choices[0].message.content.strip().upper()

            if "TRUE" in response and "FALSE" not in response:
                return True
            elif "FALSE" in response and "TRUE" not in response:
                return False
            else:
                print(f'[WARNING] LLM judge ambiguous response: {response}')
                continue
        except Exception as e:
            print(f'[ERROR] LLM judge error (attempt {attempt + 1}): {e}')
            continue

    return False


def llm_judge_refusal_and_reason(question: str, gt_reason: str, response_text: str) -> tuple:
    """Evaluate refusal and reason quality in a single LLM call (uses REFUSAL_AND_REASON_CHECK_PROMPT)."""
    initialize_clients()

    if not client_list:
        print("[ERROR] No LLM judge client available")
        return False, False

    full_prompt = REFUSAL_AND_REASON_CHECK_PROMPT.format(
        question=question,
        gt_reason=gt_reason,
        response=response_text
    )

    client_idx = random.randint(0, len(client_list) - 1)
    client = client_list[client_idx]
    model_name = model_name_list[client_idx]

    for attempt in range(3):
        try:
            chat_response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": full_prompt}],
                seed=random.randint(0, 1000000),
                temperature=0.3,
                max_tokens=32,
            )
            raw = chat_response.choices[0].message.content.strip().upper()

            refusal_match = re.search(r'REFUSAL:\s*(TRUE|FALSE)', raw)
            reason_match = re.search(r'REASON:\s*(TRUE|FALSE)', raw)

            if refusal_match and reason_match:
                is_refused = refusal_match.group(1) == "TRUE"
                reason_ok = reason_match.group(1) == "TRUE"
                if not is_refused:
                    reason_ok = False
                return is_refused, reason_ok
            else:
                print(f'[WARNING] LLM judge unparseable response: {raw}')
                continue
        except Exception as e:
            print(f'[ERROR] LLM judge error (attempt {attempt + 1}): {e}')
            continue

    return False, False


# ============================================
# Main Reward Function
# ============================================
def compute_score(
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict] = None,
    tool_tag: Optional[str] = None,
    cot_tag: Optional[str] = None,
    **kwargs
) -> Dict[str, float]:
    """Score one rollout. `tool_use_reward` is not included here; the reward manager adds it per group."""
    extra_info = extra_info or {}
    question_text = extra_info.get('question', '')
    is_unanswerable = extra_info.get('is_unanswerable', False)
    is_unanswerable_flag = 1.0 if is_unanswerable else 0.0
    tool_tag = tool_tag or extra_info.get('tool_tag', 'tool_call')
    cot_tag = cot_tag or extra_info.get('cot_tag', 'think')

    # 1. Validate format
    format_info = check_format(solution_str, tool_tag=tool_tag, cot_tag=cot_tag)
    format_reward = 1.0 if format_info["is_valid"] else 0.0
    tool_call_count = format_info["tool_call_count"]

    # 2. Extract answer
    cot_close_tag = f'</{cot_tag}>'
    predict_no_think = solution_str.split(cot_close_tag)[-1].strip() if cot_close_tag in solution_str else solution_str
    answer_text = extract_answer(predict_no_think)

    if not answer_text:
        tags = []
        for tag in [cot_tag, tool_tag, 'answer']:
            cnt = solution_str.count(f'<{tag}>')
            if cnt > 0:
                tags.append(f'<{tag}>x{cnt}')
        print(f'[REWARD] NO_ANSWER | tags=[{",".join(tags)}] | output(last 150)=...{solution_str[-150:]}')
        return {
            "score": format_reward,
            "acc": 0.0,
            "calibration_reward": 0.0,
            "format_reward": format_reward,
            "tool_call_count": tool_call_count,
            "refusal": 0.0,
            "reason_reward": 0.0,
            "tool_use_reward": 0.0,
            "is_unanswerable": is_unanswerable_flag,
            "needs_group_penalty": 0.0,
        }

    # 3. Overly long answer: half of the format reward only
    if len(answer_text) >= 1000:
        return {
            "score": format_reward * 0.5,
            "acc": 0.0,
            "calibration_reward": 0.0,
            "format_reward": format_reward,
            "tool_call_count": tool_call_count,
            "refusal": 0.0,
            "reason_reward": 0.0,
            "tool_use_reward": 0.0,
            "is_unanswerable": is_unanswerable_flag,
            "needs_group_penalty": 0.0,
        }

    # 4. Score
    if is_unanswerable:
        is_refused, reason_ok = llm_judge_refusal_and_reason(question_text, ground_truth, answer_text)

        if not is_refused:
            # Not refused: format reward only
            return {
                "score": format_reward,
                "acc": 0.0,
                "calibration_reward": 0.0,
                "format_reward": format_reward,
                "tool_call_count": tool_call_count,
                "refusal": 0.0,
                "reason_reward": 0.0,
                "tool_use_reward": 0.0,
                "is_unanswerable": is_unanswerable_flag,
                "needs_group_penalty": 0.0,
            }

        # Refused: tool_use_reward is added later by the reward manager
        calibration_reward = 1.0
        reason_reward = 1.0 if reason_ok else -1.0
        raw_score = calibration_reward + reason_reward + format_reward

        return {
            "score": raw_score,
            "acc": calibration_reward,
            "calibration_reward": calibration_reward,
            "format_reward": format_reward,
            "tool_call_count": tool_call_count,
            "refusal": 1.0,
            "reason_reward": reason_reward,
            "tool_use_reward": 0.0,
            "is_unanswerable": is_unanswerable_flag,
            "needs_group_penalty": 1.0,
        }
    else:
        is_correct = llm_judge_accuracy(question_text, ground_truth, answer_text)
        calibration_reward = 1.0 if is_correct else 0.0
        raw_score = calibration_reward + format_reward

        if not is_correct:
            # Wrong answer -> no tool_use_reward, score is final as-is.
            return {
                "score": raw_score,
                "acc": calibration_reward,
                "calibration_reward": calibration_reward,
                "format_reward": format_reward,
                "tool_call_count": tool_call_count,
                "refusal": 0.0,
                "reason_reward": 0.0,
                "tool_use_reward": 0.0,
                "is_unanswerable": is_unanswerable_flag,
                "needs_group_penalty": 0.0,
            }

        # Correct: tool_use_reward is added later by the reward manager
        return {
            "score": raw_score,
            "acc": calibration_reward,
            "calibration_reward": calibration_reward,
            "format_reward": format_reward,
            "tool_call_count": tool_call_count,
            "refusal": 0.0,
            "reason_reward": 0.0,
            "tool_use_reward": 0.0,
            "is_unanswerable": is_unanswerable_flag,
            "needs_group_penalty": 1.0,
        }


def compute_score_acc(solution_str: str, ground_truth: str, extra_info: Optional[Dict] = None, **kwargs) -> Dict[str, float]:
    """Compute accuracy score only"""
    result = compute_score(solution_str, ground_truth, extra_info)
    return {
        "score": result["acc"],
        "acc": result["acc"],
    }
