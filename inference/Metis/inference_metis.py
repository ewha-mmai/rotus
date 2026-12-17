"""
Inference script for Metis on HARD-X.
Reads verl-format data and runs multi-turn agentic inference with the verl_tool tool server.

Usage:
    python inference_metis.py \
        --data_path data/verl/metis/HARD-X.json \
        --image_base_dir data/images \
        --output_path results_metis.jsonl \
        --api_base http://localhost:8050/v1 \
        --tool_server_url http://127.0.0.1:30569/get_observation
"""

import argparse
import os
import re
import sys

import requests
from openai import OpenAI
from PIL import Image
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
METIS_REPO_PATH = os.environ.get("METIS_REPO_PATH", os.path.join(REPO_ROOT, "train", "metis"))
sys.path.insert(0, os.path.join(METIS_REPO_PATH, "examples", "infer"))
from metis_agent_common import (  # noqa: E402
    ACTION_STOP_TOKEN,
    build_system_prompt,
    call_tool_server,
    encode_image_to_data_uri,
    extract_answer,
    finish_tool_trajectory,
    resolve_tools_and_server,
)
import uuid  # noqa: E402


def resolve_image_path(verl_image_path, image_base_dir):
    """Absolute paths are used as is; relative ones are resolved under image_base_dir."""
    return os.path.join(image_base_dir, verl_image_path)


def chat_completion(client, model, messages, max_tokens, temperature):
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=[ACTION_STOP_TOKEN, "<|im_end|>"],
        extra_body={"include_stop_str_in_output": True},
    )
    content = response.choices[0].message.content or ""
    completion_tokens = response.usage.completion_tokens if response.usage else 0
    if "<tool_call>" in content and ACTION_STOP_TOKEN not in content:
        content += ACTION_STOP_TOKEN
    return content, completion_tokens


def run_inference_single(client, model_name, image_path, question_text, tool_server_url,
                          enable_search, max_turns, max_new_tokens_per_turn,
                          max_response_tokens, temperature, extra_system_prompt=''):
    data_uri = encode_image_to_data_uri(image_path)
    system_prompt = build_system_prompt(enable_search)
    if extra_system_prompt:  # --idk-prompt: appended after the system prompt
        system_prompt = system_prompt.rstrip() + '\n\n' + extra_system_prompt
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": question_text},
            ],
        },
    ]

    traj_id = uuid.uuid4().hex
    turn_history = []
    full_response = ""
    status = "success"
    turns = 0

    try:
        for turn in range(max_turns):
            is_last_step = turn == max_turns - 1
            remaining_budget = max(max_response_tokens - sum(t.get("completion_tokens", 0) for t in turn_history), 0)
            max_tokens = min(max_new_tokens_per_turn, remaining_budget)
            if max_tokens <= 0:
                status = "max_turns_exceeded"
                break

            gen_text, completion_tokens = chat_completion(client, model_name, messages, max_tokens, temperature)
            full_response += gen_text
            turns = turn + 1

            turn_data = {"turn": turn, "output": gen_text, "completion_tokens": completion_tokens,
                         "action_type": None}

            if ACTION_STOP_TOKEN in gen_text:
                action_text = gen_text.split(ACTION_STOP_TOKEN)[0] + ACTION_STOP_TOKEN
                if is_last_step:
                    turn_data["action_type"] = "tool_call_truncated"
                    turn_history.append(turn_data)
                    status = "max_turns_exceeded"
                    break

                turn_data["action_type"] = "tool_call"
                obs, done, valid = call_tool_server(tool_server_url, traj_id, action_text, is_last_step, [data_uri])
                obs_text = obs if isinstance(obs, str) else obs.get("obs", "")
                obs_images = [] if isinstance(obs, str) else (obs.get("image") or [])
                if isinstance(obs_images, str):
                    obs_images = [obs_images]
                turn_data["valid_action"] = valid
                turn_history.append(turn_data)

                messages.append({"role": "assistant", "content": action_text})
                user_content = [{"type": "text", "text": obs_text}]
                for img_uri in obs_images:
                    user_content.append({"type": "image_url", "image_url": {"url": img_uri}})
                messages.append({"role": "user", "content": user_content})

                if done:
                    break
            else:
                turn_data["action_type"] = "answer" if "<answer>" in gen_text else "no_answer"
                turn_history.append(turn_data)
                if "<answer>" not in gen_text:
                    status = "no_answer"
                break
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"status": "error", "full_response": full_response, "error": str(e),
                "turns": turns, "turn_history": turn_history}
    finally:
        finish_tool_trajectory(tool_server_url, traj_id)

    if "<answer>" not in full_response and status == "success":
        status = "max_turns_exceeded" if turns >= max_turns else "no_answer"

    return {"status": status, "full_response": full_response, "turns": turns, "turn_history": turn_history}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_path", required=True, help="Path to verl-format JSON file.")
    parser.add_argument("--image_base_dir", required=True)
    parser.add_argument("--output_path", default="results_metis.jsonl")
    parser.add_argument("--api_base", default="http://localhost:8050/v1")
    parser.add_argument("--served_model_name", default=None,
                         help="Defaults to auto-detecting via GET <api_base>/models.")
    parser.add_argument("--tool_server_url", required=True,
                         help="URL of a shared, already-running verl_tool.servers.serve tool server ")
    parser.add_argument("--disable_search", action="store_true")
    parser.add_argument("--extra_system_prompt", type=str, default="",
                        help="text appended to the system prompt")
    parser.add_argument("--max_turns", type=int, default=5)
    parser.add_argument("--max_new_tokens_per_turn", type=int, default=4096)
    parser.add_argument("--max_response_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=None)
    args = parser.parse_args()

    _, enable_search = resolve_tools_and_server(args.disable_search)

    client = OpenAI(api_key="EMPTY", base_url=args.api_base)
    if args.served_model_name:
        model_name = args.served_model_name
    else:
        response = requests.get(f"{args.api_base}/models", timeout=30)
        model_name = response.json()["data"][0]["id"]
    print(f"[INFO] Using model: {model_name}")

    import json
    with open(args.data_path, "r") as f:
        dataset = json.load(f)
    print(f"[INFO] Loaded {len(dataset)} samples from {args.data_path}")

    start_idx = args.start_idx
    end_idx = args.end_idx if args.end_idx is not None else len(dataset)
    dataset = dataset[start_idx:end_idx]
    print(f"[INFO] Processing samples {start_idx} to {end_idx}")

    processed_indices = set()
    if os.path.exists(args.output_path):
        with open(args.output_path, "r") as f:
            for line in f:
                try:
                    processed_indices.add(json.loads(line)["index"])
                except Exception:
                    pass
        print(f"[INFO] Found {len(processed_indices)} already processed samples, will skip them")

    results = []
    for idx, sample in enumerate(tqdm(dataset, desc="Metis inference")):
        global_idx = start_idx + idx
        if global_idx in processed_indices:
            continue

        verl_image_path = sample["images"][0]["image"]
        image_path = resolve_image_path(verl_image_path, args.image_base_dir)

        if not os.path.exists(image_path):
            print(f"[WARNING] Image not found: {image_path}")
            result_entry = {
                "index": global_idx,
                "question": sample["extra_info"]["question"],
                "ground_truth": sample["extra_info"]["answer"],
                "is_unanswerable": sample["extra_info"]["is_unanswerable"],
                "data_source": sample["data_source"],
                "status": "error",
                "error": "Image not found",
                "model_answer": "",
                "turns": 0,
            }
            results.append(result_entry)
            with open(args.output_path, "a") as f:
                f.write(json.dumps(result_entry, ensure_ascii=False) + "\n")
            continue

        question_text = sample["extra_info"]["question"]

        result = run_inference_single(
            client=client, model_name=model_name, image_path=image_path,
            question_text=question_text, tool_server_url=args.tool_server_url,
            enable_search=enable_search, max_turns=args.max_turns,
            max_new_tokens_per_turn=args.max_new_tokens_per_turn,
            max_response_tokens=args.max_response_tokens, temperature=args.temperature,
            extra_system_prompt=args.extra_system_prompt,
        )

        full_response = result.get("full_response", "")
        model_answer = extract_answer(full_response) if "<answer>" in full_response else ""

        result_entry = {
            "index": global_idx,
            "question": sample["extra_info"]["question"],
            "ground_truth": sample["extra_info"]["answer"],
            "is_unanswerable": sample["extra_info"]["is_unanswerable"],
            "data_source": sample["data_source"],
            "model_answer": model_answer,
            "model_raw_response": full_response,
            "model_name": model_name,
            "status": result["status"],
            "turns": result["turns"],
            "turn_history": result.get("turn_history", []),
        }
        if "error" in result:
            result_entry["error"] = result["error"]

        results.append(result_entry)
        with open(args.output_path, "a") as f:
            f.write(json.dumps(result_entry, ensure_ascii=False) + "\n")

    print(f"\n{'='*50}")
    print(f"Inference completed! Results saved to {args.output_path}")
    print(f"Total samples: {len(results)}")
    if results:
        success_count = sum(1 for r in results if r["status"] == "success")
        max_turns_count = sum(1 for r in results if r["status"] == "max_turns_exceeded")
        error_count = sum(1 for r in results if r["status"] == "error")
        print(f"  Success: {success_count}")
        print(f"  Max turns exceeded: {max_turns_count}")
        print(f"  Error: {error_count}")
        answerable_count = sum(1 for r in results if not r["is_unanswerable"])
        unanswerable_count = sum(1 for r in results if r["is_unanswerable"])
        print(f"  Answerable: {answerable_count}, Unanswerable: {unanswerable_count}")
        total_tool_calls = sum(
            sum(1 for t in r.get("turn_history", []) if t.get("action_type") == "tool_call")
            for r in results
        )
        avg_turns = sum(r["turns"] for r in results) / len(results)
        print(f"  Total tool calls: {total_tool_calls}")
        print(f"  Avg turns per sample: {avg_turns:.2f}")


if __name__ == "__main__":
    main()
