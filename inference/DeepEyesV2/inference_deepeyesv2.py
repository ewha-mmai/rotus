"""
Inference script for DeepEyesV2 on HARD-X.
Reads verl-format data and runs multi-turn agentic inference with code execution.

Usage:
    python inference_deepeyesv2.py \
        --data_path data/verl/deepeyesv2/HARD-X.json \
        --image_base_dir data/images \
        --output_path results_deepeyesv2.jsonl \
        --api_base http://localhost:8001/v1 \
        --code_sandbox_url http://127.0.0.1:18903/run_jupyter
"""

import os
import json
from openai import OpenAI
import base64
from io import BytesIO
from PIL import Image
import requests
import time
import re
import random
import sys
from typing import Optional
from math import ceil
import textwrap
import autopep8
from tqdm import tqdm
import argparse


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VERL_REPO = os.environ.get('VERL_REPO', os.path.join(REPO_ROOT, 'train', 'verl'))
if VERL_REPO not in sys.path:
    sys.path.insert(0, VERL_REPO)

from verl.experimental.agent_loop.tool_parser import CodeBlockParser  # noqa: E402
from verl.tools.jupyter_tool import (  # noqa: E402
    INITIALIZATION_CODE_TEMPLATE as JUPYTER_INIT_TEMPLATE,
    base64_to_pil_image as jupyter_base64_to_pil_image,
)


_CODE_BLOCK_REGEX = CodeBlockParser(tokenizer=None).code_block_regex


def generate_session_id():
    salted_str = str(int(time.time())) + str(random.randint(10000, 99999))
    salted_hash_str = str(hex(hash(salted_str.encode('utf-8')))).split('0x')[-1]
    return salted_hash_str


def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def maybe_resize_image(image):
    height, width = image.height, image.width
    if max(height, width) / min(height, width) > 200:
        max_val = max(height, width)
        min_val = min(height, width)
        old_scale = max_val / min_val
        max_ratio = min(150, old_scale / 2)
        target_max = int(min_val * max_ratio)
        if height > width:
            new_height = target_max
            new_width = int(width * old_scale / max_ratio)
        else:
            new_width = target_max
            new_height = int(height * old_scale / max_ratio)
        image = image.resize((int(new_width), int(new_height)), Image.LANCZOS)
        height, width = image.height, image.width

    if min(height, width) >= 32:
        return image

    ratio = 32 / min(height, width)
    new_height = ceil(height * ratio)
    new_width = ceil(width * ratio)
    new_image = image.resize((new_width, new_height), Image.LANCZOS)
    return new_image


def fix_python_indentation(code):
    try:
        lines = [line.strip() for line in code.split('\n') if line.strip()]
        fixed_lines = []
        indent = 0
        for line in lines:
            if any(line.startswith(kw) for kw in ['except', 'elif', 'else', 'finally']):
                indent = max(0, indent - 1)
            fixed_lines.append('    ' * indent + line)
            if line.endswith(':'):
                indent += 1
        temp_code = '\n'.join(fixed_lines)
        dedented_code = textwrap.dedent(temp_code).strip()
        formatted_code = autopep8.fix_code(dedented_code, options={'aggressive': 2})
        return formatted_code
    except Exception as e:
        print('Code Format Error:', e)
        return code


def extract_python_code(action_string: str) -> str:
    matches = _CODE_BLOCK_REGEX.findall(action_string)
    if not matches:
        return None
    match = matches[-1]
    code_content = match[0] if match[0] else match[1]
    if not code_content or not code_content.strip():
        return None
    code_content = code_content.strip()
    if code_content.startswith("```python"):
        code_content = code_content[len("```python"):].strip()
        if code_content.endswith("```"):
            code_content = code_content[:-3].strip()
    elif code_content.startswith("```"):
        code_content = code_content[3:].strip()
        if code_content.endswith("```"):
            code_content = code_content[:-3].strip()
    return code_content


def request_jupyter_execution(code_string, code_sandbox_url, session_id, code_timeout=200, request_timeout=240):
    try:
        response = requests.post(
            code_sandbox_url,
            json={
                "session_id": session_id,
                "code": code_string,
                "timeout": code_timeout
            },
            timeout=request_timeout
        )
        if response.status_code != 200:
            print(f' [ERROR code] Jupyter sandbox returned status code {response.status_code}')
            return None
        try:
            resjson = response.json()
        except ValueError as json_err:
            print(f' [ERROR code] Failed to parse JSON response: {json_err}')
            return None
        result_dict = resjson.get('output')
        if result_dict is None:
            print(f' [ERROR code] No output field in response')
            return None
    except requests.exceptions.Timeout:
        print(f' [ERROR code] Request to Jupyter sandbox timed out after {request_timeout}s')
        return None
    except requests.exceptions.ConnectionError as conn_err:
        print(f' [ERROR code] Connection to Jupyter sandbox failed: {conn_err}')
        return None
    except Exception as err:
        print(f' [ERROR code] Request to Jupyter sandbox failed: {err}')
        return None

    image_pil_list = []
    image_base64_list = result_dict.get("images", [])
    for idx, img in enumerate(image_base64_list):
        try:
            if not img or len(img) == 0:
                continue
            img_pil = jupyter_base64_to_pil_image(img)
            img_pil = maybe_resize_image(img_pil)
            image_pil_list.append(img_pil)
        except Exception as err:
            print(f' [ERROR code] Failed to decode image {idx}: {err}')
            continue

    return dict(
        status=resjson.get("status", "error"),
        execution_time=resjson.get("execution_time", -1.0),
        result=result_dict.get("result", ""),
        stdout=result_dict.get("stdout", ""),
        stderr=result_dict.get("stderr", ""),
        images=image_pil_list,
    )

INITIALIZATION_CODE_TEMPLATE = JUPYTER_INIT_TEMPLATE


def truncate_tool_response(text: str, max_length: int, truncate_side: str) -> str:
    if not text or len(text) <= max_length:
        return text
    if truncate_side == "left":
        return text[:max_length] + "...(truncated)"
    elif truncate_side == "right":
        return "(truncated)..." + text[-max_length:]
    else:
        length = max_length // 2
        return text[:length] + "...(truncated)..." + text[-length:]


def build_jupyter_response_text(exec_ret: Optional[dict], max_images_per_round: int = 10) -> tuple:
    if exec_ret is None:
        return "Error: Code execution failed - no response", []

    if exec_ret.get("status") != "success":
        error_msg = exec_ret.get("stderr", "") or exec_ret.get("result", "Unknown error")
        return f"Error: {error_msg}", []

    stdout = exec_ret.get("stdout", "")
    stderr = exec_ret.get("stderr", "")
    images = exec_ret.get("images", [])[:max_images_per_round]

    response_parts = []
    if stdout:
        response_parts.append(f"Output:\n{stdout}")
    if stderr:
        response_parts.append(f"Stderr:\n{stderr}")
    if images:
        response_parts.append(f"Generated {len(images)} image(s)")

    response_text = "\n".join(response_parts) if response_parts else "Code executed successfully (no output)"
    return response_text, images


def run_inference_single(client, model_name, image_path, system_prompt, user_prompt_text,
                         code_sandbox_url, session_id, max_turns=5,
                         max_tool_response_length=256, tool_response_truncate_side='middle',
                         max_images_per_round=10):
    """Run inference for a single sample using verl-format prompts."""

    base64_image = encode_image_to_base64(image_path)

    chat_message = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                {"type": "text", "text": user_prompt_text},
            ],
        }
    ]

    status = 'success'
    try_count = 0
    turn_idx = 0
    response_message = ""
    turn_history = []

    init_code_string = INITIALIZATION_CODE_TEMPLATE.format(base64_image=base64_image)
    init_ret = request_jupyter_execution(init_code_string, code_sandbox_url, session_id)

    if not init_ret or init_ret['status'] != 'success':
        return {
            'status': 'error',
            'response': '',
            'error': 'Initialization failed',
            'turns': 0
        }

    try:
        while True:
            if try_count >= max_turns:
                status = 'max_turns_exceeded'
                break

            params = {
                "model": model_name,
                "messages": chat_message,
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": 4096,  
                "stop": ["</answer>", "</code>"],
            }

            response = client.chat.completions.create(**params)
            response_message = response.choices[0].message.content or ""

            finish_reason = response.choices[0].finish_reason
            if finish_reason == 'stop':
                if '<code>' in response_message and '</code>' not in response_message:
                    response_message += '</code>'
                elif '<answer>' in response_message and '</answer>' not in response_message:
                    response_message += '</answer>'

            chat_message.append({
                "role": "assistant",
                "content": response_message
            })

            turn_data = {
                "turn": turn_idx,
                "assistant_response": response_message,
                "action_type": None,
                "code_executed": None,
                "code_output": None
            }

            if '</answer>' in response_message and '<answer>' in response_message:
                turn_data["action_type"] = "answer"
                turn_history.append(turn_data)
                turn_idx += 1
                try_count += 1
                break

            if '<code>' in response_message:
                turn_data["action_type"] = "code"
                code_string = extract_python_code(response_message)

                if not code_string:
                    code_result_string = "Error: Failed to extract code from <code> block"
                    turn_data["code_output"] = {"error": "Failed to extract code"}
                    image_list = []
                else:
                    code_string = fix_python_indentation(code_string)
                    turn_data["code_executed"] = code_string

                    exec_ret = request_jupyter_execution(code_string, code_sandbox_url, session_id)

                    turn_data["code_output"] = {
                        "status": (exec_ret or {}).get("status"),
                        "stdout": (exec_ret or {}).get("stdout", ""),
                        "stderr": (exec_ret or {}).get("stderr", ""),
                        "num_images": len((exec_ret or {}).get("images", [])),
                    }

                    code_result_string, image_list = build_jupyter_response_text(
                        exec_ret, max_images_per_round=max_images_per_round
                    )

                code_result_string = truncate_tool_response(
                    code_result_string, max_tool_response_length, tool_response_truncate_side
                )

                add_message = {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": code_result_string},
                    ],
                }
                if image_list:
                    for img in image_list:
                        buffered = BytesIO()
                        if img.mode in ("RGBA", "P"):
                            img = img.convert("RGB")
                        img.save(buffered, format="JPEG")
                        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
                        add_message["content"].append(
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}
                        )
                chat_message.append(add_message)

            turn_history.append(turn_data)
            turn_idx += 1
            try_count += 1

    except Exception as e:
        status = 'error'
        return {
            'status': status,
            'response': response_message,
            'error': str(e),
            'turns': turn_idx,
            'turn_history': turn_history
        }

    return {
        'status': status,
        'response': response_message,
        'turns': turn_idx,
        'turn_history': turn_history
    }


def resolve_image_path(verl_image_path, image_base_dir):
    """Absolute paths are used as is; relative ones are resolved under image_base_dir."""
    return os.path.join(image_base_dir, verl_image_path)


def main():
    parser = argparse.ArgumentParser(description='Run DeepEyesV2 inference on HARD-X')
    parser.add_argument('--data_path', type=str,
                        default=os.path.join(REPO_ROOT, 'data', 'verl', 'deepeyesv2', 'HARD-X.json'),
                        help='Path to verl-format JSON file')
    parser.add_argument('--image_base_dir', type=str,
                        default=os.path.join(REPO_ROOT, 'data', 'images'),
                        help='Base directory for resolving image paths')
    parser.add_argument('--output_path', type=str,
                        default='results_deepeyesv2.jsonl',
                        help='Path to save inference results')
    parser.add_argument('--api_base', type=str, default='http://localhost:8001/v1',
                        help='OpenAI API base URL')
    parser.add_argument('--code_sandbox_url', type=str, default='http://127.0.0.1:18903/run_jupyter',
                        help='Code sandbox URL')
    parser.add_argument('--extra_system_prompt', type=str, default='',
                        help="text appended to the system prompt")
    parser.add_argument('--max_turns', type=int, default=5,
                        help='Maximum number of assistant turns')
    parser.add_argument('--max_tool_response_length', type=int, default=256,
                        help='Max chars per tool response before truncation')
    parser.add_argument('--tool_response_truncate_side', type=str, default='middle',
                        choices=['left', 'right', 'middle'],
                        help='Truncation side for over-long tool responses')
    parser.add_argument('--max_images_per_round', type=int, default=10,
                        help='Max images kept per tool call')
    parser.add_argument('--start_idx', type=int, default=0,
                        help='Start index for processing')
    parser.add_argument('--end_idx', type=int, default=None,
                        help='End index for processing')

    args = parser.parse_args()

    # Initialize OpenAI client
    client = OpenAI(
        api_key="EMPTY",
        base_url=args.api_base,
    )

    # Get model name from vLLM server
    response = requests.get(f"{args.api_base}/models")
    models = response.json()
    model_name = models['data'][0]['id']
    print(f"Using model: {model_name}")

    # Load dataset (verl format)
    with open(args.data_path, 'r') as f:
        dataset = json.load(f)

    print(f"Loaded {len(dataset)} samples from {args.data_path}")

    # Determine processing range
    start_idx = args.start_idx
    end_idx = args.end_idx if args.end_idx is not None else len(dataset)
    dataset = dataset[start_idx:end_idx]
    print(f"Processing samples {start_idx} to {end_idx}")

    # Check for already processed samples
    processed_indices = set()
    if os.path.exists(args.output_path):
        with open(args.output_path, 'r') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    processed_indices.add(entry['index'])
                except:
                    pass
        print(f"Found {len(processed_indices)} already processed samples, will skip them")

    # Process dataset
    results = []
    for idx, sample in enumerate(tqdm(dataset, desc="DeepEyesV2 inference")):
        global_idx = start_idx + idx

        if global_idx in processed_indices:
            continue

        session_id = generate_session_id()

        # Resolve image path from verl format
        verl_image_path = sample['images'][0]['image']
        image_path = resolve_image_path(verl_image_path, args.image_base_dir)

        if not os.path.exists(image_path):
            print(f"Warning: Image not found: {image_path}")
            result_entry = {
                'index': global_idx,
                'question': sample['extra_info']['question'],
                'ground_truth': sample['extra_info']['answer'],
                'is_unanswerable': sample['extra_info']['is_unanswerable'],
                'data_source': sample['data_source'],
                'status': 'error',
                'error': 'Image not found',
                'model_answer': '',
                'turns': 0
            }
            results.append(result_entry)
            with open(args.output_path, 'a') as f:
                f.write(json.dumps(result_entry, ensure_ascii=False) + '\n')
            continue

        # Extract system and user prompts from verl format
        system_prompt = ""
        user_prompt_text = ""
        for msg in sample['prompt']:
            if msg['role'] == 'system':
                system_prompt = msg['content']
            elif msg['role'] == 'user':
                # Remove the <image>\n prefix since we'll pass it as image_url
                user_prompt_text = msg['content']
                if user_prompt_text.startswith('<image>\n'):
                    user_prompt_text = user_prompt_text[len('<image>\n'):]
        if args.extra_system_prompt:  # --idk-prompt: appended after the system prompt (same as the old run_all_*.sh --idk-prompt)
            system_prompt = system_prompt.rstrip() + '\n\n' + args.extra_system_prompt

        result = run_inference_single(
            client=client,
            model_name=model_name,
            image_path=image_path,
            system_prompt=system_prompt,
            user_prompt_text=user_prompt_text,
            code_sandbox_url=args.code_sandbox_url,
            session_id=session_id,
            max_turns=args.max_turns,
            max_tool_response_length=args.max_tool_response_length,
            tool_response_truncate_side=args.tool_response_truncate_side,
            max_images_per_round=args.max_images_per_round
        )

        # Extract model answer from <answer> tags
        model_answer_raw = result.get('response', '')
        answer_match = re.search(r'<answer>(.*?)</answer>', model_answer_raw, re.DOTALL)
        model_answer = answer_match.group(1).strip() if answer_match else ""

        result_entry = {
            'index': global_idx,
            'question': sample['extra_info']['question'],
            'ground_truth': sample['extra_info']['answer'],
            'is_unanswerable': sample['extra_info']['is_unanswerable'],
            'data_source': sample['data_source'],
            'model_answer': model_answer,
            'model_raw_response': model_answer_raw,
            'model_name': model_name,
            'status': result['status'],
            'turns': result['turns'],
            'turn_history': result.get('turn_history', []),
        }

        if 'error' in result:
            result_entry['error'] = result['error']

        results.append(result_entry)

        # Save incrementally
        with open(args.output_path, 'a') as f:
            f.write(json.dumps(result_entry, ensure_ascii=False) + '\n')

    # Print summary
    print(f"\nInference completed! Results saved to {args.output_path}")
    print(f"Total samples: {len(results)}")
    if results:
        success_count = sum(1 for r in results if r['status'] == 'success')
        max_turns_count = sum(1 for r in results if r['status'] == 'max_turns_exceeded')
        error_count = sum(1 for r in results if r['status'] == 'error')
        print(f"  Success: {success_count}")
        print(f"  Max turns exceeded: {max_turns_count}")
        print(f"  Error: {error_count}")

        answerable_count = sum(1 for r in results if not r['is_unanswerable'])
        unanswerable_count = sum(1 for r in results if r['is_unanswerable'])
        print(f"  Answerable: {answerable_count}, Unanswerable: {unanswerable_count}")


if __name__ == "__main__":
    main()
