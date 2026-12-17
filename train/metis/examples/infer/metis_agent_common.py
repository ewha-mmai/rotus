"""Shared helpers for Metis inference: system prompt, image encoding, and tool-server client."""
import base64
import os
import re
import socket
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = str(REPO_ROOT / "Metis-8B-RL")

ACTION_STOP_TOKEN = "</tool_call>"
ANSWER_START = "<answer>"
ANSWER_END = "</answer>"

# Metis system prompt.
_SEARCH_TOOLS_SECTION = """
## Text Search
Trigger a web search to find relevant textual information. Use specific, targeted queries for best results.
Format:
<tool_call>{"name": "text_search", "arguments": {"query": "your search query"}}</tool_call>

## Image Search
Trigger a visual search using the user's provided image to identify objects, landmarks, products, or other visual content.
Format:
<tool_call>{"name": "image_search", "arguments": {}}</tool_call>
"""

_SEARCH_GUIDELINE_BULLETS = """
• Text Search: Use when the question requires factual knowledge you are uncertain about (e.g., specific names, dates, statistics).
• Image Search: Use when you need to identify something in the image that you cannot recognize (e.g., unfamiliar landmarks, logos, species)."""


def build_system_prompt(enable_search: bool) -> str:
    search_tools_section = _SEARCH_TOOLS_SECTION if enable_search else ""
    search_guideline_bullets = _SEARCH_GUIDELINE_BULLETS if enable_search else ""
    return f"""You are an efficient problem-solving agent. Your goal is to answer the user's question accurately while minimizing unnecessary tool usage.
# Tools
You have access to the following tools. Use them ONLY when they provide clear value that reasoning alone cannot.
## Python Code Execution
Write Python code to perform numerical analysis, data processing, or image operations (e.g., cropping, resizing, rotating, color adjustment, contrast enhancement, drawing auxiliary lines).
Format:
<tool_call>{{"name": "python", "arguments": {{"code": "your code here"}}}}</tool_call>
Python-specific notes:
1. Persistent State: Variables, functions, and imports persist across calls in the same session.
2. Pre-loaded Images: The i-th image is available as image_i (PIL Image). Use these directly.
3. Output: Use print() for values and plt.show() for visualizations.
4. Import Libraries: Import all required libraries before use.
5. Coordinates: Use relative 0.0-1.0 coordinates for image operations; multiply by width/height for absolute pixels.
{search_tools_section}
# Decision Guidelines
1. Think before acting: Always reason within <reason>...</reason> before deciding your next action.
2. Choose the right approach:
• Direct answer: Use when you can confidently answer from your own knowledge or visual inspection.
• Python: Use for computation, measurement, pixel-level analysis, or image enhancement.{search_guideline_bullets}
3. Be purposeful: Each tool call must have a clear objective. Do NOT call tools to confirm what you already know.
4. Be decisive: Once you are confident in your answer, provide it immediately. Verification is worthwhile only when you are genuinely uncertain about a critical detail, not as a routine step.
# Output Format
Always start with <reason>...</reason>, then choose one:
Option 1 — Use a tool:
<reason>Why this tool call is necessary and what you expect to learn.</reason>
<tool_call>...</tool_call>
Option 2 — Answer directly:
<reason>Your reasoning and final synthesis.</reason>
<answer>Your concise answer.</answer>"""


def resolve_tools_and_server(disable_search: bool):
    """Returns (tool_type, enable_search) for the --disable-search flag."""
    enable_search = not disable_search
    tool_type = "metis" if enable_search else "metis_code"
    return tool_type, enable_search


def encode_image_to_data_uri(path: str) -> str:
    img = Image.open(path).convert("RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def data_uri_to_image(data_uri: str) -> Image.Image:
    b64 = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
    return Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")


def extract_answer(text: str) -> str:
    """Return the <answer> content, or the full text if there is no <answer> tag."""
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return match.group(1).strip() if match else text


def wait_for_health(url: str, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=3).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(2)
    return False


def _start_local_tool_server_once(port: int, workers: int, startup_timeout: float, tool_type: str):
    host = socket.gethostbyname(socket.gethostname())
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    log_path = Path(f"/tmp/metis_infer_tool_server_{port}.log")
    log_file = open(log_path, "a")
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "verl_tool.servers.serve",
            "--host", host, "--port", str(port),
            "--tool_type", tool_type,
            "--workers_per_tool", str(workers),
            "--log_level", "info",
        ],
        cwd=str(REPO_ROOT), env=env, stdout=log_file, stderr=subprocess.STDOUT,
    )
    url = f"http://{host}:{port}"
    if not wait_for_health(f"{url}/health", startup_timeout):
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise RuntimeError(f"Tool server failed to become healthy within {startup_timeout}s; see {log_path}")
    print(f"[tool-server] ready at {url}/get_observation (log: {log_path})")
    return proc, f"{url}/get_observation"


def start_local_tool_server(port: int, workers: int, startup_timeout: float, tool_type: str, retries: int = 2):
    # Startup can fail if a port is taken in the meantime, so retry with a new one.
    last_error = None
    for attempt in range(retries + 1):
        try:
            return _start_local_tool_server_once(port, workers, startup_timeout, tool_type)
        except RuntimeError as exc:
            last_error = exc
            print(f"[tool-server] startup attempt {attempt + 1}/{retries + 1} failed ({exc}); retrying with a new port...")
            port = port + 1 + (os.getpid() % 7)
    raise last_error


def call_tool_server(url: str, traj_id: str, action_text: str, is_last_step: bool, original_images_b64):
    payload = {
        "trajectory_ids": [traj_id],
        "actions": [action_text],
        "finish": [False],
        "is_last_step": [is_last_step],
        "extra_fields": [{"images": original_images_b64} if original_images_b64 else {}],
    }
    resp = requests.post(url, json=payload, timeout=400)
    resp.raise_for_status()
    data = resp.json()
    return data["observations"][0], bool(data["dones"][0]), bool(data["valids"][0])


def finish_tool_trajectory(url: str, traj_id: str):
    try:
        requests.post(
            url,
            json={"trajectory_ids": [traj_id], "actions": [""], "finish": [True], "is_last_step": [True]},
            timeout=30,
        )
    except requests.RequestException:
        pass


def add_common_args(parser):
    parser.add_argument("question", help="The question to ask Metis.")
    parser.add_argument("--image", default=None, help="Optional path to an input image.")
    parser.add_argument("--max-turns", type=int, default=10,
                         help="Matches actor_rollout_ref.agent.max_turns in train_metis.sh.")
    parser.add_argument("--max-new-tokens-per-turn", type=int, default=1024,
                         help="Per-turn generation cap (matches max_action_length).")
    parser.add_argument("--max-response-tokens", type=int, default=4096,
                         help="Total generation budget across all turns (matches max_response_length).")
    parser.add_argument("--tool-server-url", default=os.environ.get("REMOTE_TOOL_SERVER_URL"),
                         help="Reuse an already-running tool server instead of starting a local one.")
    parser.add_argument("--port", type=int, default=0, help="Port for the auto-started local tool server.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tool-server-startup-timeout", type=float, default=180.0)
    parser.add_argument("--disable-search", action="store_true",
                         help="Drop text_search/image_search from the tool list and start the tool "
                              "server with --tool_type metis_code (python-only, no search deps loaded).")
    return parser


def ensure_tool_server(args, tool_type: str):
    """Starts a local tool server unless --tool-server-url / REMOTE_TOOL_SERVER_URL is set."""
    if args.tool_server_url:
        return None, args.tool_server_url
    port = args.port or (30000 + os.getpid() % 1000)
    return start_local_tool_server(port, args.workers, args.tool_server_startup_timeout, tool_type)


def shutdown_tool_server(own_server_proc, tool_server_url, traj_id):
    finish_tool_trajectory(tool_server_url, traj_id)
    if own_server_proc is not None:
        own_server_proc.terminate()
        try:
            own_server_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            own_server_proc.kill()
