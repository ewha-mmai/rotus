# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Long-lived Jupyter kernel wrapper used by local_kernel_pool_server.py."""
import base64
import logging
import math
import os
import queue
import re
import sys
import time
from io import BytesIO
from typing import Dict, Optional

from PIL import Image

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

# Suppress noisy logs from jupyter_client
logging.getLogger("jupyter_client").setLevel(logging.WARNING)

# --- Image Processing Config ---
IMAGE_FACTOR = 32
MIN_PIXELS = 4 * 32 * 32      # 4096 pixels
MAX_PIXELS = 5120 * 32 * 32   # ~5.24M pixels (safety cap to prevent OOM)
MAX_RATIO = 200


# --- Math helper functions ---
def round_by_factor(number: int, factor: int) -> int:
    return round(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    return math.floor(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    return math.ceil(number / factor) * factor


# --- smart_resize core logic ---
def smart_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
    """
    Compute resized dimensions under total pixel constraints:
    1. Height/width divisible by factor (32)
    2. Total pixels within [min_pixels, max_pixels]
    3. Aspect ratio approximately preserved
    """
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, floor_by_factor(height / beta, factor))
        w_bar = max(factor, floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)

    return h_bar, w_bar


def process_image_with_pixel_limit(image: Image.Image) -> Image.Image:
    """
    Process image: handle extreme aspect ratios + smart_resize.

    Steps:
    1. Clamp extreme aspect ratios (>200)
    2. Apply smart_resize for pixel count and factor alignment
    """
    h, w = image.height, image.width

    # 1. Handle extreme aspect ratio (prevents Qwen2-VL errors)
    original_ratio = max(h, w) / min(h, w)
    if original_ratio > MAX_RATIO:
        logger.warning(f"Image has extreme aspect ratio {original_ratio:.1f}, clamping to {MAX_RATIO}")

        # Resize to target dimensions: keep shorter side, shrink longer side
        if h > w:
            new_h = int(w * MAX_RATIO)
            new_w = w
        else:
            new_w = int(h * MAX_RATIO)
            new_h = h

        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        h, w = new_h, new_w

    # 2. Apply smart_resize (ensures factor alignment and pixel count limits)
    new_h, new_w = smart_resize(h, w)

    # 3. Final resize if dimensions changed
    if (new_h, new_w) != (h, w):
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    return image


def process_base64_image_smart(base64_str: str) -> str:
    """
    Base64 wrapper: decode -> process -> re-encode in original format.
    """
    header = ""
    try:
        if "," in base64_str:
            header, base64_str = base64_str.split(",", 1)
            header += ","

        # Detect format
        fmt = "PNG"
        format_match = re.search(r"image/(\w+)", header)
        if format_match:
            fmt = format_match.group(1).upper()
            if fmt == "JPG":
                fmt = "JPEG"

        img_data = base64.b64decode(base64_str)
        with BytesIO(img_data) as bio:
            with Image.open(bio) as img:
                actual_fmt = img.format if img.format else fmt

                # Resize based on pixel limits
                processed_img = process_image_with_pixel_limit(img)

                # Re-save in original format without extra quality settings
                buffered = BytesIO()
                processed_img.save(buffered, format=actual_fmt)

                new_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
                return header + new_base64
    except Exception as e:
        logger.warning(f"Smart resize failed: {e}")
        return header + base64_str


def strip_ansi(s: str) -> str:
    """Removes ANSI escape codes from a string."""
    ansi_escape = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')
    return ansi_escape.sub('', s)


class LocalJupyterSession:
    """
    Manages a single, long-lived Jupyter kernel process for code execution.
    Intended to be owned by a single worker thread (see local_kernel_pool_server.py)
    -- unlike ipython_executor.py's copy of this class, this one is not meant to run
    inside a Ray actor.
    """

    @staticmethod
    def _drain_client_channels(client):
        """Helper method to drain all pending messages from client channels."""
        if not hasattr(client, 'channels_running') or not client.channels_running:
            return

        try:
            import zmq
            for channel_name in ['shell', 'iopub', 'stdin', 'control']:
                try:
                    channel = getattr(client, f'{channel_name}_channel', None)
                    if channel and hasattr(channel, 'socket'):
                        socket = channel.socket
                        if socket and not socket.closed:
                            socket.setsockopt(zmq.RCVTIMEO, 0)
                            drained = 0
                            while drained < 200:
                                try:
                                    socket.recv_multipart(zmq.NOBLOCK)
                                    drained += 1
                                except zmq.Again:
                                    break
                                except ValueError as e:
                                    if "DELIM" in str(e):
                                        logger.debug(f"Skipping corrupted message during drain: {e}")
                                        drained += 1
                                        continue
                                    break
                                except Exception:
                                    break
                except Exception:
                    pass
        except Exception:
            pass

    def __init__(self, timeout: float = 120.0, max_retries: int = 5, memory_limit_mb: Optional[int] = None):
        try:
            from jupyter_client import BlockingKernelClient
            # Alias to avoid name conflict with our KernelManager
            from jupyter_client import KernelManager as JupyterKM
        except ImportError as exc:
            raise RuntimeError(
                "The Jupyter backend requires 'jupyter_client' to be installed."
            ) from exc

        self._default_timeout = timeout

        # Retry kernel startup to handle port conflicts
        last_error = None
        last_kernel_log = None
        for attempt in range(max_retries):
            km = None
            client = None
            try:
                # Each session owns its kernel
                km = JupyterKM()
                if memory_limit_mb is not None:
                    # Cap virtual memory with `ulimit -v`
                    spec = km.kernel_spec
                    limit_kb = memory_limit_mb * 1024
                    argv = list(spec.argv)
                    python_aliases = {"python", f"python{sys.version_info[0]}", f"python{sys.version_info[0]}.{sys.version_info[1]}"}
                    if argv and argv[0] in python_aliases:
                        argv[0] = sys.executable
                    spec.argv = ["bash", "-c", f'ulimit -v {limit_kb}; exec "$0" "$@"'] + argv
                # Let Jupyter automatically select available ports
                km.start_kernel()

                if not km.is_alive():
                    raise RuntimeError("Kernel failed to start (process not alive after start_kernel)")

                client = km.blocking_client()
                client.start_channels()

                try:
                    client.wait_for_ready(timeout=60)
                except Exception as wait_error:
                    kernel_log = "No log available"
                    try:
                        if hasattr(km, 'kernel') and km.kernel:
                            if hasattr(km.kernel, 'poll') and km.kernel.poll() is not None:
                                if hasattr(km.kernel, 'stderr') and km.kernel.stderr:
                                    try:
                                        stderr_output = km.kernel.stderr.read()
                                        if stderr_output:
                                            kernel_log = f"Kernel stderr: {stderr_output[:1000]}"
                                    except Exception:
                                        pass
                                exit_code = km.kernel.poll()
                                kernel_log += f" | Exit code: {exit_code}"
                    except Exception as log_error:
                        logger.debug(f"Could not read kernel log: {log_error}")

                    last_kernel_log = kernel_log
                    raise RuntimeError(f"{wait_error} | {kernel_log}")

                # Success!
                self._km = km
                self._client = client
                logger.info(f"Jupyter kernel started successfully on attempt {attempt + 1}")
                return
            except Exception as e:
                last_error = e
                error_msg = str(e)
                is_retryable = (
                    "Address already in use" in error_msg or
                    "ZMQError" in str(type(e)) or
                    "Kernel died" in error_msg or
                    "kernel_info" in error_msg or
                    "process not alive" in error_msg
                )

                if is_retryable:
                    logger.warning(f"Attempt {attempt + 1}/{max_retries}: Retryable error, retrying... ({e})")
                    try:
                        if client is not None:
                            try:
                                LocalJupyterSession._drain_client_channels(client)
                                if client.channels_running:
                                    client.stop_channels()
                                time.sleep(0.2)
                            except Exception:
                                pass

                        if km is not None:
                            try:
                                if km.is_alive():
                                    km.shutdown_kernel(now=True)
                                    for _ in range(10):
                                        if not km.is_alive():
                                            break
                                        time.sleep(0.1)
                                    if km.is_alive():
                                        km.kill_kernel()
                                        time.sleep(0.2)
                            except Exception:
                                pass
                    except Exception:
                        pass

                    time.sleep(0.5 + attempt * 0.3)
                else:
                    logger.error(f"Non-retryable error on attempt {attempt + 1}: {e}")
                    raise

        error_details = f"Failed to start Jupyter kernel after {max_retries} attempts. Last error: {last_error}"
        if last_kernel_log:
            error_details += f" | {last_kernel_log}"
        logger.error(error_details)
        raise RuntimeError(error_details)

    def _receive_message(self, getter, timeout):
        """Poll so a pool memory guard can interrupt an otherwise silent kernel."""
        deadline = time.monotonic() + timeout
        while True:
            reason = getattr(self, "_abort_reason", None)
            if reason:
                raise RuntimeError(reason)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise queue.Empty()
            try:
                return getter(timeout=min(0.25, remaining))
            except queue.Empty:
                continue

    def execute(self, code: str, *, timeout: float | None = None) -> Dict:
        """Execute code in the kernel, returning a dictionary of outputs."""
        effective_timeout = timeout or self._default_timeout

        try:
            msg_id = self._client.execute(code, store_history=False, allow_stdin=False)
        except Exception as e:
            logger.error(f"Failed to submit code for execution: {e}")
            return {
                "success": False,
                "stdout": "",
                "stderr": f"Failed to submit code to kernel: {type(e).__name__}: {e}",
                "images": [],
            }

        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        image_parts: list[str] = []
        success = True
        error_processed_from_iopub = False

        while True:
            try:
                msg = self._receive_message(self._client.get_iopub_msg, effective_timeout)
            except queue.Empty as exc:
                stderr_parts.append("Timeout: Kernel didn't produce output in time.\n" + str(exc))
                success = False
                break
            except ValueError as e:
                if "DELIM" in str(e) or "msg_list" in str(e):
                    logger.warning(f"ZMQ message format error (corrupted message): {e}")
                    stderr_parts.append(f"Kernel communication error: {e}\nKernel may need reset.")
                    success = False
                    break
                else:
                    raise
            except Exception as e:
                logger.error(f"Unexpected error getting iopub message: {e}")
                stderr_parts.append(f"Communication error: {type(e).__name__}: {e}")
                success = False
                break

            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue

            msg_type = msg.get("msg_type")
            content = msg.get("content", {})

            if msg_type == "stream":
                text = content.get("text", "")
                if content.get("name") == "stdout":
                    stdout_parts.append(text)
                else:
                    stderr_parts.append(text)
            elif msg_type == "error":
                success = False
                error_processed_from_iopub = True
                traceback_data = content.get("traceback")
                if traceback_data:
                    stderr_parts.append("\n".join(traceback_data))
                else:
                    ename = content.get("ename", "")
                    evalue = content.get("evalue", "")
                    stderr_parts.append(f"{ename}: {evalue}".strip())
            elif msg_type in {"execute_result", "display_data"}:
                data = content.get("data", {})
                if "image/png" in data:
                    ori_data = f"data:image/png;base64,{data['image/png']}"
                    image_parts.append(process_base64_image_smart(ori_data))
                elif "image/jpeg" in data:
                    ori_data = f"data:image/jpeg;base64,{data['image/jpeg']}"
                    image_parts.append(process_base64_image_smart(ori_data))
                elif "text/plain" in data:
                    stdout_parts.append(data["text/plain"])
            elif msg_type == "status" and content["execution_state"] == "idle":
                break

        while True:
            try:
                reply = self._receive_message(self._client.get_shell_msg, max(10.0, effective_timeout / 10))
            except queue.Empty as exc:
                stderr_parts.append("Timeout: kernel didn't send execution reply in time.\n" + str(exc))
                break
            except ValueError as e:
                if "DELIM" in str(e) or "msg_list" in str(e):
                    logger.warning(f"ZMQ message format error on shell channel: {e}")
                    stderr_parts.append(f"Kernel communication error on shell channel: {e}")
                    success = False
                    break
                else:
                    raise
            except Exception as e:
                logger.error(f"Unexpected error getting shell message: {e}")
                stderr_parts.append(f"Shell communication error: {type(e).__name__}: {e}")
                success = False
                break

            if reply.get("parent_header", {}).get("msg_id") != msg_id:
                continue

            reply_content = reply.get("content", {})
            if reply_content.get("status") == "error" and not error_processed_from_iopub:
                success = False
                if "traceback" in reply_content:
                    stderr_parts.extend(reply_content["traceback"])
                else:
                    ename = reply_content.get("ename", "UnknownError")
                    evalue = reply_content.get("evalue", "")
                    stderr_parts.append(f"{ename}: {evalue}".strip())
            break

        stdout = strip_ansi("".join(stdout_parts))
        stderr = strip_ansi("".join(stderr_parts))

        # Discard images if execution failed
        if not success and len(image_parts) > 0:
            logger.info(
                f"Execution failed but {len(image_parts)} image(s) were generated before error. "
                f"Discarding images to avoid partial success signals."
            )
            image_parts = []

        return {
            "success": success,
            "stdout": stdout,
            "stderr": stderr,
            "images": image_parts,
        }

    def close(self) -> None:
        """Shutdown the kernel and clean up resources."""
        if hasattr(self, '_client'):
            try:
                if self._client.channels_running:
                    logger.debug("Draining pending messages from client channels...")
                    LocalJupyterSession._drain_client_channels(self._client)
                    self._client.stop_channels()
                    time.sleep(0.2)
            except Exception as e:
                logger.warning(f"Error stopping client channels: {e}")

            try:
                if hasattr(self._client, 'cleanup_connection'):
                    self._client.cleanup_connection()
            except Exception as e:
                logger.debug(f"Error cleaning up client connection: {e}")

        if hasattr(self, '_km'):
            try:
                if self._km.is_alive():
                    self._km.shutdown_kernel(now=True)
                    for _ in range(20):
                        if not self._km.is_alive():
                            break
                        time.sleep(0.1)

                    if self._km.is_alive():
                        logger.warning("Kernel still alive after shutdown, force killing...")
                        self._km.kill_kernel()
                        time.sleep(0.1)

                if hasattr(self._km, 'cleanup_connection'):
                    self._km.cleanup_connection()
            except Exception as e:
                logger.warning(f"Error shutting down kernel: {e}")

    def __del__(self) -> None:
        self.close()
