# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""
Rotus reward manager: scores every rollout with compute_score(), then adds the tool-use reward.

The tool-use reward compares successful rollouts (correct answer or valid refusal) of the same prompt (uid).
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import torch
from tqdm import tqdm

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


def _unit_compute_reward(sample, reward_func, pbar=None):
    """Compute reward for a single sample."""
    data_source = sample["data_source"]
    response_str = sample["response_str"]
    ground_truth = sample["ground_truth"]
    extra_info = sample["extra_info"]

    result = reward_func(
        data_source=data_source,
        solution_str=response_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
    )

    if pbar is not None:
        pbar.update(1)
    return result


@register("rotus")
class RotusRewardManager(AbstractRewardManager):
    """Reward manager that adds the group-relative tool-use reward to the per-rollout score."""

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score=None,
        reward_fn_key="data_source",
        num_workers=32,
        max_turns=5,
    ) -> None:
        """
        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
                Expected to return a dict with "score", "tool_call_count", and "needs_group_penalty"
                keys (see rotus.compute_score).
            reward_fn_key: The key used to access the data source in the non-tensor batch data.
            num_workers: Number of parallel workers for reward computation.
            max_turns: Maximum turn budget t_max used to normalize the tool-use reward.
        """
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.num_workers = num_workers
        self.max_turns = int(max_turns)
        if self.max_turns < 2:
            raise ValueError(f"max_turns must be at least 2, got {max_turns}")

    def _extract_reward_from_rm_scores(
        self, data: DataProto, return_dict: bool = False
    ):
        """Return precomputed rewards if available, otherwise None."""
        if "rm_scores" not in data.batch.keys():
            return None

        reward_tensor = data.batch["rm_scores"]
        tool_reward_tensor = torch.zeros_like(reward_tensor)

        if return_dict:
            reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
            reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
            return {
                "reward_tensor": reward_tensor,
                "tool_reward_tensor": tool_reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        return reward_tensor

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        """Compute rewards for a batch of data using parallel execution, then add the
        group-relative tool_use_reward to samples that qualify for it, grouped by uid."""

        # If there is rm score, we directly return rm score
        reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
        if reward_from_rm_scores is not None:
            return reward_from_rm_scores

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        # Prepare input samples
        input_samples = []
        for i in range(len(data)):
            data_item = data[i]

            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
            rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
            extra_info["num_turns"] = num_turns
            extra_info["rollout_reward_scores"] = rollout_reward_scores
            uid = data_item.non_tensor_batch.get("uid", i)

            input_samples.append({
                "index": i,
                "uid": uid,
                "data_source": data_source,
                "prompt_str": prompt_str,
                "response_str": response_str,
                "ground_truth": ground_truth,
                "extra_info": extra_info,
                "valid_response_length": int(valid_response_length),
            })

        # Parallel reward computation (pass 1: raw per-sample components)
        print(f" [*] Start computing reward on {len(input_samples)} samples with {self.num_workers} workers...")
        pbar = tqdm(total=len(input_samples), desc=f"Compute reward ({self.num_workers} workers)")
        partial_reward_func = partial(_unit_compute_reward, reward_func=self.compute_score, pbar=pbar)

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            reward_results = list(executor.map(partial_reward_func, input_samples))
        pbar.close()

        # Pass 2: add the tool-use reward to successful rollouts, grouped by uid.
        uid_to_indices = defaultdict(list)
        for sample in input_samples:
            uid_to_indices[sample["uid"]].append(sample["index"])

        for indices in uid_to_indices.values():
            eligible = [
                idx for idx in indices
                if isinstance(reward_results[idx], dict) and reward_results[idx].get("needs_group_penalty", 0.0) == 1.0
            ]
            if not eligible:
                continue

            zero_call = [idx for idx in eligible if reward_results[idx]["tool_call_count"] == 0]
            tool_call = [idx for idx in eligible if reward_results[idx]["tool_call_count"] > 0]

            for idx in zero_call:
                result = reward_results[idx]
                result["tool_use_reward"] = 1.0
                result["score"] = result["score"] + 1.0

            if tool_call:
                min_calls = min(reward_results[idx]["tool_call_count"] for idx in tool_call)
                for idx in tool_call:
                    result = reward_results[idx]
                    extra_turns = result["tool_call_count"] - min_calls
                    tool_use_reward = max(0.0, 1.0 - extra_turns / (self.max_turns - 1))
                    result["tool_use_reward"] = tool_use_reward
                    result["score"] = result["score"] + tool_use_reward

        # Process results
        already_print_data_sources = {}
        for sample, score in zip(input_samples, reward_results):
            i = sample["index"]
            data_source = sample["data_source"]
            prompt_str = sample["prompt_str"]
            response_str = sample["response_str"]
            ground_truth = sample["ground_truth"]
            valid_response_length = sample["valid_response_length"]

            if isinstance(score, dict):
                reward = score["score"]
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = score

            reward_tensor[i, valid_response_length - 1] = reward

            # Print debug info for first few samples per data source
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                if isinstance(score, dict):
                    for key, value in score.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        # Metis's trainer always expects a tool_reward_tensor; unused here, so return zeros.
        tool_reward_tensor = torch.zeros_like(reward_tensor)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "tool_reward_tensor": tool_reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
