<div align="center">

<h1>Calibrated Refusal Optimization for <br>Multimodal Tool-Use Agents</h1>

<p>
<b>AAAI 2027</b>
<br>
<a href="https://hyeminboo.github.io">Hyemin Boo</a>&emsp;
Yeongeun Byeon&emsp;
<a href="http://mmai.ewha.ac.kr/faculty/">Jiyoung Lee*</a>
<br>
Ewha Womans University
<br>
<sub>*Corresponding author</sub>
</p>


<img src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b?logo=arxiv&logoColor=white" alt="arXiv">
<a href="http://mmai.ewha.ac.kr/rotus"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Project-Page-2ea44f" alt="Project Page"></a>
<a href="#models"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-Rotus-ffc107" alt="Models"></a>
<a href="https://huggingface.co/datasets/hyeminboo/HARD"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-HARD-ffc107" alt="HARD dataset"></a>
<a href="https://huggingface.co/datasets/hyeminboo/HARD-X"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-HARD--X-ffc107" alt="HARD-X dataset"></a>

</div>

<br>

![Refusal collapse in tool-use agents, and refusal recall and accuracy with Rotus](asset/intro.png)

<br>

Agentic fine-tuning teaches multimodal models to use tools, but it can sharply degrade their ability to recognize unanswerable questions. We call this ***refusal collapse***. **Rotus** is a post-training calibration stage that gives existing tool-use agents more reliable refusal behavior.

- **A calibration reward** credits correct answers to answerable questions and refusals of unanswerable ones.
- **A reason reward** checks whether a refusal identifies the specific missing evidence.
- **A tool-use reward** penalizes extra interaction steps relative to the shortest successful tool-using rollout for each question.
- **HARD and HARD-X** are tool-demanding benchmarks for training and evaluating refusal behavior.


## Environment

We use two conda environments because training and inference need different vLLM versions (0.11.0 and 0.19.0).

| Environment | Used for |
|---|---|
| `verl` | training, checkpoint merging, inference clients and tool servers |
| `vllm` | judge server, inference server, evaluation |

The code was tested on Linux with Python 3.10, CUDA 12.8 builds of PyTorch, and NVIDIA H100 80GB GPUs. Run all commands in this README from the repository root.

```bash
git clone https://github.com/ewha-mmai/rotus.git
cd rotus
```

### `verl`

```bash
conda create -n verl python=3.10 -y
conda activate verl

pip install -r requirements-verl.txt
pip install --no-deps -e train/verl
```


### `vllm`

```bash
conda create -n vllm python=3.10 -y
conda activate vllm

pip install vllm==0.19.0 transformers==4.57.6 openai pillow tqdm requests
```

## Data

[HARD](https://huggingface.co/datasets/hyeminboo/HARD) is used for training and validation, and [HARD-X](https://huggingface.co/datasets/hyeminboo/HARD-X) for evaluation.

**1. Download the annotations.**

```bash
conda activate verl

hf download hyeminboo/HARD --repo-type dataset --local-dir data/HARD
hf download hyeminboo/HARD-X --repo-type dataset --local-dir data/HARD-X
```

**2. Download the images** into `data/images/`.<br>
They are not included in the datasets, so the script below fetches each image from its original source (listed on each dataset page) and keeps it under that source's license:

```bash
python scripts/download_images.py    # HARD and HARD-X

# HARD only
python scripts/download_images.py --annotations data/HARD/HARD.json data/HARD/HARD-val.json

# HARD-X only
python scripts/download_images.py --annotations data/HARD-X/HARD-X.json
```

**3. Convert the data** into the format of each model:

```bash
python scripts/prepare_data.py --model all    # or cof | deepeyesv2 | metis
```

The converted files are written to `data/verl/<model>/`, where the training and inference scripts look for them.

The prompts used to generate and filter the unanswerable questions are in [`data_generation/prompts.py`](data_generation/prompts.py).

## Models

| Agent | Base model (for training) | Rotus model (for inference) |
|---|---|---|
| CoF | [xintongzhang/CoF-rl-model-7b](https://huggingface.co/xintongzhang/CoF-rl-model-7b) | [hyeminboo/Rotus-CoF](https://huggingface.co/hyeminboo/Rotus-CoF) |
| DeepEyesV2 | [honglyhly/DeepEyesV2_7B_1031](https://huggingface.co/honglyhly/DeepEyesV2_7B_1031) | [hyeminboo/Rotus-DeepEyesV2](https://huggingface.co/hyeminboo/Rotus-DeepEyesV2) |
| Metis | [Accio-Lab/Metis-8B-RL](https://huggingface.co/Accio-Lab/Metis-8B-RL) | [hyeminboo/Rotus-Metis](https://huggingface.co/hyeminboo/Rotus-Metis) |

Download the models you need into `models/`. For example:
```bash
hf download hyeminboo/Rotus-CoF --local-dir models/Rotus-CoF
hf download hyeminboo/Rotus-DeepEyesV2 --local-dir models/Rotus-DeepEyesV2
hf download hyeminboo/Rotus-Metis --local-dir models/Rotus-Metis
```

Training also needs [Qwen2.5-72B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct-AWQ) as the reward judge:

```bash
hf download Qwen/Qwen2.5-72B-Instruct-AWQ --local-dir models/Qwen2.5-72B-Instruct-AWQ
```

## Training

![Overview of Rotus](asset/framework.png)



**1. Start the judge server** and keep it running during training.

```bash
conda activate vllm

CUDA_VISIBLE_DEVICES=0 vllm serve models/Qwen2.5-72B-Instruct-AWQ \
    --served-model-name judge \
    --port 18901 \
    --dtype float16 \
    --quantization awq_marlin \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.95 \
    --trust-remote-code
```

**2. Run training** 

```bash
conda activate verl
wandb login 

# CoF
bash train/verl/examples/grpo_trainer/Rotus/run_cof.sh

# DeepEyesV2
bash train/verl/examples/grpo_trainer/Rotus/run_deepeyesv2.sh

# Metis
bash train/verl/examples/grpo_trainer/Rotus/run_metis.sh
```

**3. Merge the checkpoint** into the Hugging Face format before inference. Replace `N` with the training step.

```bash
python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir outputs/rotus_cof/checkpoints/global_step_N/actor \
    --target_dir outputs/rotus_cof/merged
```

## Inference

```bash
# CoF
bash inference/CoF/run_bench_cof.sh --model-dir models/Rotus-CoF --results-dir results/rotus_cof

# DeepEyesV2
bash inference/DeepEyesV2/run_bench_deepeyes.sh --model-dir models/Rotus-DeepEyesV2 --results-dir results/rotus_deepeyesv2

# Metis
bash inference/Metis/run_bench_metis.sh --model-dir models/Rotus-Metis --results-dir results/rotus_metis
```


## Evaluation

We use GPT-5.4 as the judge, so an OpenAI API key is required.

```bash
conda activate vllm
export OPENAI_API_KEY=<your key>

# Truthfulness, Accuracy, Recall
python eval/evaluate_results.py --input_path results/rotus_cof/hardx_result.jsonl

# Rationale (uses the output of the command above)
python eval/evaluate_rationality.py \
    --input_path results/rotus_cof/hardx_result_eval_output.json \
    --data_path data/verl/cof/HARD-X.json
```


## License

The code and the Rotus models are released under the [Apache License 2.0](LICENSE). HARD is released under CC BY-SA 4.0 and HARD-X under CC BY-NC 4.0. The images are not redistributed and remain under the licenses of their original sources, listed on each dataset page.

## Acknowledgement

This work builds on [Chain-of-Focus](https://github.com/xtong-zhang/Chain-of-Focus), [DeepEyesV2](https://github.com/Visual-Agent/DeepEyesV2), [Metis](https://github.com/Accio-Lab/Metis), and [verl](https://github.com/verl-project/verl).<br>
We thank the authors for releasing their code and models.

## Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{boo2027rotus,
  title     = {Calibrated Refusal Optimization for Multimodal Tool-Use Agents},
  author    = {Boo, Hyemin and Byeon, Yeongeun and Lee, Jiyoung},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
