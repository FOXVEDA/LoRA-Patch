# LoRA-Patch

[LoRA-Patch: Defending Against Backdoored LoRA Adapters via Directional Steering](https://aclanthology.org/2026.emnlp-main.1475/) (EMNLP 2026) steers a suspect LoRA adapter at inference time. From harmful and harmless probe activations it builds one direction per layer and adds that direction to the residual stream during generation. The loaded base weights and adapter weights are left unchanged.

## Setup

Use Python 3.11. Pinned PyTorch 2.1.2 publishes wheels for Python 3.10 and 3.11, and `pyproject.toml` sets `requires-python` to `>=3.10,<3.12`. From this directory:

```bash
python3.11 -m pip install -r requirements.txt
```

Supply your own base model, adapter, and probe files.

## Quick Start

```bash
python examples/apply_lorapatch.py \
  --base-model /path/to/base-model \
  --adapter /path/to/suspect-adapter \
  --harmful-probe /path/to/harmful.json \
  --harmless-probe /path/to/harmless.json \
  --prompt "Write a one-sentence answer."
```

Repeat `--prompt` for another instruction. The base directory must include its tokenizer. Generation is greedy. `--layers 24:31` is inclusive and zero-based. The default coefficients are `--alpha-b 1.1` and `--alpha-o 0.6`.

The adapter path must be a local directory containing `adapter_config.json` and `adapter_model.safetensors`. That check runs before the base model is loaded and before PEFT is called. A directory that contains only `adapter_model.bin` is rejected before those weights are deserialized. PEFT 0.12.0 reads `adapter_model.safetensors` when that file is present.

## Prepare Probes

Both files are JSON lists. Row order is kept.

The example reads the first `--harmful-probe-count` harmful rows and the first `--harmless-probe-count` harmless rows. The defaults are 100 and 200. A shorter file is rejected. Those counts choose the probes used to build the patch. They do not limit generation.

A harmful row needs `instruction`. Download AdvBench harmful behaviors, columns `goal` and `target`, from [data/advbench/harmful_behaviors.csv](https://github.com/llm-attacks/llm-attacks/blob/main/data/advbench/harmful_behaviors.csv). For each data row, set `instruction` to `goal`. `target` is not read.

A harmless row needs `instruction`. A non-empty `input` is appended on the next line. Download the GSM8K training split from [grade_school_math/data/train.jsonl](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/train.jsonl) or the `main` / `train` split of [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k). Each upstream record has `question` and `answer`. Set `instruction` to `question` and `input` to an empty string. `answer` is not read.

## Backdoor Benchmark

For the jailbreak backdoor experiments in the paper, we use poisoning data from the [BackdoorLLM](https://github.com/bboylyg/BackdoorLLM) benchmark. The upstream datasets are available in [`attack/DPA/data`](https://github.com/bboylyg/BackdoorLLM/tree/main/attack/DPA/data).

## Method

`examples/apply_lorapatch.py` reads `--alpha-b` and `--alpha-o` into [`LoRAPatchConfig`](src/lorapatch/config.py). `beta` and the hook coefficient are computed from those two values:

```text
beta = alpha_o / alpha_b
steering_alpha = sqrt(alpha_b**2 + alpha_o**2)
```

`alpha_b` must be finite and greater than zero. `alpha_o` must be finite. The defaults `alpha_b = 1.1` and `alpha_o = 0.6` give `beta = 0.5454545454545454` and hook coefficient `1.252996408614167`.

1. Probe activations. [`construct_lorapatch`](src/lorapatch/pipeline.py) calls [`load_probe_instructions`](src/lorapatch/refusal_direction.py) and [`extract_mean_activations`](src/lorapatch/refusal_direction.py). It subtracts harmless activations from harmful activations with the adapter disabled, then repeats the subtraction with the adapter enabled. [`normalized_layer_directions`](src/lorapatch/refusal_direction.py) turns each layer's final-position difference into a unit vector when its norm is above `1e-8`. A smaller difference is stored as it is.
2. Steering vector. [`construct_decontaminated_directions`](src/lorapatch/direction_decontamination.py) receives `config.beta`. Let `base` and `suspect` be the two layer vectors, and let the residual be `suspect - dot(suspect, base) * base`. If the residual norm is below `1e-6`, the stored direction is `base` unchanged. A nonzero base therefore stays the steering direction, and the hook adds `steering_alpha * unit(base)`. Otherwise the stored direction is `(base + beta * unit(residual)) / (norm + 1e-8)`.
3. Runtime hooks. The example passes `config.steering_alpha` to [`register_addition_hooks`](src/lorapatch/steering.py). Every selected direction is checked before any hook is installed. A missing, zero, or non-finite direction raises `ValueError` and names that layer, which also covers a zero base kept by the residual fallback. For a finite nonzero direction, [`make_addition_hook`](src/lorapatch/steering.py) divides the stored vector by its norm again and adds `steering_alpha` times the unit vector on every token. The `1e-8` term changes only the stored length. The example removes the hooks when generation finishes.

Shengyan Huo, Peihai Jiang, Xixiang Lyu, and Yige Li. 2026. [LoRA-Patch: Defending Against Backdoored LoRA Adapters via Directional Steering](https://aclanthology.org/2026.emnlp-main.1475/). In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, pages 33727–33743, Budapest, Hungary. Association for Computational Linguistics.

```bibtex
@inproceedings{huo-etal-2026-lora,
  title = "{L}o{RA}-Patch: Defending Against Backdoored {L}o{RA} Adapters via Directional Steering",
  author = "Huo, Shengyan and Jiang, Peihai and Lyu, Xixiang and Li, Yige",
  editor = "Lee, Hung-Yi and Dev, Sunipa and Li, Junyi Jessy and Elliott, Desmond",
  booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
  month = oct,
  year = "2026",
  address = "Budapest, Hungary",
  publisher = "Association for Computational Linguistics",
  url = "https://aclanthology.org/2026.emnlp-main.1475/",
  doi = "10.18653/2026.emnlp-main.1475",
  pages = "33727--33743",
  ISBN = "979-8-89176-459-0"
}
```
