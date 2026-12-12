# LLM Routing

An experimental benchmark for deciding when to answer a question with a small local language model and when to escalate it to a stronger one. The project evaluates routing strategies on GSM8K using locally served Ollama models, then replays cached model outputs to compare answer quality, inference cost, and latency without repeatedly generating answers.

## Results overview

The repository includes plots generated from the replay outputs:

| Quality vs. cost | Accuracy vs. escalation rate |
| --- | --- |
| ![Quality versus cost](figures/fig1_quality_vs_cost.png) | ![Accuracy versus escalation rate](figures/fig2_accuracy_vs_escalation.png) |

| Latency | Transfer evaluation |
| --- | --- |
| ![Latency comparison](figures/fig3_latency.png) | ![Transfer comparison](figures/fig4_transfer.png) |

## What is evaluated

The default experiment is configured in [`configs/experiment.yaml`](configs/experiment.yaml). It uses fixed GSM8K splits (25 pilot, 50 calibration, and 100 evaluation questions), with pilot and calibration sampled from train and evaluation sampled from test. Calibration is used to set operating thresholds; evaluation is reserved for measuring the selected strategies.

The replay compares:

- **Small-only and strong-only** reference strategies.
- **Random escalation** at varying rates and an **input-difficulty** baseline based on question length, number count, and sentence count.
- **Self-consistency**, which samples the small model several times and escalates when sampled answers disagree.
- **Token-confidence routing**, using the small model's token probabilities.
- **Capability-profile, two-stage, and three-tier routing**, including small, medium, and strong model tiers.
- **RouteLLM's BERT router** as an optional baseline. Its scores are computed separately and then consumed by replay.
- An **oracle** reference that uses the correct answer and is not deployable.

The main configured models are `qwen2.5:1.5b`, `llama3.2:1b`, and `qwen2.5:7b`; the tiered experiment also uses `qwen2.5:3b`. Model names, prompts, generation settings, split sizes, and routing thresholds can be adjusted in the YAML configuration.

## Requirements

- Python and packages listed in [`requirements.txt`](requirements.txt).
- [Ollama](https://ollama.com/) running locally at the configured URL (`http://localhost:11434` by default).
- The configured Ollama models downloaded locally for fresh data collection.

Create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\\Scripts\\activate` instead. Start Ollama using its usual platform-specific method and download the models you need, for example:

```bash
ollama pull qwen2.5:1.5b
ollama pull llama3.2:1b
ollama pull qwen2.5:7b
ollama pull qwen2.5:3b
```

The sampled data splits are already present in `data/`. To download GSM8K and regenerate them with the configured seed and sizes, run:

```bash
python scripts/prepare_data.py
```

## Reproduce the main experiment

First collect outputs for the small models and the strong model on calibration and evaluation. Small-model collection includes greedy answers, token probabilities, and sampled answers; strong-model collection records greedy answers.

```bash
python scripts/run_collect.py --model qwen2.5:1.5b --split calibration --role small
python scripts/run_collect.py --model qwen2.5:1.5b --split evaluation --role small
python scripts/run_collect.py --model llama3.2:1b --split calibration --role small
python scripts/run_collect.py --model llama3.2:1b --split evaluation --role small
python scripts/run_collect.py --model qwen2.5:7b --split calibration --role strong
python scripts/run_collect.py --model qwen2.5:7b --split evaluation --role strong
```

Run the replay and generate plots:

```bash
python scripts/run_replay.py
python scripts/run_plots.py
```

`run_replay.py` writes both the primary results and a strict-cost sensitivity run. In the primary convention, a strategy that routes directly to the strong model does not pay for a small-model generation; the strict run counts that generation first. Replay operates on cached outputs and makes no model calls. The scripts report compute time with model load time excluded; self-consistency and router overhead are counted separately.

To run the pilot across the configured candidate models:

```bash
python scripts/run_pilot.py
```

For the tiered experiment, collect the configured medium model's calibration and evaluation outputs as a small model, then run:

```bash
python scripts/run_tiered_replay.py
```

For the optional RouteLLM comparison, use a separate environment with RouteLLM installed to score the questions, then use the main project environment for replay:

```bash
python scripts/score_routellm.py
python scripts/run_routellm_replay.py
```

The scoring script writes `results/routellm_scores.json` and refuses to overwrite an existing score file unless `--force` is provided. See the script's module notes for the RouteLLM environment details.

## Tests

Run the test suite with:

```bash
python -m pytest
```

## Repository layout

- `configs/experiment.yaml` — central experiment and model configuration.
- `data/` — pilot, calibration, and evaluation GSM8K samples.
- `src/routing/` — routing signals and strategy implementations.
- `src/experiments/` — collection, replay, and plotting logic.
- `scripts/` — command-line entry points for the experiment workflow.
- `results/` — cached model outputs and replay artifacts.
- `figures/` — generated comparison plots.


## Acknowledgements

- [RouteLLM](https://github.com/lm-sys/RouteLLM) by LMSYS for the baseline routing implementation.
- [Ollama](https://ollama.com) for local LLM inference and model serving.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k) for the mathematical reasoning benchmark.

## Author

**Bunty**

GitHub: [github.com/ayushsingh07cool](https://github.com/ayushsingh07cool)

Email: ayushkrsingh0307@gmail.com

---

*This project investigates the trade-off between inference efficiency and answer quality in multi-model LLM systems, with an emphasis on practical, locally deployed intelligent routing.*
