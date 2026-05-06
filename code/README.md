
# Code for "Bias and Uncertainty in LLM-as-a-Judge Estimation"

## Simulation

Run simulations with `judge_simulation.ipynb`, which depends on
- `judge_simulation.py`

This notebook is used for the simulation results in
- `fig:judge-sim`
- `fig:sim-coverage-J`
- `fig:sim-coverage-dJ`
- `fig:sim-bias-J`
- `fig:sim-bias-dJ`

## MMLU-Pro use case

#### Benchmark Data

The benchmark data is available from [Hugging Face](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)

#### Running base-model calls

Use
```bash
python run_mmlu_pro.py
```
Outputs will be saved to `../data/`

You'll likely need to rerun a few times. There is some exception handling and limited retry logic within the code, but you'll probably max out the retries occasionally.

### LLM-as-a-Judge

Preparing calibration/test splits: `judge_dataset_split.ipynb`, which depends on
- `mmlu_pro_utils.py`

This notebook
- extracts the first correctly-formatted base-model response per question
- removes the final answer from the response before judging
- creates the calibration/test CSVs in `../data/`
- is the source for the counts reported in `tab:base-model-questions`

Running judge calls: `run_judge.py`

This script must be rerun for each subject/judge combination used in the paper:
- subjects: `math`, `biology`, `law`, `engineering`
- judges: `mistralai/mistral-large-2512`, `google/gemma-4-31b-it`

Use `bootstrap_judge.ipynb` to calculate point estimates and bootstrap CIs in
- `tab:judge-J`
- `fig:judge-cis`
- `tab:judge-theta-diffs`
- `tab:judge-q0q1`
- `tab:judge-J-additional`
- `tab:judge-theta-diffs-additional`
- `fig:judge-cis-additional`
- `tab:judge-theta-estimates`

The notebook contains sections for
- `math`
- `biology`
- `law`
- `engineering`

So it covers both the main-text MMLU-Pro results and the appendix law/engineering results. In particular:
- `tab:judge-J`, `tab:judge-theta-diffs`, and `fig:judge-cis` correspond to the `math` and `biology` sections
- `tab:judge-J-additional`, `tab:judge-theta-diffs-additional`, and `fig:judge-cis-additional` correspond to the `law` and `engineering` sections
- `tab:judge-q0q1` and `tab:judge-theta-estimates` use outputs from all four subject sections

That notebook depends on
- `bootstrap_judge_main.py`
- `bootstrap_judge_display.py`

## Compute Resources

The local analysis notebooks and simulations in this repository were run on a Lenovo ThinkPad P52 laptop with
- CPU: Intel Xeon E-2176M (6 cores / 12 threads)
- RAM: 62 GiB
- OS: Ubuntu 24.04

The simulation and bootstrap analysis code is CPU-only and should run on a standard laptop of similar class.

The data-collection stages in `run_mmlu_pro.py` and `run_judge.py` use hosted model inference via OpenRouter. Reproducing those API-call stages therefore does not require local training or local model-serving hardware beyond ordinary client-side execution.
