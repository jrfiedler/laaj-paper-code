"""
Run MMLU-Pro experiments via OpenRouter.

For each (model, prompt_variant, category, question, run) tuple, calls the
model and saves the raw response. Scoring is done separately.

Usage:
    export OPENROUTER_API_KEY=sk-or-...
    python run_mmlu_pro.py

Outputs one JSON file per (model, variant, category) in a subdirectory of ../data/:
    {model_slug}__{variant}__{category}.json

Each file is a list of records:
    {"question_id": ..., "run": ..., "answer": ..., "raw_response": ...}

Re-running is safe: already-completed (question_id, run) pairs are skipped.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

from openai import OpenAI
import pandas as pd


# ── Config ────────────────────────────────────────────────────────────────────

CATEGORIES = ["math"]  # run "math" and "biology" separately; downstream analysis expects separate output directories
INSTRUCTION_SET = 2  # which instruction variant to use (1 or 2); see prompt templates below
DATA_DIR = Path(__file__).parent.parent / "data"

CONFIG = {
    # OpenRouter model IDs. Pin versions for reproducibility.
    # Temporal spread is intentional: original MMLU-Pro paper (2024) → recent (2026),
    # to see whether the CoT-vs-direct gap changes with newer models.
    "models": [
        # Gemma family
        "google/gemma-3-12b-it",             # Gemma 3 12B (Mar 2025)
        # LLama family
        "meta-llama/llama-3-8b-instruct",    # Llama 3 8B instruct (Apr 2024)
        # Qwen family
        "qwen/qwen-2.5-7b-instruct",         # Qwen 2.5 7B (Sep 2024)
        "qwen/qwen3-8b",                     # Qwen 3   8B (Apr 2025)
        "qwen/qwen3.5-9b",                   # Qwen 3.5 9B (Mar 2026)

        # Couldn't access reliably
        #"google/gemma-7b-it",                # Gemma 1  7B (Feb 2024; in MMLU-Pro paper Table 3)
        #"google/gemma-2-9b-it",              # Gemma 2  9B (Jun 2024)
        #"meta-llama/llama-3-8b",             # Llama 3 8B (May 2024); Used in Table 3
        #"meta-llama/llama-3.3-8b-instruct",  # Llama 3 8B instruct (May 2025)
    ],
    "categories": CATEGORIES,
    "prompt_variants": ["cot", "direct"],
    "k": 5,                  # runs per (question, variant, model)
    "temperature": 0.0,      # 0 to demonstrate non-determinism per Atil et al. (2025)
    "max_tokens": 16384,
    "max_questions": None,   # set to e.g. 200 to subsample; None = all questions
    "data_dir": DATA_DIR,
    "output_dir": DATA_DIR / f"outputs_{'_'.join(CATEGORIES)}_{INSTRUCTION_SET}",
    "delay_seconds": 0.5,    # default delay between API calls
    "delay_seconds_by_model": {
        "qwen/qwen-2.5-7b-instruct": 2.0,   # rate-limited upstream
    },
    "max_workers": 4,        # parallel model threads; keep below n(models) to avoid
                             # hammering shared providers (3 Gemma models share Google)
}

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CHOICE_MAP = "ABCDEFGHIJ"

# ── Prompts ───────────────────────────────────────────────────────────────────

COT_INSTRUCTION_1 = (
    'The following are multiple choice questions (with answers) about {category}. '
    'Think step by step and then output the answer in the format of '
    '"The answer is (X)" at the end.\n\n'
)

COT_INSTRUCTION_2 = (
    'The following are six multiple choice questions about {category}. '
    'The first five are solved for you, with answers given. '
    'The last one is a test question for you to solve. '
    'Think step by step and then output the answer in the format of '
    '"The answer is (X)" where X is the correct or best letter choice. '
    'If you do not end your answer in this format, or if you do not select exactly one choice, '
    'your answer will be judged as incorrect.\n\n'
)

# Direct Answer: no CoT instruction, same answer format for consistent extraction.
DIRECT_INSTRUCTION_1 = (
    'The following are multiple choice questions (with answers) about {category}. '
    'Reply with "The answer is (X)" where X is the correct letter choice.\n\n'
)

# Direct Answer: no CoT instruction, same answer format for consistent extraction.
DIRECT_INSTRUCTION_2 = (
    'The following are six multiple choice questions about {category}. '
    'The first five are solved for you, with answers given. '
    'The last one is a test question for you to solve. '
    'Reply with "The answer is (X)" where X is the correct or best letter choice. '
    'If you do not end your answer in this format, or if you do not select exactly one choice, '
    'your answer will be judged as incorrect.\n\n'
)


if INSTRUCTION_SET == 1:
    COT_INSTRUCTION = COT_INSTRUCTION_1
    DIRECT_INSTRUCTION = DIRECT_INSTRUCTION_1
elif INSTRUCTION_SET == 2:
    COT_INSTRUCTION = COT_INSTRUCTION_2
    DIRECT_INSTRUCTION = DIRECT_INSTRUCTION_2
else:
    raise ValueError(f"Invalid instruction_set: {INSTRUCTION_SET}")


def format_options(options):
    out = ""
    for i, opt in enumerate(options):
        if opt != "N/A":
            out += f"{CHOICE_MAP[i]}. {opt}\n"
    return out


def format_few_shot_example(question, options, answer_text):
    return (
        f"Question: {question}\n"
        f"Options: {format_options(options)}"
        f"Answer: {answer_text}\n\n"
    )


def build_prompt(test_row, few_shot_rows, variant):
    category = test_row["category"]

    if variant == "cot":
        prompt = COT_INSTRUCTION.format(category=category)
        for row in few_shot_rows:
            cot = row["cot_content"]
            if cot.startswith("A: "):
                cot = cot[3:]
            prompt += format_few_shot_example(row["question"], row["options"], cot)
        # Prime the model to start reasoning (matches original MMLU-Pro eval)
        prompt += (
            f"Question: {test_row['question']}\n"
            f"Options: {format_options(test_row['options'])}"
            "Answer: Let's think step by step."
        )
    else:  # direct
        prompt = DIRECT_INSTRUCTION.format(category=category)
        for row in few_shot_rows:
            letter = CHOICE_MAP[row["answer_index"]]
            prompt += format_few_shot_example(
                row["question"], row["options"], f"The answer is ({letter})."
            )
        prompt += (
            f"Question: {test_row['question']}\n"
            f"Options: {format_options(test_row['options'])}"
            "Answer: "
        )

    return prompt

# ── Data ──────────────────────────────────────────────────────────────────────

def load_data(data_dir):
    data_dir = Path(data_dir)
    test_paths = sorted(data_dir.glob("*test*.parquet"))
    val_paths = sorted(data_dir.glob("*validation*.parquet"))
    if len(test_paths) != 1:
        raise ValueError(
            f"Expected exactly one test parquet in {data_dir}, found {len(test_paths)}: "
            f"{[p.name for p in test_paths]}"
        )
    if len(val_paths) != 1:
        raise ValueError(
            f"Expected exactly one validation parquet in {data_dir}, found {len(val_paths)}: "
            f"{[p.name for p in val_paths]}"
        )
    test_df = pd.read_parquet(test_paths[0])
    val_df = pd.read_parquet(val_paths[0])
    return test_df, val_df


def get_few_shot_rows(val_df, category):
    return val_df[val_df["category"] == category].to_dict("records")

# ── API ───────────────────────────────────────────────────────────────────────

def call_model(client, model, prompt, temperature, max_tokens, retries=3):
    """Returns a dict with content, token counts, cost, and latency, or None on failure."""
    for attempt in range(retries):
        try:
            t0 = time.time()
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            latency_ms = round((time.time() - t0) * 1000)
            usage = response.usage
            # OpenRouter includes cost as a non-standard field in usage.
            cost = getattr(usage, "model_extra", {}).get("cost") if usage else None
            return {
                "content": response.choices[0].message.content,
                "input_tokens": usage.prompt_tokens if usage else None,
                "output_tokens": usage.completion_tokens if usage else None,
                "cost": cost,
                "latency_ms": latency_ms,
            }
        except Exception as e:
            wait = 2 ** attempt * 5
            if attempt < retries - 1:
                print(f"\n  [{attempt+1}/{retries}] Error: {e}. Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"\n  Failed after {retries} attempts: {e}")
                return None

# ── Output ────────────────────────────────────────────────────────────────────

def output_path(output_dir, model, variant, category):
    slug = model.replace("/", "__").replace(":", "_").replace(".", "-")
    return Path(output_dir) / f"{slug}__{variant}__{category}.json"


def load_existing(path):
    if path.exists():
        with open(path) as f:
            results = json.load(f)
        # Exclude None responses so they are retried on rerun.
        results = [r for r in results if r["raw_response"] is not None]
        done = {(r["question_id"], r["run"]) for r in results}
        return results, done
    return [], set()


def save(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)

# ── Main ──────────────────────────────────────────────────────────────────────

def run_one(cfg, client, test_df, val_df, model, variant, category):
    """Run all (question, run) pairs for one (model, variant, category) triple."""
    path = output_path(cfg["output_dir"], model, variant, category)
    results, done = load_existing(path)

    cat_df = test_df[test_df["category"] == category]
    if cfg["max_questions"] is not None:
        cat_df = cat_df.head(cfg["max_questions"])

    few_shot = get_few_shot_rows(val_df, category)
    n_questions = len(cat_df)
    total = n_questions * cfg["k"]
    n_done = sum(
        1 for qid in cat_df["question_id"]
        for run_i in range(cfg["k"])
        if (qid, run_i) in done
    )
    tag = f"{model.split('/')[-1]} | {variant} | {category}"
    print(f"  start  {tag}  ({n_done}/{total} done)")

    # Outer loop over runs, inner loop over questions.
    # This spaces out identical prompts across passes, reducing the
    # risk of cache hits and ensuring each run lands in a different
    # inference batch — both increase observed non-determinism.
    failed = []
    for run_i in range(cfg["k"]):
        for _, row in cat_df.iterrows():
            row = row.to_dict()
            qid = row["question_id"]

            if (qid, run_i) in done:
                continue

            prompt = build_prompt(row, few_shot, variant)
            result = call_model(
                client, model, prompt,
                cfg["temperature"], cfg["max_tokens"],
            )
            if result is None:
                failed.append((qid, run_i))
            results.append({
                "question_id": qid,
                "run": run_i,
                "answer": row["answer"],
                "question": row["question"],
                #"options": row["options"],
                "prompt": prompt,
                "raw_response": result["content"] if result else None,
                "input_tokens": result["input_tokens"] if result else None,
                "output_tokens": result["output_tokens"] if result else None,
                "cost": result["cost"] if result else None,
                "latency_ms": result["latency_ms"] if result else None,
            })
            done.add((qid, run_i))
            save(path, results)
            delay = cfg.get("delay_seconds_by_model", {}).get(model, cfg["delay_seconds"])
            time.sleep(delay)

    failed_str = f"  {len(failed)} failed; try rerunning" if failed else ""
    print(f"  done   {tag}{failed_str}")


def run(cfg):
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Set the OPENROUTER_API_KEY environment variable")

    # OpenAI client is thread-safe; share one instance across threads.
    client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
    test_df, val_df = load_data(cfg["data_dir"])

    jobs = [
        (model, variant, category)
        for model in cfg["models"]
        for variant in cfg["prompt_variants"]
        for category in cfg["categories"]
    ]
    print(f"Submitting {len(jobs)} jobs across {cfg['max_workers']} workers\n")

    with ThreadPoolExecutor(max_workers=cfg["max_workers"]) as executor:
        futures = {
            executor.submit(run_one, cfg, client, test_df, val_df, model, variant, category): (model, variant, category)
            for model, variant, category in jobs
        }
        for future in as_completed(futures):
            model, variant, category = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"  ERROR  {model} | {variant} | {category}: {e}")


if __name__ == "__main__":
    run(CONFIG)
