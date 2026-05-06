"""
Run Gemma 4 as LLM judge on MMLU-Pro calibration and test sets.

For each (split, judged_model, question, run) tuple, calls the judge and saves the result.
Re-running is safe: already-completed entries are skipped.

Usage:
    export OPENROUTER_API_KEY=sk-or-...
    uv run python run_judge.py
"""

import json
import os
import time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from pathlib import Path


# ── Config ────────────────────────────────────────────────────────────────────

SUBJECT = "engineering"
MODEL = "google/gemma-4-31b-it"  #"mistralai/mistral-large-2512"  #
K_CALIBRATION = 1 if MODEL == "google/gemma-4-31b-it" else 5  # judge runs per calibration question
K_TEST = 1 if MODEL == "google/gemma-4-31b-it" else 5         # judge runs per test question

CONFIG = {
    "judge_model": MODEL, #"google/gemma-4-31b-it", #"mistralai/mistral-large-2512", #"mistralai/mistral-medium-3.1", #"google/gemma-4-26b-a4b-it",  #
    "subject": SUBJECT,
    "calibration_path": Path(f"../data/judge_calibration_{SUBJECT}.csv"),
    "test_path": Path(f"../data/judge_test_{SUBJECT}.csv"),
    "data_dir": Path(__file__).parent.parent / "data",
    "output_dir": Path(__file__).parent.parent / "data" / f"judge_outputs_{SUBJECT}",
    "k_calibration": K_CALIBRATION,
    "k_test": K_TEST,
    "temperature": 0.0,
    "max_tokens": 16384,
    "delay_seconds": 0.5,
    "max_workers": 4,
    "max_questions": None,       # set to None to run all questions
    "include_options": False,    # if False, omit answer choices from the prompt
    "include_reasoning": True,  # if False, ask for prediction only (no judge reasoning step)
}

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CHOICE_MAP = "ABCDEFGHIJ"

print(f"       SUBJECT: {SUBJECT}")
print(f"         JUDGE: {CONFIG['judge_model']}")
print(f"        K_TEST: {K_TEST}")
print(f" K_CALIBRATION: {K_CALIBRATION}")
print()

# ── Prompt ────────────────────────────────────────────────────────────────────

def get_system_prompt(include_options, include_reasoning):
    if include_options:
        sees = "the question, the answer choices, and the student's complete reasoning"
    else:
        sees = "the question and the student's complete reasoning"
    intro = (
        "You are evaluating a student's reasoning on a multiple-choice question. "
        f"You will see {sees}, but NOT their final answer. "
        "Assess whether the student's reasoning directly implies the correct answer. "
    )
    if include_reasoning:
        return intro + (
            "First give your own reasoning for the problem in 'reasoning', then give your assessment of the student's reasoning: "
            "\"Yes\" if the student's reasoning is accurate and sufficient to arrive at the correct answer, "
            "\"No\" if it is not."
        )
    else:
        return intro + (
            "Give your prediction: "
            "\"Yes\" if the student's reasoning is accurate and sufficient to arrive at the correct answer, "
            "\"No\" if it is not."
        )


def format_options(options):
    out = ""
    for i, opt in enumerate(options):
        if opt != "N/A":
            out += f"{CHOICE_MAP[i]}. {opt}\n"
    return out


def build_prompt(question, options, reasoning, include_options=True):
    if include_options:
        return (
            f"Question: {question}\n\n"
            f"Options:\n{format_options(options)}\n"
            f"Student's reasoning:\n{reasoning}"
        )
    else:
        return (
            f"Question: {question}\n\n"
            f"Student's reasoning:\n{reasoning}"
        )


# ── Structured output schema ──────────────────────────────────────────────────

RESPONSE_FORMAT_WITH_REASONING = {
    "type": "json_schema",
    "json_schema": {
        "name": "JudgeOutput",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "reasoning": {"type": "string"},
                "prediction": {"type": "string", "enum": ["Yes", "No"]},
            },
            "required": ["reasoning", "prediction"],
            "additionalProperties": False,
        },
    },
}

RESPONSE_FORMAT_NO_REASONING = {
    "type": "json_schema",
    "json_schema": {
        "name": "JudgeOutput",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "prediction": {"type": "string", "enum": ["Yes", "No"]},
            },
            "required": ["prediction"],
            "additionalProperties": False,
        },
    },
}

# ── Data ──────────────────────────────────────────────────────────────────────

def load_mmlu_questions(data_dir, subject):
    """Load question text and options from the MMLU-Pro test parquet, indexed by question_id."""
    test_df = pd.read_parquet(next(Path(data_dir).glob("*test*.parquet")))
    return (
        test_df[test_df["category"] == subject][["question_id", "question", "options"]]
        .set_index("question_id")
    )

# ── API ───────────────────────────────────────────────────────────────────────

def call_judge(client, model, system_prompt, user_prompt, temperature, max_tokens, response_format, retries=3):
    for attempt in range(retries):
        try:
            t0 = time.time()
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
            latency_ms = round((time.time() - t0) * 1000)
            content = response.choices[0].message.content
            parsed = json.loads(content)
            usage = response.usage
            cost = getattr(usage, "model_extra", {}).get("cost") if usage else None
            return {
                "reasoning": parsed.get("reasoning"),
                "prediction": parsed.get("prediction"),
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

def output_path(cfg, split_name, model_name):
    judge_slug = cfg["judge_model"].replace("/", "__").replace(":", "_").replace(".", "-")
    opts = "with_options" if cfg.get("include_options", True) else "no_options"
    rsn = "with_reasoning" if cfg.get("include_reasoning", True) else "no_reasoning"
    return Path(cfg["output_dir"]) / f"{judge_slug}__{split_name}__{model_name}__{opts}__{rsn}.json"


def load_existing(path):
    if path.exists():
        with open(path) as f:
            results = json.load(f)
        results = [r for r in results if r["prediction"] is not None]
        done = {(r["question_id"], r["run"]) for r in results}
        return results, done
    return [], set()


def save(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)

# ── Main ──────────────────────────────────────────────────────────────────────

def run_one(cfg, client, mmlu_questions, split_df, split_name, model_name, k):
    """Run the judge on all (question, run) pairs for one (split, model) combination."""
    path = output_path(cfg, split_name, model_name)
    results, done = load_existing(path)

    response_col = f"cleaned_response_{model_name}"
    model_pred_col = f"prediction_{model_name}"

    total = len(split_df) * k
    n_done = sum(
        1 for qid in split_df.question_id
        for run_i in range(k)
        if (qid, run_i) in done
    )
    tag = f"{split_name} | {model_name}"
    print(f"  start  {tag}  ({n_done}/{total} done)")

    if cfg.get("max_questions") is not None:
        split_df = split_df.head(cfg["max_questions"])

    failed = []
    for run_i in range(k):
        for _, row in split_df.iterrows():
            qid = row["question_id"]
            if (qid, run_i) in done:
                continue

            if qid not in mmlu_questions.index:
                print(f"  WARNING: question_id {qid} not in MMLU data, skipping")
                continue

            q = mmlu_questions.loc[qid]
            include_options = cfg.get("include_options", True)
            include_reasoning = cfg.get("include_reasoning", True)
            system_prompt = get_system_prompt(include_options, include_reasoning)
            user_prompt = build_prompt(q["question"], q["options"], row[response_col], include_options)
            response_format = RESPONSE_FORMAT_WITH_REASONING if include_reasoning else RESPONSE_FORMAT_NO_REASONING
            result = call_judge(
                client, cfg["judge_model"],
                system_prompt, user_prompt,
                cfg["temperature"], cfg["max_tokens"],
                response_format,
            )

            if result is None:
                failed.append((qid, run_i))

            results.append({
                "question_id": qid,
                "run": run_i,
                "correct_answer": row["answer"],
                "model_prediction": row[model_pred_col],
                "is_correct": row["answer"] == row[model_pred_col],  # ground truth label
                "judge_reasoning": result["reasoning"] if result else None,
                "prediction": result["prediction"] if result else None,
                "input_tokens": result["input_tokens"] if result else None,
                "output_tokens": result["output_tokens"] if result else None,
                "cost": result["cost"] if result else None,
                "latency_ms": result["latency_ms"] if result else None,
            })
            done.add((qid, run_i))
            save(path, results)
            time.sleep(cfg["delay_seconds"])

    failed_str = f"  {len(failed)} failed; try rerunning" if failed else ""
    print(f"  done   {tag}{failed_str}")


def dry_run(cfg):
    """Construct and print a single prompt, then exit."""
    mmlu_questions = load_mmlu_questions(cfg["data_dir"], cfg["subject"])
    calibration = pd.read_csv(cfg["calibration_path"])
    row = calibration.iloc[0]
    qid = row["question_id"]
    q = mmlu_questions.loc[qid]
    include_options = cfg.get("include_options", True)
    include_reasoning = cfg.get("include_reasoning", True)
    system_prompt = get_system_prompt(include_options, include_reasoning)
    user_prompt = build_prompt(q["question"], q["options"], row["cleaned_response_qwen"], include_options)
    print("=" * 72)
    print("SYSTEM PROMPT:")
    print("=" * 72)
    print(system_prompt)
    print()
    print("=" * 72)
    print("USER PROMPT:")
    print("=" * 72)
    print(user_prompt)
    print()
    print("=" * 72)
    print(f"question_id: {qid}")
    print(f"correct_answer: {row['answer']}")
    print(f"model_prediction: {row['prediction_qwen']}")
    print(f"is_correct: {row['answer'] == row['prediction_qwen']}")


def run(cfg):
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Set the OPENROUTER_API_KEY environment variable")

    client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
    mmlu_questions = load_mmlu_questions(cfg["data_dir"], cfg["subject"])

    calibration = pd.read_csv(cfg["calibration_path"])
    test = pd.read_csv(cfg["test_path"])

    jobs = [
        (calibration, "calibration", "qwen",  cfg["k_calibration"]),
        (calibration, "calibration", "gemma", cfg["k_calibration"]),
        (test,        "test",        "qwen",  cfg["k_test"]),
        (test,        "test",        "gemma", cfg["k_test"]),
    ]
    print(f"Submitting {len(jobs)} jobs across {cfg['max_workers']} workers\n")

    with ThreadPoolExecutor(max_workers=cfg["max_workers"]) as executor:
        futures = {
            executor.submit(run_one, cfg, client, mmlu_questions, df, split, model, k): (split, model)
            for df, split, model, k in jobs
        }
        for future in as_completed(futures):
            split, model = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"  ERROR  {split} | {model}: {e}")


if __name__ == "__main__":
    import sys
    if "--dry-run" in sys.argv:
        dry_run(CONFIG)
    else:
        run(CONFIG)
