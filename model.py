# 1. Imports
import json
import re
import time
import unicodedata

from collections import defaultdict, deque
from google.colab import userdata
from openai import OpenAI
from datasets import load_dataset
from datasets.utils.logging import disable_progress_bar

disable_progress_bar()


# 3. Initialize Gemini API

api_key = userdata.get("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in Colab Secrets.")

client = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=api_key,
)

MODEL = "gemini-3.5-flash-lite"


# 4. Load dataset

DATASET_NAME = "kalomaze/unscramble-mix-it2"

dataset = load_dataset(
    DATASET_NAME,
    split="train"
)


# 5. Prepare problems

PROBLEMS = []

for row in dataset:

    verification = row["verification_info"]

    if isinstance(verification, str):
        verification = json.loads(verification)

    PROBLEMS.append({
        "id": row["problem_id"],
        "task_type": row["task_type"],
        "prompt": row["prompt"],
        "scrambled": verification["scrambled"],
        "ground_truth": verification["ground_truth"],
        "difficulty": row["difficulty"],
    })

# print(f"Prepared {len(PROBLEMS)} problems.")


# 6. Rollout

def rollout(problem: dict, model: str = MODEL) -> str:

    system = (
        "You are an expert text-ordering assistant. "
        "Rearrange scrambled text blocks into their most logical "
        "and coherent order. "
        "The block numbers are FIXED position labels. "
        "Do not change the numbers. Move the content between positions. "
        "Do not delete, duplicate, invent, or rewrite blocks. "
        "Preserve the original block content. "
        "Follow all formatting instructions in the problem. "
        "Return only the final answer."
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": problem["prompt"]},
        ],
        temperature=0.0,
        max_tokens=2048,
    )

    return resp.choices[0].message.content or ""


# 7. Answer parser

def parse_blocks(text: str) -> list:

    text = re.sub(r"```[a-zA-Z0-9_-]*", "", text)
    text = text.replace("```", "")

    text = re.sub(
        r"</?unscrambled_text\s*>",
        "",
        text,
        flags=re.IGNORECASE
    )

    pattern = re.compile(
        r"^[ \t]*\*(\d+)\*[ \t]*:[ \t]*(.*?)(?=^[ \t]*\*\d+\*[ \t]*:|\Z)",
        re.MULTILINE | re.DOTALL
    )

    matches = pattern.findall(text)

    blocks = [
        (int(label), content.strip())
        for label, content in matches
        if content.strip()
    ]

    blocks.sort(key=lambda x: x[0])

    return blocks


# 8. Text normalization

def normalize(text: str) -> str:

    text = unicodedata.normalize("NFKC", text)

    return " ".join(text.split()).casefold()


# 9. Rubric / Verifier

def rubric(generated_text: str, problem: dict) -> dict:

    predicted = parse_blocks(generated_text)
    expected = parse_blocks(problem["ground_truth"])

    if not expected:
        raise ValueError(
            f"Invalid ground truth: {problem['id']}"
        )

    total_blocks = len(expected)

    expected_by_label = {
        label: normalize(content)
        for label, content in expected
    }

    predicted_by_label = {}

    for label, content in predicted:
        if label not in predicted_by_label:
            predicted_by_label[label] = normalize(content)

    expected_labels = [
        label for label, _ in expected
    ]

    predicted_labels = [
        label for label, _ in predicted
    ]

    # Label validation

    labels_valid = (
        predicted_labels == expected_labels
    )

    # Position accuracy

    correct_positions = sum(
        1
        for label, content in expected_by_label.items()
        if predicted_by_label.get(label) == content
    )

    position_accuracy = (
        correct_positions / total_blocks
    )

    # Exact match

    exact_match = (
        labels_valid
        and correct_positions == total_blocks
        and len(predicted) == total_blocks
    )

    # Coverage and precision

    expected_positions = defaultdict(deque)

    for index, (_, content) in enumerate(expected):
        expected_positions[normalize(content)].append(index)

    predicted_indices = []

    for _, content in predicted:

        normalized = normalize(content)

        if expected_positions[normalized]:
            predicted_indices.append(
                expected_positions[normalized].popleft()
            )

    coverage = (
        len(predicted_indices) / total_blocks
    )

    precision = (
        len(predicted_indices) / len(predicted)
        if predicted else 0.0
    )

    # Pairwise accuracy

    correct_pairs = 0
    total_pairs = 0

    for i in range(len(predicted_indices)):

        for j in range(i + 1, len(predicted_indices)):

            total_pairs += 1

            if predicted_indices[i] < predicted_indices[j]:
                correct_pairs += 1

    if total_pairs:
        pairwise_accuracy = correct_pairs / total_pairs

    elif len(predicted_indices) == 1:
        pairwise_accuracy = 1.0

    else:
        pairwise_accuracy = 0.0

    # Reward calculation

    reward = (
        0.60 * position_accuracy
        + 0.21 * coverage
        + 0.14 * precision
        + 0.05 * pairwise_accuracy
    )

    return {
        "reward": reward,
        "exact_match": exact_match,
        "position_accuracy": position_accuracy,
        "coverage": coverage,
        "precision": precision,
        "pairwise_accuracy": pairwise_accuracy,
        "labels_valid": labels_valid,
    }


# 10. Evaluate

def evaluate(
    problems: list,
    model: str = MODEL,
    limit: int | None = 100,
    delay_seconds: float = 1.0,
) -> dict:

    selected_problems = (
        problems if limit is None
        else problems[:limit]
    )

    if not selected_problems:
        raise ValueError("No problems selected.")

    scores = []
    transcripts = []

    for index, problem in enumerate(selected_problems):

        try:

            answer = rollout(
                problem,
                model=model
            )

            score = rubric(
                answer,
                problem
            )

            scores.append(score)

            error = None

        except Exception as e:

            answer = ""
            score = {}

            error = f"{type(e).__name__}: {e}"

            # print(f"ERROR: {problem['id']} - {error}")

        transcripts.append({
            "problem_id": problem["id"],
            "generated_answer": answer,
            **score,
            "error": error,
        })

        # print(
        #     f"[{index + 1}/{len(selected_problems)}] "
        #     f"Reward: {score.get('reward', 0):.3f}"
        # )

        if index < len(selected_problems) - 1:
            time.sleep(delay_seconds)

    if not scores:
        raise RuntimeError(
            "No successful evaluations. Check API connection and model."
        )

    successful = len(scores)

    return {
        "mean_reward": sum(
            s["reward"] for s in scores
        ) / successful,

        "exact_match_rate": sum(
            s["exact_match"] for s in scores
        ) / successful,

        "mean_position_accuracy": sum(
            s["position_accuracy"] for s in scores
        ) / successful,

        "successful_evaluations": successful,

        "failed_evaluations": len(transcripts) - successful,

        "transcripts": transcripts,
    }


# 11. Run Scramble environment

EVALUATION_LIMIT = 100

result = evaluate(
    PROBLEMS,
    model=MODEL,
    limit=EVALUATION_LIMIT,
    delay_seconds=1.0
)


# 12. Evaluation results

print("\n===== SCRAMBLE EVALUATION RESULTS =====")

print(f"Total Evaluated: {EVALUATION_LIMIT}")

print(f"Mean Reward: {result['mean_reward']:.2%}")

print(f"Exact Match Rate: {result['exact_match_rate']:.2%}")

print(
    f"Mean Position Accuracy: "
    f"{result['mean_position_accuracy']:.2%}"
)

print(
    f"Successful Evaluations: "
    f"{result['successful_evaluations']}"
)

print(
    f"Failed Evaluations: "
    f"{result['failed_evaluations']}"
)


# 13. Transcript inspection (disabled)

# for transcript in result["transcripts"]:
#
#     print("\nProblem:", transcript["problem_id"])
#     print("Generated Answer:", transcript["generated_answer"])
#     print("Reward:", transcript.get("reward"))
#     print("Exact Match:", transcript.get("exact_match"))
#     print("Position Accuracy:", transcript.get("position_accuracy"))
#     print("Coverage:", transcript.get("coverage"))
#     print("Precision:", transcript.get("precision"))
#     print("Pairwise Accuracy:", transcript.get("pairwise_accuracy"))