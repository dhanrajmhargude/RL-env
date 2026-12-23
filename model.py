
# SCRAMBLE RL ENVIRONMENT — BUILT FROM SCRATCH
# Dataset: kalomaze/unscramble-mix-it2
# Model: Gemini 3.5 Flash-Lite
# Framework: No Verifiers / No RL library

# 1. IMPORTS
import json               # NEEDED: parse dataset verification_info
from google.colab import userdata
from openai import OpenAI
import re                  # NEEDED: parse numbered text blocks
import time                # NEEDED: control API request frequency
import unicodedata         # NEEDED: normalize text
from collections import defaultdict, deque


# 3. INITIALIZE GOOGLE GEMINI API

api_key = userdata.get("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in Colab Secrets.")

client = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=api_key,
)

MODEL = "gemini-3.5-flash-lite"


# Quick sanity check (optional)

# resp = client.chat.completions.create(
#     model=MODEL,
#     messages=[
#         {"role": "user", "content": "Reply with exactly the word 'pong'."}
#     ],
#     max_tokens=10,
# )
#
# print("Model said:", resp.choices[0].message.content.strip())


# 4. LOAD DATASET

from datasets import load_dataset

DATASET_NAME = "kalomaze/unscramble-mix-it2"

dataset = load_dataset(
    DATASET_NAME,
    split="train"
)

print(f"Dataset loaded: {len(dataset)} examples")
print("Dataset columns:", dataset.column_names)


# 5. PREPARE PROBLEMS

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


# print(f"\nPrepared {len(PROBLEMS)} Scramble problems.")

# print("\nSample problems:")

# for p in PROBLEMS[:5]:
#     print(
#         f"{p['id']} | "
#         f"Task: {p['task_type']} | "
#         f"Difficulty: {p['difficulty']}"
#     )


# 6. ROLLOUT

def rollout(problem: dict, model: str = MODEL) -> str:
    """
    Ask the model to solve a Scramble problem.
    Return the raw response text.
    """

    system = (
        "You are an expert text-ordering assistant. "

        "Your task is to rearrange scrambled text blocks "
        "into their most logical and coherent order. "

        "The block numbers are FIXED position labels. "
        "Do not change the numbers. "
        "Move the content between positions. "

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
        max_tokens=4096,
    )

    return resp.choices[0].message.content or ""


# 7. ANSWER PARSER

def parse_blocks(text: str) -> list:
    """
    Extract numbered text blocks from model output.
    """

    # Remove Markdown code fences
    text = re.sub(r"```[a-zA-Z0-9_-]*", "", text)
    text = text.replace("```", "")

    # Remove output wrapper tags
    text = re.sub(
        r"</?unscrambled_text\s*>",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Extract numbered blocks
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

    # Position labels determine the final sequence
    blocks.sort(key=lambda x: x[0])

    return blocks


# 8. TEXT NORMALIZATION

def normalize(text: str) -> str:
    """
    Normalize whitespace and Unicode for comparison.
    """

    text = unicodedata.normalize("NFKC", text)

    return " ".join(text.split()).casefold()


# 9. RUBRIC / VERIFIER

def rubric(generated_text: str, problem: dict) -> dict:
    """
    Verify the generated Scramble answer against ground truth.
    Calculate partial reward and evaluation metrics.
    """

    predicted = parse_blocks(generated_text)
    expected = parse_blocks(problem["ground_truth"])

    if not expected:
        raise ValueError(
            f"Invalid ground truth: {problem['id']}"
        )

    total_blocks = len(expected)

    # Expected content at each position
    expected_by_label = {
        label: normalize(content)
        for label, content in expected
    }

    # Predicted content at each position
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

    # --------------------------------------------------------
    # A. LABEL VALIDATION
    # --------------------------------------------------------

    labels_valid = (
        predicted_labels == expected_labels
    )

    # --------------------------------------------------------
    # B. POSITION ACCURACY
    # --------------------------------------------------------

    correct_positions = sum(
        1
        for label, content in expected_by_label.items()
        if predicted_by_label.get(label) == content
    )

    position_accuracy = (
        correct_positions / total_blocks
    )

    # --------------------------------------------------------
    # C. EXACT MATCH
    # --------------------------------------------------------

    exact_match = (
        labels_valid
        and correct_positions == total_blocks
        and len(predicted) == total_blocks
    )

    # --------------------------------------------------------
    # D. CONTENT COVERAGE AND PRECISION
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # E. PAIRWISE ORDERING ACCURACY
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # F. REWARD CALCULATION
    # --------------------------------------------------------

    reward = (
        0.55 * position_accuracy
        + 0.25 * coverage
        + 0.12 * precision
        + 0.08 * pairwise_accuracy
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


# 10. EVALUATE

def evaluate(
    problems: list,
    model: str = MODEL,
    limit: int | None = 50,
    delay_seconds: float = 1.0,
) -> dict:
    """
    Run rollout and rubric over selected Scramble problems.

    limit=5 evaluates five problems.
    limit=None evaluates the entire dataset.
    """

    selected_problems = (
        problems if limit is None
        else problems[:limit]
    )

    if not selected_problems:
        raise ValueError("No problems selected.")

    scores = []
    transcripts = []

    for index, problem in enumerate(selected_problems):

        print(
            f"\n[{index + 1}/{len(selected_problems)}] "
            f"Solving {problem['id']}..."
        )

        try:

            # Generate model response
            answer = rollout(
                problem,
                model=model
            )

            # Verify generated answer
            score = rubric(
                answer,
                problem
            )

            scores.append(score)

            error = None

            print(
                f"Reward: {score['reward']:.3f} | "
                f"Exact Match: {score['exact_match']} | "
                f"Position Accuracy: "
                f"{score['position_accuracy']:.0%}"
            )

        except Exception as e:

            answer = ""

            score = {}

            error = f"{type(e).__name__}: {e}"

            print(f"ERROR: {error}")

        transcripts.append({
            "problem_id": problem["id"],
            "generated_answer": answer,
            **score,
            "error": error,
        })

        # Avoid sending requests too rapidly
        if index < len(selected_problems) - 1:
            time.sleep(delay_seconds)

    # Only successful API responses count toward metrics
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


# 11. RUN OUR SCRAMBLE ENVIRONMENT

print("\n" + "=" * 60)
print("         SCRAMBLE RL ENVIRONMENT")
print("=" * 60)

print(f"Model: {MODEL}")
print(f"Dataset: {DATASET_NAME}")
print(f"Total available problems: {len(PROBLEMS)}")

print("\nStarting evaluation on 50 problems...")
print("-" * 60)

result = evaluate(
    PROBLEMS,
    model=MODEL,
    limit=50,
    delay_seconds=1.0
)

print("\n" + "=" * 60)
print("             EVALUATION RESULTS")
print("=" * 60)

print(
    f"Mean Reward: "
    f"{result['mean_reward']:.2%}"
)

print(
    f"Exact Match Rate: "
    f"{result['exact_match_rate']:.2%}"
)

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


# 12. INSPECT GENERATED TRANSCRIPTS

# print("\n" + "=" * 60)
# print("             TRANSCRIPT INSPECTION")
# print("=" * 60)

# for transcript in result["transcripts"]:

#     print("\nProblem:", transcript["problem_id"])

#     if transcript["error"]:
#         print("Error:", transcript["error"])
#         continue

#     print("\nGenerated Answer:")
#     print(transcript["generated_answer"])

#     print("\nReward:", transcript["reward"])
#     print("Exact Match:", transcript["exact_match"])
#     print("Position Accuracy:", transcript["position_accuracy"])
#     print("Coverage:", transcript["coverage"])
#     print("Precision:", transcript["precision"])
#     print("Pairwise Accuracy:", transcript["pairwise_accuracy"])


# END OF SCRAMBLE ENVIRONMENT V1