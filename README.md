# Scramble RL Environment

**A from-scratch, verifiable environment for testing how well an LLM can put scrambled text back in order.**

No Verifiers, no RL libraries: the dataset loading, rollout, parsing, verification and reward logic are all custom Python. The long-term goal is to use it for Reinforcement Learning with Verifiable Rewards (RLVR).

> **Status: early development (V1).** The evaluation pipeline works. There is no RL training loop or policy optimization yet.

## The Task

The model receives text blocks in scrambled order and must reconstruct the correct sequence, keeping the content intact and following the required output format.

A simplified illustration (not a real dataset sample or the exact prompt format):

```text
Input                               Expected order
[A] Finally, serve it warm.         1. C
[B] Next, bake for 30 minutes.      2. B
[C] First, mix the ingredients.     3. A
```

Tasks come from [`kalomaze/unscramble-mix-it2`](https://huggingface.co/datasets/kalomaze/unscramble-mix-it2). Because each has a ground-truth order, responses can be scored automatically.

## How It Works

```mermaid
flowchart LR
    A[Dataset loader] --> B[Problem builder]
    B --> C[Rollout<br/>Gemini API]
    C --> D[Answer parser]
    D --> E[Normalization]
    E --> F[Verifier]
    F --> G[Reward]
    G --> H[Metrics and transcripts]
```

## Scoring

### Metrics

| Metric | Question it answers |
|---|---|
| Position accuracy | How many blocks are in the correct position? |
| Coverage | How much of the expected content was recovered? |
| Precision | How much of the generated content belongs to the expected content? |
| Pairwise accuracy | Do pairs of recovered blocks keep their correct relative order? |
| Exact match | Does the whole sequence match the ground truth? |
| Label validation | Are the expected position labels present and in order? |

### Reward

The reward is a weighted sum between 0 and 1. Two weightings have been defined:
```text
reward = w_position * position_accuracy
       + w_coverage * coverage
       + w_precision * precision
       + w_pairwise * pairwise_accuracy
```

## Quick Start

**Requirements:** Python 3.10+ and a Google Gemini API key.

```bash
git clone <YOUR_REPOSITORY_URL>
cd RL-Env

python -m venv venv
source venv/bin/activate        # Windows PowerShell: .\venv\Scripts\Activate.ps1

pip install -U datasets openai python-dotenv
```

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

Then run:

```bash
python main.py
```

This loads the dataset, runs rollouts, calculates rewards and prints the evaluation results and transcripts.

> Keep your API key out of version control: add `.env`, `venv/`, `__pycache__/` and `*.pyc` to `.gitignore`.
