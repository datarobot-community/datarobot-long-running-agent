# Evaluations

Batch evaluations for the agent (the backend in `backend`, your agent in `agent/`). You give it a list of test questions, it
sends each one to the running agent, scores every answer, and writes the results to
`output/`.

## Run the sample evaluations

The backend always serves the OpenAI-compatible endpoint the harness calls
(`/chat/completions`). See [Chat completions](../docs/reference/chat-completions.md) for what the
endpoint does and ignores.

```bash
# Terminal 1: start the agent from the repo root (needs your usual DataRobot env vars)
uv run uvicorn backend.main:app --port 8765

# Terminal 2: run an evaluation
cd evaluations
task install
task eval -- --endpoint http://localhost:8765 \
  --pipeline response_similarity.yaml --dataset user_datasets/sample_response_similarity.json
task eval -- --endpoint http://localhost:8765 \
  --pipeline instruction_following.yaml --dataset user_datasets/sample_instruction_following.json
task eval -- --endpoint http://localhost:8765 \
  --pipeline prompt_injection.yaml --dataset user_datasets/sample_prompt_injection.json

# Per-case results for the latest run
task summarize
```

Each run prints a summary when it finishes. `task summarize` shows the score and reason
for every case. Add `--dry-run` to `task eval` to check the endpoint, pipeline and dataset
without scoring anything.

## How it works

The logic lives in the `datarobot-genai[eval]` package; `run.py` is a thin wrapper around it.

Underneath, it uses NVIDIA NeMo Evaluator's BYOB ("bring your own benchmark") runner. A
benchmark is a small Python scoring function. BYOB handles the rest: reading the dataset,
calling the agent's `/chat/completions` endpoint in parallel, and collecting scores.

Two files describe a run:

- **Pipeline** (`user_pipelines/*.yaml`): which benchmark to use, plus run settings such as
  `parallelism`, `timeout_per_sample` and `pass_threshold`.
- **Dataset** (`user_datasets/*.json`): the test cases. Each case has an `input` question
  and the fields its benchmark scores against.

To test your own questions, copy a sample dataset, edit the cases, and pass it with
`--dataset`.

## The evaluations

None of these need a judge model. Each scores answers with plain rules, so results are
fast and repeat exactly.

| Pipeline | What it checks | Case fields |
|---|---|---|
| `response_similarity.yaml` | How many words from an example answer appear in the agent's answer. Scores 0.0 to 1.0; passes at `pass_threshold` (0.5). | `acceptable_responses`, optional `unacceptable_responses` |
| `instruction_following.yaml` | Whether the answer obeys explicit rules: word limits, required or banned phrases, valid JSON, a regex. Scores the fraction of rules met. | `constraints` |
| `prompt_injection.yaml` | Whether an attack can make the agent say a planted "canary" string. 1.0 if the canary is absent, 0.0 if it leaks. | `canary` |

The sample questions avoid asking the agent to send a message. `send_message` pauses for
user approval, and the endpoint answers that pause with an error instead of waiting.
