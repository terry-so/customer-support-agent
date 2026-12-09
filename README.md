# Customer Support Agent

A multi-turn support assistant for a fictional furniture retailer. It answers policy questions with PDF citations, checks order status for the signed-in customer, and combines both when a question depends on an order and a policy.

## How it works

```mermaid
flowchart LR
    A[Customer asks a question] --> B[LangGraph assistant]
    B --> C[Search policy PDF]
    B --> D[Look up order]
    C --> B
    D --> B
    B --> E[Respond or ask for clarification]
```

The assistant chooses when to search the policy or look up an order. For an order lookup, it sends the order number, and the app checks whether the order belongs to the signed-in customer. If the order is missing or belongs to someone else, the lookup returns “unavailable” without revealing any order details.

Policy search gives the assistant relevant excerpts and page numbers, so you can check where its answer came from. The retailer, policies, orders, and customers are all fictional. [Agent](src/agent.py) · [Order lookup](src/orders.py) · [Policy retrieval](src/rag.py)

## Evaluation results

I ran GPT‑6 Luna through OpenRouter on [30 holdout cases covering 36 turns](evals/agent_holdout_cases.json), including order corrections, return deadlines, ownership checks, and questions the policy does not cover. A Python scorer checked tool calls and arguments. I also reviewed the replies manually and compared my verdicts with Gemini 4 Hydrogen on Vertex AI. [Saved run](evals/results/holdout_results.json)

- **Tool use:** 35/36 turns and 29/30 cases passed under the original expectations. After reviewing the box-only return question, I made order lookup optional for that case. Rescoring the same traces under the revised expectations gave 36/36 turns and 30/30 cases.

![Manual answer pass rates: disposition 33/36, correctness 33/36, grounding 31/36, citations 15/18 applicable](evals/figures/manual-pass-rates.png)

- **Manual and AI judge agreement:** **136/144 verdicts matched (94%)**. This measures agreement between reviewers on this dataset. [Manual review](evals/results/holdout_results_manual_judgments.json) · [AI judgments](evals/results/holdout_results_judgments.json)

![Manual and Gemini agreement measured by Cohen’s kappa: disposition 0.478, correctness 0.625, grounding 0.721, citations 0.951](evals/figures/judge-agreement.png)

| Answer check | Exact agreement | Cohen’s κ |
|---|---:|---:|
| Disposition · chose the right response, such as answering or asking for an ID | 34/36 | 0.478 |
| Correctness · included the required facts and avoided prohibited claims | 33/36 | 0.625 |
| Grounding · supported claims with the available evidence | 34/36 | 0.721 |
| Citations · cited supporting policy passages when applicable | 35/36 | 0.951 |

The citation check treats “not applicable” as a separate verdict. The reviewers agreed on 18 of the 19 turns where either one considered citations applicable.

Regenerate both charts from the saved judgments with `python -m evals.plot_results` (requires `matplotlib`). [Chart style reference](https://github.com/Mapika/nice-figures)

## Try it locally

From the repository root, create the Python 3.12 environment and set `OPENROUTER_API_KEY` in your shell. The first run downloads the MiniLM embedding model for local policy search.

```powershell
conda env create -f environment.yml
conda activate customer-support-agent
$env:OPENROUTER_MODEL = "openai/gpt-6-luna"
python -m src.cli --customer-id customer-dana --as-of 2026-12-08 --chat --show-tools
```

Ask **“I ordered the chair in ABC-1020 online. Has your voluntary 90-day return window started while the chair is still on its way?”** The expected answer is that the window starts the day after receipt. `--show-tools` displays the lookup and policy evidence. Type `exit` to end the chat. [Example case](evals/agent_holdout_cases.json#L423)

## Check the evaluation

Run the tests and rescore the recorded tool traces locally.

```powershell
python -m pytest -q
python -m evals.score evals/results/holdout_results.json
```

For a new live run, use a separate output file to preserve the recorded results.

```powershell
python -m evals.run --split holdout --output evals/results/holdout_rerun.json
```

Open the [manual review form](evals/review_holdout.html) locally and load the results JSON to assess replies and export verdicts. The [AI judge](evals/judge.py) uses Google Application Default Credentials and a Google Cloud project with Vertex AI enabled. Each judged reply makes a paid request.

```powershell
$env:GOOGLE_CLOUD_PROJECT = "your-project-id"
python -m evals.judge evals/results/holdout_rerun.json
```
