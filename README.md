# Customer Support Agent

I drew this architecture diagram in Excalidraw to illustrate
the agent's control flow, data flow and evaluation pipeline.

[![Customer support agent architecture showing the LangGraph loop, policy search, order lookup and Inspect AI evaluation](overview.svg)](overview.svg)

I built a customer support assistant for a fictional furniture retailer to see how well it could handle questions that depend on both store policy and a customer's order history. I used LangGraph for the assistant and Inspect AI to evaluate its decisions.

One question that caught it out was “I bought ABC-1014 online. Is today still within the change-of-mind return period?” The assistant called both tools correctly and still gave the wrong answer. [See what happened](#where-the-assistant-went-wrong)

## How it works

```mermaid
flowchart LR
    A[Customer message] --> B[LangGraph assistant]
    B --> C[Search policy PDF]
    B --> D[Look up order]
    C --> B
    D --> B
    B --> E[Reply or ask for clarification]
```

The assistant can search the [policy PDF](data/policies/ABC-Furniture_Customer_Service_Policies.pdf), look up an order or do both. Policy search returns passages with page numbers so the customer can check the answer.

The model supplies the order number. The app supplies the signed-in customer's identity and checks ownership in Python. An unknown order and another customer's order both return “unavailable”. The lookup is read-only. All [orders](data/orders.json), customers and policies are fictional.

[Agent](src/agent.py) · [Order lookup](src/orders.py) · [Policy retrieval](src/rag.py)

## Try it locally

I used Python 3.12 and Inspect AI 0.3.298. Run these commands in PowerShell from the repository root.

```powershell
conda env create -f environment.yml
conda activate customer-support-agent
```

You can [replay the saved conversations](#replay-with-inspect-ai) without an API key. For live chat, set `OPENROUTER_API_KEY` in your shell. The first run downloads MiniLM for local policy search.

```powershell
$env:OPENROUTER_MODEL = "openai/gpt-6-luna"
python -m src.cli --customer-id customer-dana --as-of 2026-12-08 --chat --show-tools
```

Try asking “I ordered the chair in ABC-1020 online. Has your voluntary 90-day return window started while the chair is still on its way?” The window starts the day after receipt. With `--show-tools`, you can check the order status and see which policy passages the assistant used. Type `exit` to finish. [Example case](evals/agent_holdout_cases.json#L423)

## Evaluation results

I ran GPT‑6 Luna through OpenRouter on [30 holdout conversations](evals/agent_holdout_cases.json) covering 36 replies. I checked tool use in Python and reviewed each reply myself. I saved the [conversations and tool calls](evals/results/holdout_results.json) so I could compare different judges on exactly the same answers.

The first tool check passed 29 of 30 conversations. I reviewed the one failure and decided that [a question about returning a footstool without its original box](evals/agent_holdout_cases.json#L523) could be answered from policy alone. After I made the order lookup optional for that case, all 30 conversations passed. In my manual review, **33 of the 36 replies were factually correct**.

### Where the assistant went wrong

For order ABC-1014, the customer asked on 9 December about a media console delivered on 10 September. It was the last day of the voluntary 90-day return window. The order tool returned `within_window`.

The assistant applied the 14-day cancellation period instead, said the dates conflicted and referred the customer to support. It should have explained that the customer still had time to request a return, subject to the item's condition and proof of purchase. This case passed the tool checks and failed all four checks in my review.

[Expected answer](evals/agent_holdout_cases.json#L297) · [Tool calls and reply](evals/results/holdout_results.json#L573) · [My review](evals/results/holdout_results_manual_judgments.json#L206)

### How closely did the judges agree with me?

I asked each judge to assess four things in a single request per reply. Did the assistant respond appropriately? Were its facts correct? Could it support its claims with the evidence available at that point? Did it cite the right policy pages?

![Manual pass rates for the four checks across 36 replies](evals/figures/manual-pass-rates.png)

For the Inspect evaluation, GPT‑6 Luna graded its own saved replies through OpenRouter's Azure route. It agreed with me on **128 of 144 verdicts (88.9%)**. Grounding accounted for eight of the 16 disagreements. My earlier run with Gemini 4 Hydrogen on Vertex AI matched **136 of 144 verdicts (94.4%)**.

| Check | My pass count | Luna pass count | Luna agreement | Luna κ | Gemini agreement | Gemini κ |
|---|---:|---:|---:|---:|---:|---:|
| Response approach (disposition) | 33/36 | 35/36 | 34/36 | 0.478 | 34/36 | 0.478 |
| Factual correctness | 33/36 | 31/36 | 32/36 | 0.442 | 33/36 | 0.625 |
| Grounding | 31/36 | 27/36 | 28/36 | 0.304 | 34/36 | 0.721 |
| Citations | 15/18 | 16/18 | 34/36 | 0.901 | 35/36 | 0.951 |

Pass counts exclude replies marked “not applicable”. Agreement counts that as a separate verdict, so disagreements about whether a citation was needed still count. Cohen's κ adjusts for agreement expected by chance. With just 36 replies and few failures, a handful of disagreements can change κ substantially.

[My reviews](evals/results/holdout_results_manual_judgments.json) · [Luna comparison and disagreements](evals/results/holdout_azure_comparison.json) · [Gemini judgments](evals/results/holdout_results_judgments.json)

## Replay with Inspect AI

Each Inspect sample is one conversation. The [replay solver](evals/inspect_eval.py) matches the case ID to the saved replies and tool calls. The [tool scorer](evals/score.py) checks which tools ran, their arguments and whether they succeeded. Every turn has to pass for the conversation to pass.

```powershell
python -m inspect_ai eval evals/inspect_eval.py -T split=dev --model mockllm/model --log-dir logs
python -m inspect_ai eval evals/inspect_eval.py -T split=holdout --model mockllm/model --log-dir logs
python -m inspect_ai view --log-dir logs
```

The mock model is a placeholder. These commands read the saved runs locally. I got **4/5** on development and **30/30** on holdout. The accuracy shown here measures tool use.

In Inspect View, open the development run and select **dev-004 → Scoring**. When the customer asked “Did my order arrive?”, the assistant searched the policy before asking for the order ID. It correctly looked up ABC-1002 on the next turn, but the unnecessary first call cost it the case. [Expected behaviour](evals/agent_dev_cases.json#L114) · [Recorded calls](evals/results/dev_results.json#L211)

![Inspect View showing the unexpected policy search in dev-004](evals/figures/inspect-dev-004.png)

### Grade the saved replies with Azure

This step uses OpenRouter credits. Set `OPENROUTER_API_KEY` and run the following command to judge the 36 saved replies. A fresh run may produce different verdicts.

```powershell
python -m inspect_ai eval evals/inspect_eval.py --model mockllm/model -T split=holdout -T judge_model=openrouter/openai/gpt-6-luna --max-samples 4 --log-dir logs/azure
```

Once the run finishes, compare its verdicts with my reviews and open the log. These steps run locally.

```powershell
$log = Get-ChildItem logs/azure/*.eval | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -m evals.compare_judgments $log.FullName --output logs/azure/comparison.json
python -m inspect_ai view --log-dir logs/azure
```

Open the run and select **All scoring…** to see all five metrics. Tool accuracy counts conversations. The four answer-quality pass rates count applicable replies. The comparison report includes agreement, κ and the individual disagreements.

## Tests and other commands

```powershell
python -m pytest -q
python -m evals.score evals/results/holdout_results.json
```

To regenerate the manual review and Gemini charts from the saved verdicts, install Matplotlib and run the plotting script.

```powershell
python -m pip install matplotlib
python -m evals.plot_results
```

To collect fresh replies, run the agent with your OpenRouter key and save the results to a new file.

```powershell
python -m evals.run --split holdout --output evals/results/holdout_rerun.json
```

Open the [manual review form](evals/review_holdout.html) locally and load the new JSON file to review those replies. To run the [original Gemini judge](evals/judge.py), configure Google Application Default Credentials and a Google Cloud project with Vertex AI enabled. Each judged reply incurs a charge.

```powershell
$env:GOOGLE_CLOUD_PROJECT = "your-project-id"
python -m evals.judge evals/results/holdout_rerun.json
```
