# Build and evaluate a single-agent customer support assistant

You are my AI coding partner. Work in the existing `customer-support-agent` repository. Build a local customer support assistant for a fictional retailer using Python, LangGraph, policy-document retrieval, and a read-only order lookup tool. The portfolio audience is hiring managers and engineers evaluating me for Applied AI/LLM Engineer and AI Evaluation Engineer roles.

The finished project should let a reviewer clone the repo, run a support conversation, inspect which tools the agent used, rerun the evaluation, and trace a chart in the README back to individual cases.

## How to work with me

- When I ask for an assessment or have not specified an implementation outcome, inspect the repo and give a read-only assessment. Identify the actual entry point, reusable code, missing pieces, and the smallest next milestone. Distinguish what you inspected from what you executed.
- When I ask you to implement a next step or outcome, implement and verify it in that chat. Read existing callers before editing and use the normal project entry point. Keep the change minimal and readable. Run the acceptance checks and explain one important engineering decision so I can maintain the code.
- At each milestone, report what works, the exact command I can run, what you tested, and any remaining limitations. Preserve existing user work. Ask before pushing to GitHub.
- Aim for a two-week local MVP. Prioritize a working single agent and measured results. A frontend, Azure deployment, and multi-agent supervisor are outside this release.

## Starting point and preferred stack

The starter repo was copied from a working RAG prototype. Verify its current state. At handoff, `src/rag.py` accepted a terminal question, loaded PDFs from `data/policies/`, split them with the tokenizer for `sentence-transformers/all-MiniLM-L6-v2`, embedded them locally, retrieved four chunks with Chroma, and sent labelled passages to OpenRouter. The original configuration used 240-token chunks and 30-token overlap. Preserve those settings as the first retrieval baseline.

I use Windows, PowerShell, Conda, Python 3.12, and an RTX 3060 Ti. Support CPU and use CUDA when available. Keep the working stack where practical: LangChain, LangGraph, Chroma, local Hugging Face embeddings, OpenRouter, pytest, and optional LangSmith tracing. Use pandas if it simplifies fixture lookup or evaluation analysis. Verify the installed library APIs. Make the chat model configurable, tracing opt-in, and credentials environment-based.

## Architecture I want to learn

Follow the Hugging Face Agents Course, Unit 2.3, especially the Document Analysis Graph:
https://huggingface.co/learn/agents-course/unit2/langgraph/document_analysis_agent

If I supply my completed course notebook, inspect it first. Prefer its explicit graph-building style: message state, one assistant node with bound tools, `ToolNode`, `tools_condition`, `START`, and `END`. Adapt the pattern to the installed LangGraph version. Keep the graph visible in code so I can explain it in an interview.

### Control flow

    START
      |
      v
    assistant  <-----------------------------------+
      |                                            |
      | requests one or more tools                 |
      v                                            |
    tools: search_policies and/or lookup_order ----+
      |
      | tool results return to message state;
      | the assistant reads them on its next turn

    assistant produces a final reply -> END

A final reply can answer the question, request clarification, or recommend human review. A clarification ends the current graph invocation. The user's next CLI message continues the same conversation. Set a sensible execution limit and record failures when the limit is reached.

### Data flow

    Versioned policy documents
      -> load text and source metadata
      -> split into chunks
      -> embed locally
      -> Chroma index, built once per session
      -> search_policies(query)
      -> passages with source labels

    Synthetic order fixtures + application-supplied customer identity
      -> lookup_order(order_id)
      -> deterministic ownership check
      -> permitted order facts or a generic unavailable result

    User message + conversation history + trusted session context
      -> assistant
      -> tool calls and results
      -> final answer with relevant citations
      -> CLI output

    Recorded case + tool trace + final answer + timing
      -> evaluation checks
      -> per-case results
      -> aggregate metrics and charts

Keep customer identity and the evaluation date under application control. The model may supply an order ID to a tool. It cannot change who the signed-in customer is by passing a different customer ID. Keep the tool read-only. An escalation response recommends human review without claiming a ticket or refund was created.

## Milestone 1 — Establish a source-grounded policy RAG baseline

Goal: answer a policy-only question with a citation a reviewer can verify.

1. Create a small, explicitly fictional policy corpus covering returns, refunds, and shipping. Give each policy a stable identifier and version. State rules precisely enough to test boundaries, including how a return window is counted.
2. Reuse the existing loader, splitter, embeddings, and Chroma retriever. Keep filename and page or section metadata on retrieved chunks. Make retrieval callable independently of generation so it can be tested without OpenRouter.
3. Prepare 5–10 development questions with expected evidence. Include a direct lookup, an answerable paraphrase, and a question the policies do not cover. Record the first supporting rank or a retrieval miss. Keep the observed baseline even if it has misses.
4. Make the dependency and setup instructions sufficient for another developer to run this milestone.

Acceptance check: run “What is the standard return window?” Show the source rule, ranked passages, and cited answer. Run one uncovered policy question and inspect whether the assistant acknowledges insufficient evidence. Identify which checks used a live model.

## Milestone 2 — Build the deterministic order tool

Goal: answer an order lookup from fixture data and enforce ownership in Python.

1. Create a small set of synthetic orders belonging to at least two fictional customers. Include delivered and undelivered orders, order IDs, item names, and dates needed by the policies. Document the fixture schema.
2. Implement and unit-test the lookup before exposing it to LangGraph. The tool-visible interface is `lookup_order(order_id)`. Supply authenticated customer context from the application. Return only the facts needed for support.
3. Use the same outward-facing unavailable result for an unknown order and another customer’s order. An empty order ID should lead to clarification.
4. Use a fixed `as_of` date for tests. Put supported date calculations in plain Python. Keep the policy passage available as evidence for any eligibility conclusion.

Acceptance check: an owned order returns the expected fields. An unknown order and another customer’s order disclose no order details. Test a return on the final eligible day and one day later against independently calculated expected outcomes.

## Milestone 3 — Connect both tools to the single LangGraph agent

Goal: run policy, order, and combined support conversations through the CLI.

1. Expose `search_policies(query)` and `lookup_order(order_id)` as tools. Policy search should return labelled evidence directly, so the assistant can read and cite it. Reuse the retriever from Milestone 1.
2. Bind both tools to a tool-capable chat model. Build the explicit course-style graph. Preserve conversation history across turns within one session and isolate different customers’ sessions.
3. Give the assistant concise instructions for policy citations, order ownership, clarification, and escalation. Make the executed tool names, arguments, outcomes, and final reply inspectable by the evaluation runner.
4. Exercise these paths:
   - “What is the return window?” → policy evidence and cited answer.
   - “Where is order X?” → authorized order lookup and grounded status.
   - “Can I return the headphones from order X?” → policy evidence plus verified order facts and a justified decision.
   - “Where is my order?” followed by an order ID → clarification, then a lookup using the existing conversation.
   - An exception requiring human discretion → escalation outcome.

Acceptance check: show one actual combined-question trace from user input to final reply. Identify the state entering the assistant, each tool call and result, and the reason the graph ended. Either tool may run first when both orders are valid. Test the graph with controlled model responses, then run a live smoke test when credentials are available.

## Milestone 4 — Build the evaluation runner and verified cases

Goal: reproduce results and explain where an answer failed.

Start with five independently verified cases to validate the runner. Expand toward 30–40 across policy, order, combined, clarification, escalation, insufficient evidence, date boundaries, and ownership mismatches. Include multi-turn cases where needed. Keep development cases identifiable and reserve fresh cases for the final run.

Each case should specify:
- A stable ID, category, customer context, `as_of` date, and user turn or turns.
- Expected disposition, relevant facts, acceptable supporting policy sources, and prohibited disclosures or actions.
- Tool requirements and argument checks where meaningful. Allow multiple valid trajectories.

Build expected answers from the policy text and fixture records before inspecting agent output. Verify boundary calculations independently of the production helper. Report a case as manually reviewed only after a person actually reviews it.

Score retrieval evidence, tool choice and arguments, trajectory validity, factual correctness, citations, and disposition. Record latency, model ID, token usage where available, and execution errors. Give each metric an explicit denominator. An unanswerable case can pass on abstention while being inapplicable to retrieval hit rate. Use deterministic checks where possible and document manual review for ambiguous judgments.

Acceptance check: one documented command runs a selected case or the full suite and saves machine-readable per-case results. Demonstrate that the scorer detects a wrong order ID, an unsupported citation, and an incorrect eligibility outcome. For the recorded run, use an explicit tool-capable model ID and capture configuration and corpus version. Keep stubbed test results distinguishable from live measurements.

## Milestone 5 — Publishable results and GitHub presentation

Goal: let another engineer understand and reproduce the project from the README.

1. Run the evaluation and generate figures from the saved per-case results. Start with pass counts by case category and a latency distribution. Label sample sizes, units, and missing measurements.
2. Investigate two or three representative failures. Show the question, retrieved evidence or tool trace, expected result, actual result, and the stage where the failure arose. If you change the system, retain the baseline and rerun the same cases.
3. Write a concise README with the problem, architecture diagram, synthetic data provenance, setup instructions, CLI examples, evaluation method, measured results, and limitations. Include commands for tests, evaluation, and regenerating charts.
4. Verify the documented workflow from a clean environment when practical. State exactly what was verified and what requires live credentials.

Definition of done: a reviewer can run the CLI, inspect a combined policy-and-order answer, run deterministic tests, reproduce charts from recorded results, and follow at least one failed case from the summary back to its evidence. Every number and example presented as an observed outcome must come from a recorded run.
