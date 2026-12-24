# LATS-RCA

**Language Agent Tree Search for Root Cause Analysis.**

LATS-RCA is a production-grade implementation of [Language Agent Tree Search](https://arxiv.org/abs/2310.04406) (Zhou et al., 2023) specialised for incident diagnosis. It combines Monte Carlo Tree Search (UCT) with LLM self-reflection across explicit diagnostic dimensions, augments the reward with a self-consistency signal over tool-call strategies, and exposes a supervisor that escalates across modalities (logs ↔ metrics) only when a primary agent's confidence or completeness falls short.

The package is the reference implementation behind the paper of the same name, currently deployed across 300k+ sites at group.one.

## Table of contents

- [Artefacts at a glance](#artefacts-at-a-glance)
- [Installation](#installation)
- [Configuration](#configuration)
- [Quickstart](#quickstart)
  - [Single-agent LATS](#single-agent-lats)
  - [Multi-agent supervised RCA](#multi-agent-supervised-rca)
  - [CLI](#cli)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Development](#development)

## Artefacts at a glance

| Artefact | Module | Purpose |
| --- | --- | --- |
| `LanguageAgentTreeSearch` | `lats.core.search` | MCTS engine: candidate generation, batched reflection, UCT selection, tool execution. |
| `Reflection` | `lats.models.reflection` | Pydantic tool-call schema scoring a candidate on three dimensions (evidence quality, diagnostic completeness, internal consistency) plus `found_solution`. |
| `SearchNode` | `lats.models.node` | MCTS tree node with backpropagation, UCT value, trajectory reconstruction, and `get_best_solution`. |
| `select_leaf` / `should_continue` | `lats.core.policies` | Pure policy functions extracted from the search engine for testability. |
| `ActionSignature`, `compute_self_consistency`, `compute_combined_reward` | `lats.core.scoring` | Canonical tool-call signature, sibling-agreement self-consistency score, and α-weighted combined reward. |
| `LATSSubAgent` (+ `LogLATSAgent`, `MetricsLATSAgent`) | `lats.agents.subagents` | Modality-specialised LATS workers. Each augments the query with a modality prompt, runs LATS over its toolset, and emits a supervisor-safe summary. |
| `RCASupervisor` | `lats.orchestration.supervisor` | Coordinates the log/metrics agents with gated escalation, token-overlap + polarity-conflict correlation, and a consolidated final summary. |
| `LOG_TOOLS` | `lats.tools.logs` | `list_files`, `read_file`, `grep_file`, `search_directory` — filesystem-backed log retrieval. |
| `METRICS_TOOLS` | `lats.tools.metrics` | `load_metrics_csv`, `query_metrics`, `compare_metric_across_scenarios`, `search_metrics_by_threshold` — pandas-backed metrics queries over a CSV dataset. |
| `LATSConfig` / `HandoffThresholds` / `Settings` | `lats.models.config`, `lats.config.agent`, `lats.config.settings` | Frozen, validated configuration for the search engine, escalation thresholds, and runtime settings (env-driven). |
| `AgentRunResult` / `SupervisorResult` / `CorrelationLabel` | `lats.models.agent` | Immutable supervisor I/O contracts and the four-way correlation enum (`strong`, `weak`, `none`, `contradictory`). |
| CLI | `lats.cli.main` (`python -m lats`, `lats` console script) | Convenience entrypoint that wires settings into a `LATSConfig` and prints the resolved trajectory. |

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync                       # install runtime deps
uv sync --extra dev           # include test/type-check/lint tooling
```

Or with pip:

```bash
pip install -e ".[dev]"
```

## Configuration

Copy `.env.example` to `.env` and fill in credentials:

```bash
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o
TAVILY_API_KEY=tvly-...        # only required for the default web-search tool
LATS_N_CANDIDATES=5
LATS_MAX_DEPTH=5
LATS_EXPLORATION_WEIGHT=1.41   # sqrt(2)
```

`lats.config.settings.Settings` validates every value (model whitelist, key prefix checks, numeric ranges) on load.

## Quickstart

### Single-agent LATS

```python
from lats import LanguageAgentTreeSearch, LATSConfig

config = LATSConfig(model="gpt-4o", n_candidates=5, max_depth=5)
lats = LanguageAgentTreeSearch(config=config)

solution, trajectory = lats.run("Why is the checkout service returning 5xx?")
print(solution.reflection.score, "/10")
print(solution.reflection.reflections)
```

`solution` is a `SearchNode`; `solution.reflection` exposes per-dimension scores (`evidence_quality`, `diagnostic_completeness`, `internal_consistency`) and their normalised `[0, 1]` counterparts. `trajectory` is the full message history from root to the winning leaf.

### Multi-agent supervised RCA

```python
from lats import LATSConfig, RCASupervisor
from lats.agents import LogLATSAgent, MetricsLATSAgent

config = LATSConfig(model="gpt-4o", n_candidates=5, max_depth=4)

supervisor = RCASupervisor(
    log_agent=LogLATSAgent(config=config),
    metrics_agent=MetricsLATSAgent(config=config),
    confidence_threshold=0.7,
    completeness_threshold=0.6,
)

result = supervisor.run("Latency spike on the auth service at 14:22 UTC")
print(result.correlation)        # CorrelationLabel.STRONG_CORRELATION, ...
print(result.final_summary)
```

The supervisor always runs the log agent first; it only escalates to the metrics agent if the log agent's `confidence` or `completeness` falls below threshold (or it explicitly sets `escalate=True`). When both agents run, `_correlate` flags polarity conflicts (one side reports errors while the other reports nominal state) before falling back to token-overlap classification.

### CLI

```bash
# After installation
lats "Why is checkout failing?" --show-rollouts

# Or via module
python -m lats "Why is checkout failing?"
```

The CLI loads `Settings`, instantiates `LATSConfig`, prints the resolved score, reflection, and message preview, and exits with `0`/`1`/`2` depending on outcome.

## Architecture

```
                 ┌─────────────────────────────────────────────┐
                 │              RCASupervisor                  │
                 │   gated escalation · correlation · report   │
                 └───────────────┬────────────────┬────────────┘
                                 │                │
                  ┌──────────────▼─────┐   ┌──────▼──────────────┐
                  │   LogLATSAgent     │   │  MetricsLATSAgent   │
                  │ (LATS + LOG_TOOLS) │   │ (LATS + METRICS…)   │
                  └──────────┬─────────┘   └──────────┬──────────┘
                             │                        │
                             ▼                        ▼
                 ┌─────────────────────────────────────────────┐
                 │         LanguageAgentTreeSearch             │
                 │  ┌────────────────────────────────────────┐ │
                 │  │ select_leaf (UCT)  →  expand           │ │
                 │  │   ├─ generate N candidates             │ │
                 │  │   ├─ run tool calls (batched)          │ │
                 │  │   ├─ reflect (3 dims, batched)         │ │
                 │  │   ├─ self-consistency over signatures  │ │
                 │  │   └─ combined reward → backprop        │ │
                 │  │ should_continue? → expand | END        │ │
                 │  └────────────────────────────────────────┘ │
                 └─────────────────────────────────────────────┘
```

Key design notes:

- **Three-dimensional reflection.** Instead of a single score, the reflection LLM is bound to a Pydantic tool that rates the candidate on evidence quality, diagnostic completeness, and internal consistency. The overall score is the arithmetic mean.
- **Self-consistency reward.** `extract_candidate_signature` reduces each candidate to `(tool_name, frozenset(arg_keys))`. Sibling agreement on signatures is folded into the reward as `α · reflection + (1−α) · self_consistency`, with `α = consistency_weight` (default 0.7). Setting α=1.0 recovers vanilla reflection scoring.
- **Pure policy functions.** `select_leaf` and `should_continue` are side-effect-free and unit-tested in isolation from the LangGraph runtime.
- **Protocols for DI.** `RCAWorker`, `SearchRunner`, and `SearchSolution` are `typing.Protocol`s so subagents and search engines can be mocked or swapped without inheritance.
- **NewType domain types.** `Depth`, `VisitCount`, `Score`, `AgentConfidence`, `AgentCompleteness`, `EvidenceCount`, etc. keep semantically distinct integers/floats from being silently interchanged.
- **Frozen dataclasses.** `LATSConfig`, `HandoffThresholds`, `AgentRunResult`, `SupervisorResult`, and `ActionSignature` are all `frozen=True, slots=True`.

## Repository layout

```
src/lats/
├── core/              # search engine, policies, scoring (MCTS heart)
├── models/            # Pydantic + dataclass models (Reflection, SearchNode, Config, Agent IO)
├── agents/            # LATSSubAgent, LogLATSAgent, MetricsLATSAgent
├── orchestration/     # RCASupervisor
├── tools/             # log + metrics LangChain tools, Tool Protocol
├── config/            # Settings (pydantic-settings), thresholds, constants
├── exceptions/        # LATSError hierarchy
└── cli/               # python -m lats / lats console entrypoint

tests/
├── unit/              # config, node, policies, reflection, scoring, subagents,
│                      #   supervisor, types
└── integration/       # basic_flow (imports, init, end-to-end skip)
```

## Development

```bash
uv run pytest                          # full suite, coverage gate at 90%
uv run pytest tests/unit -q            # unit only
uv run mypy src/lats                   # strict typing
uv run ruff check src tests            # lint
uv run ruff format src tests           # format
```

Pre-commit hooks (`.pre-commit-config.yaml`) wrap ruff, mypy, and bandit. Test markers — `unit`, `integration`, `property`, `slow` — are defined in `pyproject.toml`; the `slow` end-to-end LATS run is skipped by default and requires real API keys.
