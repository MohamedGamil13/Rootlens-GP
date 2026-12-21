"""Runner wrapper to evaluate LATS-RCA (logs-only mode) on lats_eval_sample.csv.

Important notes:
- Uses the cheapest/fastest model configured in .env (defaults to `gpt-4o-mini`).
- Converts each case's `logs.parquet` + `inject_time.txt` into plain-text per-service
  log files in a working directory so LATS-RCA's filesystem `LOG_TOOLS` can inspect them.
- Patches the upstream `LanguageAgentTreeSearch` bug where passing `tool_node` clears
  `self.tools = []` (without editing any file inside `lats-rca-main/lats-rca-main/`).
- Supports resuming from an existing `lats_per_case.csv` and `--dry-run` (no LLM calls).
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
LATS_REPO_ROOT = REPO_ROOT / "lats-rca-main" / "lats-rca-main"
LATS_SRC = LATS_REPO_ROOT / "src"
ROOT_ENV = REPO_ROOT / ".env"

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_SAMPLE = EVAL_DIR / "lats_eval_sample.csv"
DEFAULT_OUTPUT = EVAL_DIR / "lats_per_case.csv"
DEFAULT_STAGING = EVAL_DIR / "_staged_logs"
DEFAULT_ID_MAP = EVAL_DIR / "id_mapping.csv"
DATA_DIR = REPO_ROOT / "data"
RATE_LIMIT_BACKOFF_SECS = [10, 20, 40, 60]

OUTPUT_COLUMNS = [
    "case_id",
    "system",
    "fault",
    "true_root",
    "pred_rank_list",
    "top1_pred",
    "llm_calls",
    "runtime_sec",
    "input_tokens",
    "output_tokens",
    "status",
    "error",
]

ERROR_RE = re.compile(
    r"(?:error|exception|fail|failed|timeout|timed out|refused|5\d\d|fatal|panic|oom|killed|unavailable|reset)",
    re.IGNORECASE,
)


def _load_env_file(env_path: Path) -> None:
    """Minimal .env loader (avoids failing if python-dotenv isn't installed in dry-run)."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def _read_inject_time(case_dir: Path) -> float | None:
    inject_file = case_dir / "inject_time.txt"
    if not inject_file.is_file():
        return None
    text = inject_file.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return None
    return float(text.splitlines()[0].strip())


def prepare_case_logs(
    case_id: str,
    anon_id: str,
    staging_root: Path,
    pre_sec: int = 60,
    post_sec: int = 360,
    max_lines_per_service: int = 200,
) -> tuple[Path, list[str]]:
    """Export a focused plain-text log window from logs.parquet for LATS LOG_TOOLS.

    Stages files strictly under `staging_root/<anon_id>/` and never writes the
    real `case_id` (which contains ground-truth root service and fault type) into
    `_overview.txt` or any filename seen by the LLM.
    """
    case_dir = DATA_DIR / case_id
    parquet_path = case_dir / "logs.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Missing logs.parquet for {case_id}: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    required = {"timestamp", "container_name", "message"}
    if not required.issubset(df.columns):
        raise ValueError(f"Unexpected columns in {parquet_path}: {list(df.columns)}")

    df["container_name"] = df["container_name"].astype(str)
    df["message"] = df["message"].astype(str)

    inject_ts = _read_inject_time(case_dir)
    if inject_ts is not None:
        win = df[(df["timestamp"] >= inject_ts - pre_sec) & (df["timestamp"] <= inject_ts + post_sec)].copy()
        if win.empty:
            win = df.copy()
    else:
        win = df.copy()

    out_dir = staging_root / anon_id
    out_dir.mkdir(parents=True, exist_ok=True)

    services = sorted(win["container_name"].unique().tolist())
    overview_lines = [
        f"incident_id: {anon_id}",
        f"inject_time: {inject_ts}",
        f"window_sec: [{-pre_sec}, +{post_sec}]",
        f"total_raw_rows: {len(df)}",
        f"window_rows: {len(win)}",
        f"services ({len(services)}):",
    ]

    for svc in services:
        svc_df = win[win["container_name"] == svc].sort_values("timestamp")
        is_err = svc_df["message"].str.contains(ERROR_RE, na=False)
        err_count = int(is_err.sum())
        n_total = len(svc_df)
        n_post = int((svc_df["timestamp"] >= inject_ts).sum()) if inject_ts is not None else n_total
        overview_lines.append(
            f"  - {svc}: window_lines={n_total}, post_inject_lines={n_post}, error_like_lines={err_count}"
        )

        # Prioritize error-like lines, then sample post-injection & pre-injection context
        err_df = svc_df[is_err]
        other_df = svc_df[~is_err]

        chosen_parts = []
        if len(err_df) >= max_lines_per_service:
            chosen_parts.append(err_df.head(max_lines_per_service))
        else:
            chosen_parts.append(err_df)
            remaining = max_lines_per_service - len(err_df)
            if remaining > 0 and not other_df.empty:
                step = max(1, len(other_df) // remaining)
                chosen_parts.append(other_df.iloc[::step].head(remaining))

        chosen = pd.concat(chosen_parts).sort_values("timestamp") if chosen_parts else svc_df.head(0)
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", svc)
        log_path = out_dir / f"{safe_name}.log"
        with log_path.open("w", encoding="utf-8", errors="ignore") as f:
            for row in chosen.itertuples(index=False):
                f.write(f"{row.timestamp} [{row.container_name}] {row.message}\n")

    (out_dir / "_overview.txt").write_text("\n".join(overview_lines) + "\n", encoding="utf-8")
    return out_dir, services


def _extract_ranked_services(text: str, valid_services: list[str]) -> list[str]:
    """Extract ordered root-cause service ranking from agent output."""
    valid_lower = {s.lower(): s for s in valid_services}
    ranked: list[str] = []

    # Primary: explicit RANKED_SERVICES: svc1|svc2|svc3
    match = re.search(r"RANKED_SERVICES\s*:\s*([^\n\r]+)", text, re.IGNORECASE)
    if match:
        raw_items = re.split(r"[|,;]", match.group(1))
        for item in raw_items:
            cleaned = item.strip().strip("`'\".[](){}* ").lower()
            if not cleaned:
                continue
            if cleaned in valid_lower and valid_lower[cleaned] not in ranked:
                ranked.append(valid_lower[cleaned])
            else:
                for low, orig in valid_lower.items():
                    if low in cleaned and orig not in ranked:
                        ranked.append(orig)
                        break

    if ranked:
        return ranked

    # Fallback: order of first mention among valid services (longest name first to avoid prefix collisions)
    mentions: list[tuple[int, str]] = []
    text_lower = text.lower()
    for svc in sorted(valid_services, key=len, reverse=True):
        pos = text_lower.find(svc.lower())
        if pos != -1:
            mentions.append((pos, svc))
    mentions.sort(key=lambda pair: pair[0])
    return [svc for _, svc in mentions]


def _load_completed_ids(output_csv: Path) -> set[str]:
    if not output_csv.is_file():
        return set()
    completed: set[str] = set()
    with output_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("case_id") and row.get("status") == "ok":
                completed.add(row["case_id"])
    return completed


def _append_row(output_csv: Path, row: dict[str, Any]) -> None:
    write_header = not output_csv.is_file() or output_csv.stat().st_size == 0
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})


def _run_lats_on_case(
    anon_id: str,
    log_dir: Path,
    services: list[str],
    model: str,
    api_key: str,
    n_candidates: int,
    max_depth: int,
) -> dict[str, Any]:
    """Run LATS-RCA logs-only agent on a single staged incident directory using Gemini."""
    if str(LATS_SRC) not in sys.path:
        sys.path.insert(0, str(LATS_SRC))

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import AIMessage
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langgraph.prebuilt import ToolNode

    from lats.core.search import LanguageAgentTreeSearch
    from lats.models.config import LATSConfig
    from lats.tools.logs import LOG_TOOLS

    class UsageTracker(BaseCallbackHandler):
        def __init__(self) -> None:
            self.llm_calls = 0
            self.input_tokens = 0
            self.output_tokens = 0

        def on_llm_end(self, response: Any, **kwargs: Any) -> None:
            self.llm_calls += 1
            llm_output = getattr(response, "llm_output", None) or {}
            token_usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
            in_tok = token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0
            out_tok = token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0

            if in_tok == 0 and out_tok == 0:
                for gen_list in getattr(response, "generations", []) or []:
                    for gen in gen_list:
                        msg = getattr(gen, "message", None)
                        meta = getattr(msg, "usage_metadata", None) or {}
                        in_tok += int(meta.get("input_tokens", 0) or 0)
                        out_tok += int(meta.get("output_tokens", 0) or 0)

            self.input_tokens += int(in_tok)
            self.output_tokens += int(out_tok)

    tracker = UsageTracker()

    def llm_factory(model_name: str) -> Any:
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            callbacks=[tracker],
        )

    config = LATSConfig(
        model=model,
        n_candidates=n_candidates,
        max_depth=max_depth,
        exploration_weight=float(os.environ.get("LATS_EXPLORATION_WEIGHT", "1.41")),
    )

    tool_node = ToolNode(tools=LOG_TOOLS)
    lats = LanguageAgentTreeSearch(
        config=config,
        llm_factory=llm_factory,
        tool_node=tool_node,
    )

    # Workaround 1: upstream bug in lats/core/search.py lines 91-92 where passing
    # tool_node sets self.tools = [] (leaving bind_tools with zero tools).
    lats.tools = LOG_TOOLS
    lats.initial_answer_chain = lats.prompt_template | lats.llm.bind_tools(
        tools=lats.tools
    ).with_config(run_name="GenerateInitialCandidate")

    # Workaround 2: Gemini does not reliably support OpenAI's `n > 1` parameter in
    # a single generate() call, so generate n_candidates sequentially in a loop.
    def _generate_candidates_loop(question: str, trajectory: list[Any]) -> list[AIMessage]:
        prompt_val = lats.prompt_template.invoke({"input": question, "messages": trajectory})
        bound_llm = lats.llm.bind_tools(tools=lats.tools)
        messages = prompt_val.to_messages()
        candidates: list[AIMessage] = []
        for _ in range(lats.config.n_candidates):
            msg = bound_llm.invoke(messages, config={"run_name": "GenerateCandidates"})
            if isinstance(msg, AIMessage):
                candidates.append(msg)
            else:
                candidates.append(AIMessage(content=str(getattr(msg, "content", msg))))
        return candidates

    lats._generate_candidates = _generate_candidates_loop  # type: ignore[method-assign]

    service_list_str = ", ".join(services)
    prompt = (
        f"You are a LOG-ONLY Root Cause Analysis (RCA) agent.\n"
        f"Investigate incident '{anon_id}' using the log files in directory:\n"
        f"  {log_dir}\n\n"
        f"Start by reading `_overview.txt`, then inspect the most suspicious `.log` files "
        f"using `read_file` or `grep_file` (do NOT read huge outputs blindly).\n"
        f"Candidate services present in this case: {service_list_str}\n\n"
        f"Do NOT assume any external metrics or traces are available; base your diagnosis strictly on logs.\n"
        f"When you conclude, end your final answer with a single line in this exact format:\n"
        f"RANKED_SERVICES: svc1|svc2|svc3|svc4|svc5\n"
        f"using exact service names from the candidate list above, ordered most likely root cause first."
    )

    def _content_to_text(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
            return "\n".join(parts).strip()
        return str(content).strip()

    solution, trajectory = lats.run(prompt)

    ai_texts = [
        _content_to_text(msg.content)
        for msg in trajectory
        if isinstance(msg, AIMessage) and _content_to_text(msg.content)
    ]
    combined_text = "\n".join(ai_texts[-2:]) if ai_texts else str(solution.reflection.reflections)
    ranked = _extract_ranked_services(combined_text, services)

    # Single final synthesis call over the winning LATS trajectory so every case
    # emits a clean ranked list even when MCTS stops right after tool calls.
    if len(ranked) < min(3, len(services)):
        evidence_lines: list[str] = []
        for msg in trajectory:
            role = type(msg).__name__
            text = _content_to_text(getattr(msg, "content", ""))
            if not text:
                continue
            snippet = text[:1200]
            evidence_lines.append(f"[{role}] {snippet}")
        evidence_blob = "\n\n".join(evidence_lines[-8:])
        synth_prompt = (
            f"You are finalizing a LOG-ONLY Root Cause Analysis for incident '{anon_id}'.\n"
            f"Valid candidate services: {service_list_str}\n\n"
            f"Below is the evidence gathered during tree search:\n"
            f"{evidence_blob}\n\n"
            f"Best node reflection: {solution.reflection.reflections}\n\n"
            f"Based ONLY on the evidence above (do not invent services), output a single line "
            f"ranking the top 5 most likely root-cause services from the valid candidate list "
            f"in this exact format:\n"
            f"RANKED_SERVICES: svc1|svc2|svc3|svc4|svc5"
        )
        synth_msg = lats.llm.invoke(synth_prompt, config={"run_name": "SynthesizeRanking"})
        synth_text = _content_to_text(getattr(synth_msg, "content", synth_msg))
        synth_ranked = _extract_ranked_services(synth_text, services)
        if synth_ranked:
            ranked = synth_ranked

    return {
        "pred_rank_list": "|".join(ranked),
        "top1_pred": ranked[0] if ranked else "",
        "llm_calls": tracker.llm_calls,
        "input_tokens": tracker.input_tokens,
        "output_tokens": tracker.output_tokens,
    }


def _is_rate_limit_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "ratelimit" in name
        or "resource_exhausted" in msg
        or "429" in msg
        or "quota" in msg
    )


def _write_id_mapping(sample_df: pd.DataFrame, id_map_path: Path) -> dict[str, str]:
    """Assign anonymous IDs (incident_001, ...) and persist mapping locally."""
    mapping: dict[str, str] = {}
    rows: list[dict[str, str]] = []
    for idx, row in enumerate(sample_df.itertuples(index=False), start=1):
        case_id = str(getattr(row, "case_id"))
        anon_id = f"incident_{idx:03d}"
        mapping[case_id] = anon_id
        rows.append(
            {
                "anon_id": anon_id,
                "case_id": case_id,
                "system": str(getattr(row, "system")),
                "fault": str(getattr(row, "fault")),
                "true_root": str(getattr(row, "root")),
            }
        )
    id_map_path.parent.mkdir(parents=True, exist_ok=True)
    with id_map_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["anon_id", "case_id", "system", "fault", "true_root"])
        writer.writeheader()
        writer.writerows(rows)
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LATS-RCA (logs-only, anonymized) over lats_eval_sample.csv.")
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING)
    parser.add_argument("--id-map", type=Path, default=DEFAULT_ID_MAP)
    parser.add_argument("--model", type=str, default=None, help="Override GEMINI_MODEL (default: root .env).")
    parser.add_argument("--n-candidates", type=int, default=2, help="MCTS branching factor (kept low for cost).")
    parser.add_argument("--max-depth", type=int, default=3, help="MCTS max depth (kept low for cost).")
    parser.add_argument("--inter-case-delay", type=float, default=6.0, help="Seconds to sleep between live cases.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of cases to run.")
    parser.add_argument("--dry-run", action="store_true", help="Stage logs only; make zero LLM calls.")
    args = parser.parse_args()

    _load_env_file(ROOT_ENV)
    model = args.model or os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash-lite"
    api_key = os.environ.get("GEMINI_API_KEY") or ""

    sample_df = pd.read_csv(args.sample)
    if "case_id" not in sample_df.columns and "case" in sample_df.columns:
        sample_df["case_id"] = sample_df["case"]

    id_map = _write_id_mapping(sample_df, args.id_map)
    completed = _load_completed_ids(args.output)
    print(f"Loaded {len(sample_df)} cases from {args.sample} (already completed: {len(completed)})")
    print(f"Anonymous ID map written to {args.id_map}")
    print(
        f"Mode: {'DRY-RUN (no LLM calls)' if args.dry_run else 'LIVE (Gemini, anonymized)'} | "
        f"Model: {model} | n={args.n_candidates} | depth={args.max_depth} | delay={args.inter_case_delay}s"
    )

    if not args.dry_run and not api_key:
        print(
            f"\n[ERROR] GEMINI_API_KEY is not set in environment or {ROOT_ENV}.\n"
            f"Please set GEMINI_API_KEY in {ROOT_ENV} or run with --dry-run.",
            file=sys.stderr,
        )
        sys.exit(1)

    processed = 0
    for row in sample_df.itertuples(index=False):
        case_id = str(getattr(row, "case_id"))
        anon_id = id_map[case_id]
        system = str(getattr(row, "system"))
        fault = str(getattr(row, "fault"))
        true_root = str(getattr(row, "root"))

        if case_id in completed:
            print(f"[SKIP] {anon_id} ({case_id}) already completed")
            continue
        if args.limit is not None and processed >= args.limit:
            break

        if not args.dry_run and processed > 0 and args.inter_case_delay > 0:
            time.sleep(args.inter_case_delay)

        t0 = time.perf_counter()
        try:
            log_dir, services = prepare_case_logs(case_id, anon_id, args.staging_dir)
            if args.dry_run:
                dt = time.perf_counter() - t0
                print(f"[DRY-RUN OK] {anon_id} -> {log_dir} ({len(services)} services, {dt:.2f}s)")
                processed += 1
                continue

            res: dict[str, Any] | None = None
            for attempt in range(len(RATE_LIMIT_BACKOFF_SECS) + 1):
                try:
                    res = _run_lats_on_case(
                        anon_id=anon_id,
                        log_dir=log_dir,
                        services=services,
                        model=model,
                        api_key=api_key,
                        n_candidates=args.n_candidates,
                        max_depth=args.max_depth,
                    )
                    break
                except Exception as exc:
                    if attempt < len(RATE_LIMIT_BACKOFF_SECS) and _is_rate_limit_error(exc):
                        wait_s = RATE_LIMIT_BACKOFF_SECS[attempt]
                        print(
                            f"[RETRY {attempt + 1}/{len(RATE_LIMIT_BACKOFF_SECS)}] {anon_id}: "
                            f"rate-limited (429), sleeping {wait_s}s...",
                            flush=True,
                        )
                        time.sleep(wait_s)
                        continue
                    raise

            assert res is not None
            dt = time.perf_counter() - t0
            _append_row(
                args.output,
                {
                    "case_id": case_id,
                    "system": system,
                    "fault": fault,
                    "true_root": true_root,
                    "pred_rank_list": res["pred_rank_list"],
                    "top1_pred": res["top1_pred"],
                    "llm_calls": res["llm_calls"],
                    "runtime_sec": round(dt, 2),
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                    "status": "ok",
                    "error": "",
                },
            )
            print(
                f"[OK] {anon_id} ({case_id}): top1={res['top1_pred'] or '<none>'} (true={true_root}) "
                f"| calls={res['llm_calls']} | {dt:.1f}s",
                flush=True,
            )
        except Exception as exc:
            dt = time.perf_counter() - t0
            err_msg = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:400]
            if not args.dry_run:
                _append_row(
                    args.output,
                    {
                        "case_id": case_id,
                        "system": system,
                        "fault": fault,
                        "true_root": true_root,
                        "pred_rank_list": "",
                        "top1_pred": "",
                        "llm_calls": 0,
                        "runtime_sec": round(dt, 2),
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "status": "error",
                        "error": err_msg,
                    },
                )
            print(f"[ERROR] {anon_id} ({case_id}): {err_msg}", file=sys.stderr, flush=True)
        processed += 1


if __name__ == "__main__":
    main()
