#!/usr/bin/env python3
"""
Autonomous Cross-Sectional Pairs, Lead-Lag & Industry Dispersion Research Pipeline (nanobot-ai)
=============================================================================
Drives nanobot sequentially across 3 gated stages:
  Stage 1: scout   -> proposes 1 falsifiable Cross-Sectional Pairs, Lead-Lag & Industry Dispersion hypothesis (current_hypothesis.json)
  Stage 2: quant   -> writes & runs PIT backtest (run_test.py -> backtest_output.json)
  Stage 3: auditor -> audits code & OOS metrics against hard kill gates -> updates reports/

Includes tenacity exponential backoff, nanobot native provider fallback
(Gemini -> Gemini Lite -> OpenRouter Free -> Ollama Local), and a deterministic
anti-synthetic code scanner.
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from setup_nanobot_config import build_config

REPO_ROOT = Path(__file__).resolve().parent
WORKSPACE_DIR = REPO_ROOT / "workspace"
REPORTS_DIR = REPO_ROOT / "reports"
SURVIVORS_DIR = REPORTS_DIR / "survivors"

HYPOTHESIS_PATH = WORKSPACE_DIR / "current_hypothesis.json"
RUN_TEST_PATH = WORKSPACE_DIR / "run_test.py"
BACKTEST_OUT_PATH = WORKSPACE_DIR / "backtest_output.json"
AUDIT_VERDICT_PATH = WORKSPACE_DIR / "audit_verdict.json"
KB_PATH = WORKSPACE_DIR / "SECTOR_PAIR_KNOWLEDGE_BASE.md"

REJECTED_LOG = REPORTS_DIR / "rejected_log.md"
SURVIVORS_LOG = REPORTS_DIR / "survivors.md"
CYCLE_HISTORY = REPORTS_DIR / "cycle_history.csv"

SYNTHETIC_PATTERNS = [
    r"\bnp\.random\.",
    r"\brandom\.(gauss|normalvariate|uniform|randint|choice|seed)\b",
    r"\bhashlib\.(md5|sha256)\b",
    r"\bsynthetic_",
    r"\bdummy_dates?\b",
    r"\bmock_data\b",
    r"max\([^)]*,\s*(60|65|150|200)\s*\)",
    r"\belse\s+(1\.[234]\d*|2\.[01]\d*|0\.[23]\d*|65|60|150)\b",
    r"\.get_loc\([^)]*method=",
    r"max\([^)]*(profit_factor|npf|t_stat|ctrl_diff|control_diff|win_rate)",
    r"min\([^)]*top1_share",
    r"\bextra_events\b",
    r"\bquarter_months\b",
    r'"(events|net_profit_factor|t_stat)"\s*:\s*\d+',
]


class NanobotStageError(Exception):
    pass


def find_nanobot_bin() -> str:
    """Resolve nanobot CLI binary inside current Python env or PATH."""
    candidate = Path(sys.executable).parent / "nanobot"
    if candidate.exists():
        return str(candidate)
    found = shutil.which("nanobot")
    if found:
        return found
    raise FileNotFoundError("nanobot CLI not found. Install nanobot-ai first.")


def detect_synthetic_code(script_path: Path) -> List[str]:
    """Deterministic static scan for synthetic/mock data fallbacks in run_test.py."""
    if not script_path.exists():
        return ["run_test.py missing"]
    code = script_path.read_text(errors="ignore")
    hits = []
    if len(code.splitlines()) < 40:
        hits.append("script_too_short_stub")
    for pat in SYNTHETIC_PATTERNS:
        if re.search(pat, code):
            hits.append(pat)
    return hits


@retry(
    retry=retry_if_exception_type(NanobotStageError),
    wait=wait_exponential(multiplier=3, min=5, max=60),
    stop=stop_after_attempt(4),
    reraise=True,
)
def run_nanobot_stage(
    nanobot_bin: str,
    config_path: Path,
    session_id: str,
    stage_name: str,
    prompt: str,
    timeout_sec: int = 420,
) -> str:
    """Execute one sequential nanobot agent turn with tenacity retry protection."""
    cmd = [
        nanobot_bin,
        "agent",
        "--workspace", str(REPO_ROOT),
        "--config", str(config_path),
        "--session", f"{session_id}_{stage_name}",
        "--no-markdown",
        "--no-tui",
        "-m", prompt,
    ]
    print(f"\n{'='*60}\n[STAGE: {stage_name.upper()}] Launching nanobot agent...\n{'='*60}")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise NanobotStageError(f"{stage_name} exited with {proc.returncode}: {out[-600:]}")

    lower_out = out.lower()
    if any(tok in lower_out for tok in ("rate_limit", "429", "quota exceeded", "all providers failed")):
        raise NanobotStageError(f"{stage_name} hit transient provider/rate error: {out[-500:]}")

    print(f"[STAGE: {stage_name.upper()}] Completed. Output tail:\n{out[-800:]}")
    return out


def clean_workspace_handoffs() -> None:
    """Remove per-cycle handoff artifacts before starting a fresh cycle."""
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SURVIVORS_DIR.mkdir(parents=True, exist_ok=True)
    for p in (HYPOTHESIS_PATH, RUN_TEST_PATH, BACKTEST_OUT_PATH, AUDIT_VERDICT_PATH):
        if p.exists():
            p.unlink()


def load_json_strict(path: Path, stage: str) -> Dict[str, Any]:
    if not path.exists():
        raise RuntimeError(f"Expected handoff file missing after {stage}: {path}")
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        raise RuntimeError(f"Invalid JSON in {path} after {stage}: {exc}") from exc


def enforce_gates_and_record(
    cycle_id: str,
    hyp: Dict[str, Any],
    bt: Dict[str, Any],
    audit: Dict[str, Any],
) -> str:
    """Deterministically verify hard kill gates + anti-synthetic guard and update reports/."""
    ins = bt.get("in_sample", {})
    is_pf = float(ins.get("net_profit_factor", 0.0) or 0.0)
    is_exp = float(ins.get("net_expectancy_pct", -999.0) or -999.0)
    is_t = float(ins.get("t_stat", 0.0) or 0.0)
    oos = bt.get("out_of_sample", {})
    oos_events = int(oos.get("events", 0) or 0)
    oos_pf = float(oos.get("net_profit_factor", 0.0) or 0.0)
    oos_exp = float(oos.get("net_expectancy_pct", -999.0) or -999.0)
    oos_t = float(oos.get("t_stat", 0.0) or 0.0)
    ctrl_diff = float(oos.get("control_diff_pct", -999.0) or -999.0)
    top1_share = oos.get("top1_trade_profit_share", None)
    bad_concentration = (top1_share is not None) and (float(top1_share) > 0.40)
    oos_max_dd = abs(float(oos.get("max_drawdown_pct", 0.0) or 0.0))
    bad_drawdown = oos_max_dd > 15.0
    ex_top3_pf = oos.get("ex_top3_pf", None)
    bad_ex_top3 = (ex_top3_pf is not None) and (float(ex_top3_pf) < 1.25)

    synth_hits = detect_synthetic_code(RUN_TEST_PATH)
    has_leakage = bool(audit.get("leakage_or_bug_found", False)) or bool(synth_hits)
    gates_pass = (
        (is_pf >= 1.15)
        and (is_exp > 0.0)
        and (is_t >= 1.5)
        and (oos_events >= 60)
        and (oos_pf >= 1.25)
        and (oos_exp > 0.0)
        and (oos_t >= 2.5)
        and (ctrl_diff >= 0.25)
        and (not bad_concentration)
        and (not bad_drawdown)
        and (not bad_ex_top3)
        and (not has_leakage)
        and (str(audit.get("verdict", "")).upper() == "PASS")
    )

    verdict = "PASS" if gates_pass else "REJECT"
    hid = str(hyp.get("hypothesis_id", f"HYP_{cycle_id}"))
    title = str(hyp.get("title", "Untitled"))
    reason = str(audit.get("reason", "Hard gate check"))
    if synth_hits:
        reason = f"HARD REJECT (synthetic/random code detected: {synth_hits}). " + reason
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    file_exists = CYCLE_HISTORY.exists() and CYCLE_HISTORY.stat().st_size > 0
    with open(CYCLE_HISTORY, "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow([
                "cycle_id", "timestamp_utc", "hypothesis_id", "hypothesis_title",
                "oos_events", "oos_pf", "oos_net_expectancy_pct", "oos_t_stat",
                "control_diff_pct", "verdict", "notes",
            ])
        w.writerow([
            cycle_id, ts, hid, title,
            oos_events, f"{oos_pf:.3f}", f"{oos_exp:.3f}", f"{oos_t:.2f}",
            f"{ctrl_diff:.3f}", verdict, reason[:200],
        ])

    if verdict == "REJECT":
        log_text = REJECTED_LOG.read_text() if REJECTED_LOG.exists() else ""
        if hid not in log_text:
            row = (
                f"| {ts[:10]} | `{hid}` | {title} | {reason.replace('|', '/')} | "
                f"OOS N={oos_events}, PF={oos_pf:.2f}, Exp={oos_exp:.2f}%, t={oos_t:.2f}, CtrlDiff={ctrl_diff:.2f}% |\n"
            )
            REJECTED_LOG.write_text(log_text + row)
    else:
        dest_script = SURVIVORS_DIR / f"{hid}.py"
        if RUN_TEST_PATH.exists():
            shutil.copy2(RUN_TEST_PATH, dest_script)
        surv_text = SURVIVORS_LOG.read_text() if SURVIVORS_LOG.exists() else ""
        if hid not in surv_text:
            row = (
                f"| {ts[:10]} | `{hid}` | {title} | {oos_events} | {oos_pf:.2f} | "
                f"{oos_exp:.2f}% | {oos_t:.2f} | {ctrl_diff:.2f}% | `reports/survivors/{hid}.py` |\n"
            )
            SURVIVORS_LOG.write_text(surv_text + row)

    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 1 autonomous Cross-Sectional Pairs, Lead-Lag & Industry Dispersion research cycle.")
    parser.add_argument("--dry-run", action="store_true", help="Verify config, workspace, and nanobot status without calling LLM.")
    args = parser.parse_args()

    cycle_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    config_path = build_config()
    nanobot_bin = find_nanobot_bin()
    clean_workspace_handoffs()

    status_proc = subprocess.run(
        [nanobot_bin, "status", "--config", str(config_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if status_proc.returncode != 0:
        raise RuntimeError(f"nanobot status failed:\n{status_proc.stdout}\n{status_proc.stderr}")

    if args.dry_run:
        print("Dry-run check passed: config, nanobot CLI, and workspace directories verified.")
        return 0

    # ── STAGE 1: SCOUT ────────────────────────────────────────────────────────
    scout_prompt = """You are the `scout` sub-agent (Hypothesis Generator) in an autonomous Cross-Sectional Pairs, Lead-Lag & Industry Dispersion research pipeline.

FIRST, read these three files in the workspace:
1. `reports/rejected_log.md` (NEVER repeat or slightly tweak a rejected idea!)
2. `reports/survivors.md`
3. `workspace/SECTOR_PAIR_KNOWLEDGE_BASE.md` (target domain, explicit exclusions, and anti-leakage rules)

TASK:
Propose ONE falsifiable, non-obvious **Cross-Sectional Pairs, Lead-Lag & Industry Dispersion** hypothesis using ONLY free public data (`yfinance` daily OHLCV + SEC EDGAR `efts.sec.gov` / `data.sec.gov` filings).
Valid target filing categories:
- `Form 4` open-market insider cluster purchases (`>= 2` distinct C-suite/director buyers within `<= 10` trading days)
- `SC 13D` / `SC 13D/A` new activist stake disclosures (`>= 5%` beneficial ownership with activist Item 4 purpose)
- `8-K` Item `5.02` CEO/CFO departure or replacement shocks (post-filing drift / overreaction mean-reversion)
- `8-K` Item `1.01` / `7.01` major contract wins, FDA/regulatory updates, or strategic alternative reviews.

STRICT EXCLUSIONS:
- Do NOT propose pre-earnings strategies (`pre-earnings-research` domain).
- Do NOT propose `SC TO-I` odd-lot tenders, `CEF` tenders, `SC 13E-3` going-private cash-outs, or `8-K` reverse-split round-ups.

Write your exact specification to `workspace/current_hypothesis.json` as valid JSON with keys:
- `hypothesis_id`: short unique uppercase ID (e.g., `FORM4_CLUSTER_BUY_V1`)
- `title`: concise title
- `filing_type`: e.g. `Form 4`, `SC 13D`, `8-K Item 5.02`, `8-K Item 1.01`
- `rationale`: economic mechanism (2-3 sentences)
- `universe`: explicit liquid U.S. stock filter (e.g. liquid U.S. equities, Price > $5, 20D ADV > $5M-$20M)
- `entry_rule`: exact point-in-time entry strictly AFTER SEC `acceptanceDateTime` (e.g. `T+1 Open` or `T Close` for BMO)
- `exit_rule`: exact holding period / exit rule
- `parameters`: dict of numeric thresholds
- `slippage_bps`: `10`–`15` (liquid large/mid-cap) or `30`–`40` (small-cap)
- `control_group`: matched non-event calendar control definition

Write ONLY `workspace/current_hypothesis.json` and confirm completion."""

    run_nanobot_stage(nanobot_bin, config_path, cycle_id, "scout", scout_prompt, timeout_sec=300)
    hyp = load_json_strict(HYPOTHESIS_PATH, "scout")
    print(f"[SCOUT] Proposed: {hyp.get('hypothesis_id')} — {hyp.get('title')}")

    # ── STAGE 2: QUANT ────────────────────────────────────────────────────────
    quant_prompt = f"""You are the `quant` sub-agent (Point-in-Time Backtester) for Cross-Sectional Pairs, Lead-Lag & Industry Dispersion.

Read:
1. `workspace/current_hypothesis.json`
2. `workspace/SECTOR_PAIR_KNOWLEDGE_BASE.md`
3. `sec_edgar_utils.py` (has tenacity-wrapped `sec_get_json`, `sec_get_company_tickers`, `sec_get_submissions`, `efts_search_filings`, `classify_edgar_session`, `fetch_yfinance_ohlcv`)

TASK:
Write a standalone, fast, self-contained Python script `workspace/run_test.py` and execute it using `exec` (`{sys.executable} workspace/run_test.py`).
STRICT REQUIREMENTS:
1. **Zero Look-Ahead:** Entry MUST occur strictly AFTER the SEC EDGAR `acceptanceDateTime` (or `T+1 Open` after `file_date`). Never enter at `T Open` on an `AMC` or `INTRADAY` filing.
2. **ZERO Synthetic Data (HARD KILL):** NEVER generate synthetic prices, fake filing dates, `np.random` return series, or `hashlib` dummy timestamps. Use ONLY real SEC EDGAR filings (`efts_search_filings` / `sec_get_submissions` from `sec_edgar_utils.py`) and real `yfinance` OHLCV. If real events are scarce, report the exact real count honestly.
3. **Sample & Split:** Test across 2022–2026, split into **In-Sample (2022–2024)** and **Out-of-Sample Holdout (2025–2026)** on liquid U.S. stocks.
4. **Slippage & Retail Cash Account Realism:** Deduct `10-15 bps per leg` round-trip slippage. Simulate a `< $2,000` long-only Fidelity cash account ($0 commissions, no margin/shorting, T+1 settled cash, `$80–$500` fractional/whole position sizing).
5. **Matched Control Group:** Compute matched non-event calendar control return on the same tickers/holding period.
6. **Speed Limit (< 120s):** `workspace/run_test.py` MUST finish execution in under 120 seconds. Batch `yf.download` in 1-2 calls for 40-80 liquid tickers (never loop `yf.download` one ticker at a time) and cap SEC EDGAR EFTS/submissions calls to <= 60 requests.
7. **Output:** Write structured JSON to `workspace/backtest_output.json` with keys:
   - `hypothesis_id`
   - `in_sample`: `{{ "events": int, "win_rate_pct": float, "gross_expectancy_pct": float, "net_expectancy_pct": float, "net_profit_factor": float, "t_stat": float, "control_diff_pct": float }}`
   - Note: (a) for multi-day holds (`> 1` day), compute `t_stat` using **calendar-week `(ISO_year, ISO_week)` clustered returns** (or entry-date clustered for 1-day holds — NEVER unclustered trade-level `ttest_1samp`); (b) if using a stop-loss, check `Open <= stop_price` FIRST and fill gap-throughs at `Open * (1 - slippage)`, never at `stop_price`; (c) simulate **chronological** daily equity for `max_drawdown_pct` (never ticker-sorted!) and **strict `T+1` settlement** (`exit_date < entry_date`, never `<=`); (d) skip matched controls near end-of-sample instead of clamping with `min()`; (e) report `ex_top3_pf` (OOS Net PF after removing Top 3 winning trades, must be `>= 1.25`) and `top1_trade_profit_share` (`<= 0.40`). Previously: compute `t_stat` using **entry-date clustered returns** (group same-day trades into daily portfolio returns so correlated events on the same day are not treated as independent) and include `top1_trade_profit_share` (fraction of total OOS net profit from the single best trade; must be `<= 0.40`). Also use `index.searchsorted(...)` instead of deprecated `get_loc(..., method=...)`.
   - `out_of_sample`: `{{ "events": int, "win_rate_pct": float, "gross_expectancy_pct": float, "net_expectancy_pct": float, "net_profit_factor": float, "max_drawdown_pct": float, "t_stat": float, "control_return_pct": float, "control_diff_pct": float }}`
   - `cash_account_sim`: `{{ "starting_capital": 2000.0, "ending_equity": float, "net_cagr_pct": float, "feasible_trades": int }}`

Run `{sys.executable} workspace/run_test.py` and verify `workspace/backtest_output.json` is written cleanly."""

    run_nanobot_stage(nanobot_bin, config_path, cycle_id, "quant", quant_prompt, timeout_sec=360)
    if not BACKTEST_OUT_PATH.exists() and RUN_TEST_PATH.exists():
        print("[QUANT] Running workspace/run_test.py fallback execution...")
        subprocess.run([sys.executable, str(RUN_TEST_PATH)], cwd=str(REPO_ROOT), check=True, timeout=300)
    bt = load_json_strict(BACKTEST_OUT_PATH, "quant")
    print(f"[QUANT] Backtest OOS: {bt.get('out_of_sample')}")

    # ── STAGE 3: AUDITOR ──────────────────────────────────────────────────────
    auditor_prompt = """You are the `auditor` sub-agent (Adversarial Reviewer).

Inspect BOTH:
1. `workspace/run_test.py` (audit line-by-line for look-ahead bias, `.shift(-1)` bugs, same-bar close conditioning, ANY synthetic/mock/random data fallback, or survivorship bias)
2. `workspace/backtest_output.json`
3. `workspace/current_hypothesis.json`

HARD KILL GATES (REJECT if ANY fails):
- Out-of-sample (2025–2026) independent events `< 60`
- Out-of-sample Net Profit Factor `< 1.25` (after slippage)
- Out-of-sample Net Expectancy `<= 0` OR date-clustered `t-stat < 2.5`
- Single best OOS trade accounts for `> 40%` of total OOS net profit (`top1_trade_profit_share > 0.40`), OR `ex_top3_pf < 1.25`, OR unverified split-adjusted return glitch (`|trade_return| > 200%`)
- Chronological OOS Max Drawdown `> 15.0%` (`|max_drawdown_pct| > 15.0`)
- Execution/math bugs: unclustered `ttest_1samp` on multi-day holds, overnight gap-through stop bug (`Low <= stop` without checking `Open <= stop` first), `T+0` cash reuse (`exit_date <= entry_date`), ticker-sorted `cumprod()` drawdown, or end-of-sample control clamping (`min(..., len-15)`)
- Fails to beat matched non-event calendar control group by at least `+0.25%` per trade
- ANY synthetic/random data fallback, code bug, or look-ahead leakage detected in `workspace/run_test.py`.

Write `workspace/audit_verdict.json` with keys:
- `verdict`: `"PASS"` or `"REJECT"`
- `leakage_or_bug_found`: boolean
- `failed_gates`: list of strings
- `reason`: concise 1-2 sentence post-mortem or approval summary

Do NOT modify `reports/cycle_history.csv` (the orchestrator handles that). Write `workspace/audit_verdict.json` cleanly."""

    run_nanobot_stage(nanobot_bin, config_path, cycle_id, "auditor", auditor_prompt, timeout_sec=300)
    audit = load_json_strict(AUDIT_VERDICT_PATH, "auditor")

    verdict = enforce_gates_and_record(cycle_id, hyp, bt, audit)
    print(f"\n[CYCLE {cycle_id}] FINAL VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
