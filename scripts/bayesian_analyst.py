"""
bayesian_analyst.py
───────────────────────────────────────────────────────────────────────────────
Rigorous Bayesian forecasting in three clearly separated concerns:

  1. NARRATIVE GATHERING  — Grok's only role
     gather_narrative(topic) fetches current consensus, dissent, evidence
     bullets, and any market-implied probability extractable from sources.
     Grok returns DATA only. It makes no probabilistic predictions.

  1b. PRE-NARRATIVE LR COMMITMENT  — before evidence is shown
     Before Grok runs, the analyst commits to decision rules:
       "If I see X (strong FOR signal), my LR = N"
       "If I see Y (strong AGAINST signal), my LR = M"
     These are locked in before the narrative. After reading the evidence,
     the analyst is anchored to their own pre-committed rule — not reasoning
     backwards from a desired posterior. This is the critical anti-gaming step.

  2. LIKELIHOOD RATIO     — analyst's judgment (you, interactively)
     After reading the narrative, you enter a likelihood ratio anchored to
     your pre-committed rules above:
       LR = P(seeing this evidence | H true) / P(seeing this evidence | H false)
     LR > 1 means evidence supports H. LR = 1 means evidence is uninformative.
     This number must come from you — from base rates or historical analogues.
     It cannot be delegated to an LLM.

  3. BAYESIAN UPDATE      — pure Python, no LLM
     posterior_odds = prior_odds * LR
     posterior = posterior_odds / (1 + posterior_odds)
     All arithmetic is here. Nothing probabilistic touches Grok.

  4. LOGGING              — notes/forecast_log.csv
     Every run appends: id, timestamp, topic, hypothesis, prior,
     market_implied, likelihood_ratio, posterior, gap_vs_market.
     Outcomes resolved later via --resolve. Brier scores auto-computed.
     This log is the calibration track record — the only thing that will
     tell you whether the process adds edge over time.

USAGE
  New forecast (commit --prior BEFORE the narrative is shown to you):
    python scripts/bayesian_analyst.py \\
        --topic "Hormuz closure 2026" \\
        --hypothesis "Hormuz remains severely disrupted for >6 months" \\
        --prior 0.25 \\
        --market-implied 0.60 \\
        [--web]

  Resolve an outcome (1=true, 0=false):
    python scripts/bayesian_analyst.py --resolve FORECAST_ID 1

  Show calibration log:
    python scripts/bayesian_analyst.py --log

WORKED EXAMPLE / REFERENCE TEST
  This is the canonical test case for the system. Use it to verify the
  framework is being applied correctly and inputs are genuinely grounded.

  Topic:     "Iran response to US strikes, May 2026"
  Hypothesis: "Iran executes significant retaliatory action within 60 days"

  --prior 0.80
  Prior source: "US strikes on Iran-linked targets 2003-2026 — ~8 documented
    cases, Iran or proxies responded materially in ~7 of 8 = 87% base rate.
    Discounted slightly for diplomatic off-ramp pressure → 0.80"

  Market-implied: ~0.35
  (Markets rallied on strike news, pricing the strike as resolution not trigger)

  LR: 2.5
  LR source: "IRGC statements, proxy mobilisation signals, Hormuz transit
    collapse all consistent with pre-response pattern seen in 2019-2020
    analogues. Evidence would be very unlikely if Iran were standing down."

  Expected posterior: ~0.91  (prior_odds 4.0 × LR 2.5 = 10.0 → 0.91)
  Expected gap:       +0.56 ABOVE market

  Why this is a good test:
  - Prior has a real reference class with actual counts (not vibes)
  - Market-implied is readable from price action (equity rally, oil drop)
  - LR is anchored to observable signals matched to a documented pattern
  - Posterior is extreme but defensible given the inputs
  - If the system produces ~0.91 with these inputs, the math is working
───────────────────────────────────────────────────────────────────────────────
"""

import argparse
import csv
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from xai_sdk import Client
from xai_sdk.chat import system, user
from xai_sdk.tools import web_search, x_search

load_dotenv()

LOG_PATH = Path(__file__).parent.parent / "notes" / "forecast_log.csv"
LOG_FIELDS = [
    "id", "timestamp", "topic", "hypothesis",
    "prior", "prior_source",
    "market_implied",
    "precommit_lr_for", "precommit_signal_for",
    "precommit_lr_against", "precommit_signal_against",
    "likelihood_ratio", "lr_source",
    "posterior", "gap_vs_market",
    "key_uncertainty",
    "outcome", "brier_score",
    "narrative_summary",
]


# ─── 1. NARRATIVE GATHERING (Grok — data only) ───────────────────────────────

_NARRATIVE_SYSTEM = """\
You are a research assistant. Your ONLY job is to collect and summarise evidence.
Do NOT state a probability for the hypothesis. Do NOT make a forecast.

Return a valid JSON object with exactly these keys:
  "consensus"      : string — what the mainstream narrative says
  "dissent"        : string — notable opposing or contrarian views
  "market_implied" : float or null — any probability/pricing signal
                     extractable from sources (options skew, prediction
                     markets, analyst surveys). Convert to 0-1 float if
                     possible, otherwise null.
  "evidence"       : array of strings — key facts relevant to the topic
  "sources"        : array of strings — citations or source labels

Return only the JSON object, no markdown fences."""


def gather_narrative(client: Client, topic: str, use_web: bool, handles: list) -> dict:
    """Fetch evidence via Grok. Returns structured dict — no probabilities."""
    tools = [web_search()] if use_web else [
        x_search(**{"allowed_x_handles": handles} if handles else {})
    ]
    prompt = (
        f"Topic: {topic}\n\n"
        "Gather the current narrative, key evidence, and any market-implied "
        "probability signals. Return as JSON per your instructions."
    )
    chat = client.chat.create(
        model="grok-4.3",
        tools=tools,
        messages=[system(_NARRATIVE_SYSTEM), user(prompt)],
    )
    raw = chat.sample().content
    try:
        text = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(text)
    except Exception:
        # Fallback: wrap raw text so downstream steps still have something to work with
        return {
            "consensus": raw,
            "dissent": "",
            "market_implied": None,
            "evidence": [],
            "sources": [],
        }


# ─── 1b. PRE-NARRATIVE LR COMMITMENT ────────────────────────────────────────

def prompt_lr_precommit(hypothesis: str) -> tuple[str, float, str, float]:
    """
    Before seeing any evidence, the analyst commits to decision rules:
      - What would strong evidence FOR H look like, and what LR?
      - What would strong evidence AGAINST H look like, and what LR?
    This anchors the LR step and prevents post-hoc rationalisation.
    Called BEFORE gather_narrative.
    Returns: (signal_for, lr_for, signal_against, lr_against)
    """
    print(f"\n  H: {hypothesis}")
    print("  Before seeing any evidence, commit to your LR decision rules.")
    print("  ─────────────────────────────────────────────────────────────")

    print("  [FOR]  What evidence would SUPPORT H? Describe the signal:")
    signal_for = input("  Signal > ").strip() or "unspecified"
    while True:
        try:
            lr_for = float(input("  LR if you see that signal (e.g. 3.0) > ").strip())
            if lr_for <= 0:
                print("  Must be > 0.")
                continue
            break
        except ValueError:
            print("  Enter a number.")

    print("  [AGAINST]  What evidence would ARGUE AGAINST H? Describe the signal:")
    signal_against = input("  Signal > ").strip() or "unspecified"
    while True:
        try:
            lr_against = float(input("  LR if you see that signal (e.g. 0.3) > ").strip())
            if lr_against <= 0:
                print("  Must be > 0.")
                continue
            break
        except ValueError:
            print("  Enter a number.")

    return signal_for, lr_for, signal_against, lr_against


# ─── 2. LIKELIHOOD RATIO (analyst input — interactive) ───────────────────────

def prompt_prior_source() -> str:
    """
    Require the analyst to cite what the prior is based on.
    Blank is accepted but flagged — makes guessing visible in the log.
    """
    print("  Prior source (e.g. 'counted 8 analogous disruptions, 3 lasted >6m'):")
    src = input("  Source > ").strip()
    if not src:
        print("  WARNING: no source cited — prior is ungrounded. Logged as 'ungrounded'.")
        return "ungrounded"
    return src


def prompt_likelihood_ratio(hypothesis: str) -> tuple[float, str]:
    """
    Ask the analyst to enter a likelihood ratio AND cite its source.
    LR = P(E|H) / P(E|¬H)
      > 1.0  evidence supports H
      = 1.0  evidence uninformative
      < 1.0  evidence argues against H
    """
    print(f"\n  Hypothesis: {hypothesis}")
    print("  ↑ Your pre-committed rules are shown above. Enter the actual LR for what you read.")
    print("  Enter your likelihood ratio (LR = P(E|H) / P(E|¬H)):")
    print("    > 1.0 = supports H  |  1.0 = uninformative  |  < 1.0 = against H")
    while True:
        try:
            val = float(input("  LR > ").strip())
            if val <= 0:
                print("  Must be > 0.")
                continue
            break
        except ValueError:
            print("  Enter a number, e.g. 2.5")
    print("  LR source (e.g. 'in past 5 Hormuz scares, evidence this strong preceded <1 resolution'):")
    src = input("  Source > ").strip()
    if not src:
        print("  WARNING: no source cited — LR is ungrounded. Logged as 'ungrounded'.")
        src = "ungrounded"
    return val, src


def prompt_key_uncertainty() -> str:
    return input("  Key uncertainty (one sentence, or Enter to skip): ").strip()


# ─── 3. BAYESIAN UPDATE (pure Python — no LLM) ───────────────────────────────

def bayesian_update(prior: float, lr: float) -> float:
    """
    Odds form of Bayes theorem. No LLM involved.
    posterior_odds = prior_odds * LR
    posterior = posterior_odds / (1 + posterior_odds)
    """
    if not (0.0 < prior < 1.0):
        raise ValueError(f"prior must be strictly between 0 and 1, got {prior}")
    prior_odds = prior / (1.0 - prior)
    posterior_odds = prior_odds * lr
    return posterior_odds / (1.0 + posterior_odds)


# ─── 4. LOGGING ───────────────────────────────────────────────────────────────

def _init_log():
    if not LOG_PATH.exists():
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=LOG_FIELDS).writeheader()


def log_forecast(record: dict):
    _init_log()
    with open(LOG_PATH, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore").writerow(record)


def resolve_forecast(forecast_id: str, outcome: float):
    """Mark a forecast resolved and compute its Brier score."""
    _init_log()
    rows = []
    with open(LOG_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    found = False
    for row in rows:
        if row["id"] == forecast_id:
            row["outcome"] = outcome
            row["brier_score"] = round((float(row["posterior"]) - outcome) ** 2, 4)
            found = True
            print(f"Resolved {forecast_id}: outcome={outcome}  Brier={row['brier_score']}")
            break
    if not found:
        print(f"Forecast ID '{forecast_id}' not found in log.")
        return
    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def show_log():
    _init_log()
    with open(LOG_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("No forecasts logged yet.")
        return
    print(f"\n{'─'*80}")
    print(f"{'ID':<8} {'Date':<12} {'Prior':>6} {'Post':>6} {'Mkt':>6} {'Gap':>6} {'LR':>5} {'BS':>6}  Topic")
    print(f"{'─'*80}")
    for r in rows:
        mkt = float(r["market_implied"]) if r["market_implied"] else 0.0
        gap = f"{float(r['posterior']) - mkt:+.2f}" if r["market_implied"] else "  n/a"
        bs = r["brier_score"] if r["brier_score"] else "  —"
        lr = f"{float(r['likelihood_ratio']):.1f}" if r.get("likelihood_ratio") else "  —"
        print(
            f"{r['id'][:7]:<8} {r['timestamp'][:10]:<12} "
            f"{float(r['prior']):>6.2f} {float(r['posterior']):>6.2f} "
            f"{mkt:>6.2f} {gap:>6} {lr:>5} {bs:>6}  {r['topic'][:32]}"
        )
    resolved = [r for r in rows if r["brier_score"]]
    if resolved:
        mean_bs = sum(float(r["brier_score"]) for r in resolved) / len(resolved)
        print(f"\nCalibration: {len(resolved)} resolved, mean Brier = {mean_bs:.4f}  (lower = better; 0=perfect, 0.25=coin flip)")
    print()


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Bayesian forecast: gather evidence via Grok, update in Python."
    )
    parser.add_argument("--topic", help="Topic/scenario to gather evidence on")
    parser.add_argument("--hypothesis", help="Specific falsifiable hypothesis (what are we forecasting?)")
    parser.add_argument("--prior", type=float, help="Your prior probability 0-1, entered BEFORE seeing narrative")
    parser.add_argument("--market-implied", type=float, dest="market_implied",
                        help="Market-implied probability 0-1 if known (otherwise extracted from narrative)")
    parser.add_argument("--web", action="store_true", help="Use web search (default: X search)")
    parser.add_argument("--handles", nargs="*", default=[], help="Restrict X search to these handles")
    parser.add_argument("--resolve", nargs=2, metavar=("ID", "OUTCOME"),
                        help="Resolve forecast: --resolve FORECAST_ID 1|0")
    parser.add_argument("--log", action="store_true", help="Show calibration log")
    args = parser.parse_args()

    if args.log:
        show_log()
        return

    if args.resolve:
        resolve_forecast(args.resolve[0], float(args.resolve[1]))
        return

    for field in ("topic", "hypothesis", "prior"):
        if not getattr(args, field):
            parser.error(f"--{field} is required for a new forecast")

    if not (0.0 < args.prior < 1.0):
        parser.error("--prior must be strictly between 0 and 1 (exclusive)")

    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        sys.exit("XAI_API_KEY not set in .env")

    client = Client(api_key=api_key)
    forecast_id = str(uuid.uuid4())[:7]

    print(f"\nForecast  {forecast_id}")
    print(f"Topic:    {args.topic}")
    print(f"H:        {args.hypothesis}")
    print(f"Prior:    {args.prior:.2f}  ← committed before seeing any narrative")
    print(f"{'─'*60}")
    # ── Step 0: pre-commit LR decision rules BEFORE seeing evidence ─────────
    print("\n[0/3] Pre-commit your LR decision rules (Grok has NOT run yet)...")
    signal_for, lr_for, signal_against, lr_against = prompt_lr_precommit(args.hypothesis)
    # ── Step 1: Grok gathers evidence ────────────────────────────────────────
    print("\n[1/3] Gathering narrative (Grok — evidence only)...")
    narrative = gather_narrative(client, args.topic, args.web, args.handles)
    market_implied = args.market_implied if args.market_implied is not None \
        else narrative.get("market_implied")

    print(f"\n  Consensus:      {str(narrative.get('consensus', ''))[:300]}")
    if narrative.get("dissent"):
        print(f"  Dissent:        {str(narrative.get('dissent', ''))[:220]}")
    if narrative.get("evidence"):
        for e in narrative["evidence"][:4]:
            print(f"    • {e[:120]}")
    if market_implied is not None:
        print(f"  Market-implied: {market_implied}")

    # ── Step 2: analyst enters prior source, then LR ─────────────────────────
    print("\n[2/3] Your inputs (read the narrative above first)...")
    print(f"\n  Your pre-committed rules:")
    print(f"    FOR     ({lr_for:.1f}x): {signal_for}")
    print(f"    AGAINST ({lr_against:.1f}x): {signal_against}")
    print(f"  Does the evidence match one of these? Enter your actual LR below.")
    print("\n  Prior source — what dataset or reference class is your prior based on?")
    prior_source = prompt_prior_source()
    lr, lr_source = prompt_likelihood_ratio(args.hypothesis)
    key_uncertainty = prompt_key_uncertainty()

    # ── Step 3: Bayesian update in Python ────────────────────────────────────
    posterior = bayesian_update(args.prior, lr)
    gap = (posterior - float(market_implied)) if market_implied is not None else None

    print(f"\n{'═'*60}")
    print(f"  Prior:            {args.prior:.3f}  [{prior_source}]")
    print(f"  Likelihood ratio: {lr:.2f}x  [{lr_source}]")
    print(f"  Posterior:        {posterior:.3f}")
    if market_implied is not None:
        direction = "ABOVE" if gap > 0 else "BELOW"
        print(f"  Market-implied:   {float(market_implied):.3f}")
        print(f"  Gap:              {gap:+.3f}  ({direction} market)")
    if key_uncertainty:
        print(f"  Key uncertainty:  {key_uncertainty}")
    print(f"{'═'*60}")

    # ── Step 4: log ───────────────────────────────────────────────────────────
    record = {
        "id": forecast_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "topic": args.topic,
        "hypothesis": args.hypothesis,
        "prior": args.prior,
        "prior_source": prior_source,
        "market_implied": market_implied if market_implied is not None else "",
        "precommit_lr_for": round(lr_for, 3),
        "precommit_signal_for": signal_for,
        "precommit_lr_against": round(lr_against, 3),
        "precommit_signal_against": signal_against,
        "likelihood_ratio": round(lr, 3),
        "lr_source": lr_source,
        "posterior": round(posterior, 4),
        "gap_vs_market": round(gap, 4) if gap is not None else "",
        "key_uncertainty": key_uncertainty,
        "outcome": "",
        "brier_score": "",
        "narrative_summary": str(narrative.get("consensus", ""))[:500],
    }
    log_forecast(record)
    print(f"\n  Logged → {LOG_PATH}")
    print(f"  Resolve later: python scripts/bayesian_analyst.py --resolve {forecast_id} 1|0\n")


if __name__ == "__main__":
    main()
