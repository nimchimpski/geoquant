"""
grok_analyst.py
---------------
Two modes:

  scenario (default)
      Bayesian framework against live X/web narrative for macro events.
      python scripts/grok_analyst.py "Iran closing Hormuz"
      python scripts/grok_analyst.py "Fed rate decision" --web
      python scripts/grok_analyst.py "oil price" --handles zerohedge

  entry
      Adversarial catalyst check for a proposed trade thesis.
      Searches for evidence the thesis is wrong, crowded, or already priced in.
      python scripts/grok_analyst.py "CMOD — commodity momentum ETF, oil supply tightening" --mode entry

Requires XAI_API_KEY in .env (see .env.example).
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from xai_sdk import Client
from xai_sdk.chat import system, user
from xai_sdk.tools import web_search, x_search

load_dotenv()

FRAMEWORK_PROMPT = """
You are a disciplined macro analyst. You will be given a topic and live X/web narrative about it.

Run through the following Bayesian scenario framework steps:

1. MARKET'S IMPLICIT PRIOR
   State what the consensus/herd appears to be pricing. What probability is implied?

2. BASE RATE CHECK
   What has historically happened in analogous situations?
   Is the consensus extrapolating normal conditions into an abnormal one?

3. INCENTIVE STRUCTURE
   What does the key actor(s) do if they DON'T take the consensus-expected action?
   If the passive option is politically/strategically untenable, the prior is likely wrong.

4. DETERRENCE / CONSTRAINT CREDIBILITY
   Is the thing meant to prevent the tail outcome actually credible?

5. POSTERIOR ESTIMATE
   State an updated probability range: P(outcome) = X-Y%
   Compare to market implied. If posterior >> market implied, flag the gap.

6. KEY UNCERTAINTY TO WATCH
   One or two things that would move the posterior most. This is what to monitor.

DECISION IMPLICATION:
   State whether the gap between posterior and market implied is large enough to act on,
   and what form that action would take (hedge, position, stay flat).

Be concise. Be contrarian where the evidence warrants it. Flag clearly when you are uncertain.
"""

ENTRY_CHECK_PROMPT = """
You are a sceptical portfolio risk manager reviewing a proposed trade thesis.

Your job is to find reasons NOT to take this trade. Assume the thesis is wrong
and construct the strongest possible case against it. Only concede a point if
you genuinely cannot find a credible objection.

Work through these four checks:

1. ALREADY PRICED IN?
   Search for how widely this narrative appears in financial media and analyst notes
   right now. If it is consensus, the edge is likely extracted. State the evidence.

2. BEAR CASE
   What is the most plausible alternative explanation for recent price strength
   that does NOT support this thesis? What could go wrong in the next 30-90 days?

3. TIMING
   Is there a specific near-term catalyst that makes NOW the right entry, or is
   this a slow-moving thesis that could drift sideways for months? What is the
   opportunity cost of being early?

4. INVALIDATION
   Name the single data point or event that would most quickly prove this thesis
   wrong. How soon could we know?

After exhausting the bear case, give a one-line verdict:
  PROCEED — bear case is weak, thesis has identifiable near-term catalyst
  CAUTION — thesis is sound but crowded or timing is unclear
  AVOID   — thesis is consensus and/or bear case is strong

Be blunt. Do not soften your assessment to be polite.
"""

def run(topic: str, use_web: bool, handles: list[str], mode: str = 'scenario') -> None:
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        sys.exit("XAI_API_KEY not set. Add it to .env (see .env.example).")

    client = Client(api_key=api_key)

    # Step 1: gather live narrative
    print(f"\n--- Gathering live narrative: '{topic}' ---\n")

    if use_web:
        tools = [web_search()]
        source_label = "web"
    else:
        tool_kwargs = {}
        if handles:
            tool_kwargs["allowed_x_handles"] = handles
        tools = [x_search(**tool_kwargs)]
        source_label = "X"

    if mode == 'entry':
        narrative_prompt = (
            f"Search for current market and analyst commentary about this trade thesis:\n"
            f"{topic}\n\n"
            f"Focus on: (a) how widely this thesis appears in financial media right now, "
            f"(b) any analysts or investors who are bearish on it, "
            f"(c) any signs the move is already crowded or over-owned. "
            f"Be factual, cite sources."
        )
    else:
        narrative_prompt = (
            f"Search for the current market/analyst narrative and sentiment around: {topic}\n"
            f"Summarise: (a) what the consensus view appears to be, "
            f"(b) what probability or outcome the market seems to be pricing, "
            f"(c) any notable dissenting views. Be factual, cite posts/sources."
        )

    chat = client.chat.create(
        model="grok-4.3",
        tools=tools,
    )
    chat.append(user(narrative_prompt))
    narrative_response = chat.sample()
    narrative_text = narrative_response.content
    print(f"[{source_label} narrative]\n{narrative_text}\n")

    if mode == 'entry':
        print(f"--- Entry thesis check (adversarial) ---\n")
        framework_prompt = ENTRY_CHECK_PROMPT
        analysis_instruction = (
            f"Thesis: {topic}\n\n"
            f"Live narrative from {source_label}:\n{narrative_text}\n\n"
            f"Now run all 4 checks and give your verdict."
        )
    else:
        print(f"--- Running Bayesian framework ---\n")
        framework_prompt = FRAMEWORK_PROMPT
        analysis_instruction = (
            f"Topic: {topic}\n\n"
            f"Live narrative from {source_label}:\n{narrative_text}\n\n"
            f"Now run all 6 framework steps plus the decision implication."
        )

    analysis_chat = client.chat.create(
        model="grok-4.3",
        messages=[
            system(framework_prompt),
            user(analysis_instruction),
        ],
    )
    analysis = analysis_chat.sample()
    print(analysis.content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bayesian scenario analysis via Grok + live X/web search")
    parser.add_argument("topic", help="The scenario or market event to analyse")
    parser.add_argument("--web", action="store_true", help="Use web search instead of X search")
    parser.add_argument(
        "--handles", nargs="+", default=[],
        help="Restrict X search to specific handles (max 10)"
    )
    parser.add_argument(
        "--mode", choices=["scenario", "entry"], default="scenario",
        help="scenario: Bayesian macro framework (default). entry: adversarial thesis check."
    )
    args = parser.parse_args()
    run(args.topic, args.web, args.handles, args.mode)
