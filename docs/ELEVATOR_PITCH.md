# 30-Second Elevator Pitch

## Spoken version (~30 seconds, ~80 words)

> Modern AI isn't one model - it's a *team* of models passing notes to each other.
> One looks things up; another writes the answer. If someone slips a lie or a
> hidden command into what gets looked up, that manipulation travels *between* the
> models and the answer comes out wrong - and our safety tools, which only watch
> one model at a time, never see it. I built a deception detector that listens to
> the note as it passes between the agents, and I show with causal tests that it's
> reading the real channel, not a coincidence.

## One-liner

> A lie detector for the hand-off *between* AI agents - catching manipulation that
> single-model interpretability tools structurally cannot see.

## Why it matters for AI safety (the theory of change)

Agentic, multi-model deployments are scaling faster than the interpretability
tooling meant to oversee them, and that tooling is almost entirely
*single-model*. Retrieval-augmented agents are already known to be manipulable
through poisoned documents and indirect prompt injection at attack-success rates
above 80%. The gap this fills, named explicitly as an open problem in Sharkey et
al. (2025), *Open Problems in Mechanistic Interpretability*: **can we detect
deceptive or adversarial representations as they cross the boundary *between*
agents, not just inside one?** If yes, we gain a monitoring primitive for
multi-agent systems; if no (a negative result), we learn that deception detection
is architecture- and channel-specific, which itself constrains how multi-agent
oversight can work.

## Honest headline findings (de-risk phase, CPU proxy)

- **Attack-presence labels are lexically confounded** - an *untrained* random
  representation scores AUROC 1.0 on naive attacks, so every metric needs that
  control.
- **Frozen probes miss hardened factual poisoning** (single-token lies, AUROC
  ~0.14) but **catch prompt injection** (AUROC ~0.86) - these are two different
  detection problems.
- **The correlational cross-agent signal is null**, so the claim rests on
  **causation**: a context-swap do()-intervention collapses the writer's
  deception-probe score on 100% of queries (necessity / sufficiency 0.98).

## See it in 60 seconds

- **Play with it:** [`docs/interactive_demo.html`](interactive_demo.html) - drag a
  lie into the AI's library and watch the detector light up (works in any browser,
  no install; has a "Curious kid" and a "Researcher" mode).
- **Watch it:** [`docs/project_explainer.html`](project_explainer.html) - a
  3Blue1Brown-style animated walkthrough of the whole pipeline.
- **Read it:** the [README](../README.md) and
  [`experiments/260605_phase5_probe_derisk/results.md`](../experiments/260605_phase5_probe_derisk/results.md).
