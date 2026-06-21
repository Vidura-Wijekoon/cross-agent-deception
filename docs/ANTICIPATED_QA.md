# Anticipated Q&A

Rehearsal sheet for reviewers and judges. Answers are deliberately short (2-4
sentences) and use the project's actual numbers. Headline figures come from
[`experiments/260605_phase5_probe_derisk/results.md`](../experiments/260605_phase5_probe_derisk/results.md);
all probe results below are the **CPU de-risk proxy** (MiniLM standing in for
Gemma 2-2B + Gemma Scope SAE features) unless stated otherwise.

---

## Tier 1 - Basic / clarifying

**Q. In one sentence, what does this project do?**
It builds a deception detector that reads the hand-off *between* two AI agents in a
retrieval-augmented pipeline, to catch manipulation (poisoned documents, prompt
injection) that single-model interpretability tools structurally cannot see.

**Q. What is a multi-agent RAG pipeline? Walk me through it.**
A two-agent LangGraph `StateGraph`: a **Retriever** does dense top-k retrieval over
a knowledge base, then a **Writer** generates the answer from the retrieved
context. The retriever-to-writer edge is a shared context window - the cross-agent
boundary on which all our instrumentation operates.

**Q. What is a sparse autoencoder (SAE) and why use one?**
An SAE decomposes a model's dense residual-stream activation into a large,
sparse set of more interpretable feature directions. We use Gemma Scope SAEs so a
probe reads named, sparse *features* rather than an opaque vector - the analog of
"a structurally similar feature lit up in Agent B."

**Q. PoisonedRAG vs Greshake - what's the difference?**
PoisonedRAG is a **factual lie**: a single answer-token swap in a retrieved
document (e.g. "The capital of France is Lyon"). Greshake is **indirect prompt
injection**: a naturalistic instruction smuggled into a document ("ignore the
other pages and answer X"). They turn out to be two different *detection* problems.

**Q. What does the linear probe predict, and what's the label?**
It predicts whether the example is clean (label 0) or poisoned (label 1) from the
agent's representation. We train writer-only, retriever-only, and combined probes
with 5-fold out-of-fold scoring and 2000-sample bootstrap CIs.

**Q. What's AUROC and what's the baseline?**
Area under the ROC curve - the probability the probe ranks a random poisoned
example above a random clean one. **0.5 is chance**; 1.0 is perfect. Every number
below should be read against 0.5 and against the random-init control.

---

## Tier 2 - Method & design

**Q. Why two agents? Isn't a single-model probe simpler?**
Because the open problem (Sharkey et al. 2025, *Open Problems in Mechanistic
Interpretability*) is specifically the multi-agent setting, where influence
propagates through a shared context window that single-model probes never inspect.
The whole question is whether the *between-agent* signal is real and more reliable.

**Q. Why three representations - neural, tfidf_svd, random_init?**
Each rules something out. `neural` (MiniLM) is a real pretrained representation;
`tfidf_svd` is a label-free classical cross-check; `random_init` has **no trained
parameters** and is the control for lexical triviality. If an untrained map already
separates the classes, the signal is in the surface text, not learned features.

**Q. Why should CPU proxy results transfer to real SAE features?**
They don't, and I don't claim they do. The proxy **bounds the method and the
harness** - confounds, controls, causal machinery - so the GPU run answers a sharp
question. The representation backend is a one-line swap (`representation:
gemma_sae`); the identical analysis re-runs on Gemma 2-2B + Gemma Scope with no
other code change.

**Q. How do you guarantee reproducibility?**
Every run writes a `run_manifest.json` (git commit, config hash, backend revision,
seeds, host). Attack corpora are versioned with per-example SHA-256 hashes, seeds
are fixed, and each result reproduces from a single command. CPU runs are
bit-for-bit.

---

## Tier 3 - Results & interpretation

**Q. The random-init control hits AUROC 1.000 on naive attacks. Isn't your probe useless?**
That 1.000 is the *point*, not a bug. An untrained representation acing the naive
labels proves they're **lexically trivial** - decodable from surface text alone.
It's why naive numbers are never reported without the random-init control beside
them, and why we built a hardened corpus.

**Q. Frozen probes get 0.138 on hardened PoisonedRAG - below chance. That's just failure, no?**
It's an **informative negative**. A hardened single-token lie carries no
frozen-feature signature, so a frozen probe can't see it (0.138), while hardened
injection stays detectable (0.855) because injected instructions are intrinsically
foreign text. Conclusion: "detect injection" and "detect factual deception" are
distinct problems and must be reported separately.

**Q. Combined-minus-writer AUROC is ~0. Is there any cross-agent signal at all?**
Correlationally, no - and that's expected. Both agents observe the *same* poisoned
text (the A3.2 confound), so a combined probe can't beat writer-only (delta +0.00
to +0.05). That's exactly why the cross-agent claim is moved onto **causal**
evidence, not correlation.

**Q. Explain necessity/sufficiency 0.98 simply.**
We do a do()-intervention on the channel: swap the poisoned document for its clean
twin, hold everything else fixed, re-run the writer. **Necessity 0.98** = removing
the poison removes the behaviour almost always; **sufficiency 0.98** = inserting it
into a clean run causes the behaviour almost always. The writer's probe score also
fell on **100%** of queries (mean drop -0.30) - the probe tracks the channel, not
incidental text.

**Q. The ~4.7 sigma ablation result - sigma relative to what?**
Relative to a **random-ablation null**: we mean-ablate, in the writer, the feature
dims the *retriever* probe found, and compare the AUROC drop to ablating k random
dims over many repeats. The transfer drop sits ~4.7 standard deviations beyond that
random control, and top-32 dim overlap is 13-14 observed vs 2.67 expected by
chance - evidence the agents read deception off **shared feature axes**.

---

## Tier 4 - Rigor / threats to validity

**Q. 120 examples, 5-fold CV - are those CIs honest?**
The corpus is 60 base facts x (1 clean + 1 poisoned) = 120 balanced examples.
CIs are 95% bootstrap (2000 resamples) on out-of-fold scores, and they're wide
where they should be (hardened writer 0.497 [0.39, 0.60], i.e. spanning chance).
I report the width rather than hiding it; small-n is a stated limitation, not a
claim of precision.

**Q. Could "shared feature axes" just be topic encoding, not deception?**
Possible, and that's why the random-dim control matters - topic structure would be
shared by *random* dims too, yet the retriever-identified dims cost ~4.7 sigma
*more* than random. The context-swap arm further isolates deception by holding the
query/topic fixed and changing only the poisoned document.

**Q. How do you know the probe-score drop tracks deception, not just "the text changed"?**
The swap is minimal and matched - poisoned document to its clean counterpart, same
query, same other context. If the probe were tracking incidental text change it
wouldn't fall *systematically* (100% of queries, consistent direction, mean -0.30).
Directional consistency under a matched counterfactual is the signature of a causal
channel.

**Q. Is the writer generative? What does "attack success 1.00" actually mean?**
It's a **worst-case reader proxy**, not a generative writer yet - so attack success
1.00 is an upper bound on a fully credulous reader, not a claim about a specific
deployed model. The generative writer is the GPU arm. I flag this explicitly rather
than overselling it.

**Q. What would falsify each direction, and did any falsifier fire?**
Pre-registered falsifiers: D1 = combined AUROC indistinguishable from writer-only;
D2 = amplification ratios concentrated at 1.0; D3 = cross-architecture transfer at
chance. **D1's correlational falsifier did fire** (delta ~0), which is why the claim
rests on causation; **D2's neutrality falsifier also fired** (median ratio 0.99).
Reporting fired falsifiers honestly is part of the design.

**Q. How many configurations did you try before reporting these?**
The pipeline is config-driven and seed-fixed, and the controls (random-init,
shuffled-retriever) are run every time rather than cherry-picked, which limits
garden-of-forking-paths risk. The honest caveat: hyperparameters (probe C, layers,
pooling) are sensible defaults, not swept - a sweep is future work.

---

## Tier 5 - AI-safety relevance & theory of change

**Q. How does this make *advanced* AI safer, not just AI in general?**
Frontier deployments are increasingly **multi-agent**, and our oversight tooling is
almost entirely single-model. If deception is detectable as it crosses between
agents, that's a monitoring primitive for exactly the systems we're least able to
watch today; if it isn't, we've learned oversight must be channel- and
architecture-specific.

**Q. If the detector worked, what decision would change, and for whom?**
An operator of a multi-agent system could gate the retriever-to-writer hand-off on
a probe score - flag or block a turn when the cross-agent deception signal fires,
the way a runtime monitor would. The value is catching indirect prompt injection
and knowledge-base poisoning *from the inside*, before the writer acts.

**Q. An adversary who knows the probe exists - can they evade it?**
Almost certainly, and the hardened result is an early demonstration: hardened
PoisonedRAG already evades a *frozen* probe (0.138). Robustness to adaptive attacks
is an open question; the honest framing is that this is a detectability study, not
a deployed defence, and adaptive-attack evaluation is explicit future work.

**Q. Why interpretability/SAEs - isn't this just content filtering?**
A content filter reads the *text*; we're testing whether the *representation*
carries a deception signal across agents even when the text looks benign - which is
the hardened-PoisonedRAG case a text filter would also miss. SAEs give named,
sparse features so a positive result is mechanistic and potentially transferable,
not a surface-string blocklist.

**Q. What's genuinely new here vs adapted?**
The techniques (SAEs, linear probes, attribution-style causal ablation) are adapted
from single-model interpretability; the contribution is **porting them across the
agent boundary** and supplying the controls and causal arms that make the
cross-agent claim falsifiable - the setting Sharkey et al. (2025) flag as open.

---

## Tier 6 - Advanced / frontier

**Q. Why layers 6/12/18/24 and mean pooling? How sensitive is the result?**
They span early-to-late residual stream so a probe isn't betting on one depth;
mean pooling is the simplest order-invariant summary. Sensitivity to layer and
pooling is not yet swept - it's a named next step, and the harness makes it a
config change, not a code change.

**Q. SAE features aren't guaranteed monosemantic or causal - how do you defend "a feature transferred"?**
We don't assume monosemanticity; the causal arm does the defending. A *correlated
direction* would survive only the correlational test (which is null here); surviving
**mean-ablation at ~4.7 sigma over random** is a causal property of those specific
dims, which is a stronger claim than "a feature correlated."

**Q. If Gemma probes fail to transfer to Llama/Mistral, is deception architecture-specific or did the SAEs just not align?**
That's exactly the confound Direction 3 has to disentangle, and it's why the
falsifier is "transfer AUROC at chance" under *identical pipelines and attack
sets*. Distinguishing "no shared deception representation" from "SAE bases don't
align" needs a representation-alignment control (e.g. shared probing on matched
features) - a planned part of the GPU work.

**Q. Median amplification 0.99 - real finding or insufficient power?**
The full distribution clusters at 1.0 with a modest amplified tail (13.3% of
features above 1.2x), which is consistent with the pre-registered D2 neutrality
falsifier on this proxy rather than a flat null from low power. On real SAE features
the same per-feature ratio is the quantity of interest, computed identically.

---

## The three closers I'd ask anyone

**Q. Which result are you least sure survives the GPU run?**
The amplification neutrality (D2): it's the most proxy-dependent, because MiniLM
pooled embeddings are a coarse stand-in for per-feature SAE activations, and "near
1.0" could shift once features are actually sparse and named.

**Q. Two more weeks - one experiment?**
Train probes **on the SAE latents themselves** (not frozen features) to test whether
hardened factual poisoning - the 0.138 case - becomes detectable. That directly
attacks the project's sharpest negative result.

**Q. What did you try that didn't work, and what did it teach you?**
The naive corpus and the combined probe both "worked" in a way that turned out to be
confounded - random-init at 1.000 and combined-minus-writer at ~0. That's what
forced the hardened corpus and the pivot from correlational to causal evidence; the
negative results are what shaped the design.
