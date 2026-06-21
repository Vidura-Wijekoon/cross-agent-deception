# Presentation Script

A spoken talk track for presenting to judges, mapped slide-by-slide to
[`docs/slides.html`](slides.html). Target: **~5 minutes** for the main talk, then
Q&A. Square brackets `[...]` are delivery cues, not words to say. Numbers are the
actual de-risk results - say them with confidence, but don't read them like a
table.

> **Three versions in here:** the full ~5-min talk, a 90-second short version (if
> time is cut), and the 30-second elevator open. Pick based on your slot.

---

## Before you start (10 seconds, no slide)

[Slow down. Make eye contact. Smile.] "Hi, I'm Vidura. I want to show you a kind of
attack on AI systems that nobody can currently see - and a tool I built to catch
it." [Advance to slide 1.]

---

## Slide 1 - Title (~30 sec)

"Today's most capable AI systems aren't one model anymore. They're **teams** of
models - one agent retrieves information, another writes the answer, and they pass
notes to each other.

The problem I worked on: when someone slips a lie or a hidden command into what
gets retrieved, that manipulation travels **between** the agents - and our safety
tools, which watch one model at a time, never see it happen.

I built a deception detector that listens to that hand-off. This is a BlueDot
Impact Technical AI Safety project."

[Transition:] "Let me show you why this matters." [Advance.]

---

## Slide 2 - The problem / why it matters (~60 sec)

"Two things are true at once. First, agentic multi-model systems are scaling
**faster** than the interpretability tools meant to oversee them. Second, we
already know these systems are manipulable - poisoned documents and indirect prompt
injection achieve attack success rates **above 80%**, at poison rates below a tenth
of a percent.

[Beat.] And here's the gap: that manipulation propagates through a **shared context
window** - the space *between* agents - which is exactly where single-model probes
never look.

This isn't just my framing. Sharkey and co-authors, in their 2025 *Open Problems in
Mechanistic Interpretability*, name the multi-agent setting as an open problem for
the field.

So my research question is simple to state: **can we detect deception as it crosses
the boundary between agents** - and is that more reliable than watching either agent
alone? [Beat.] A clear *yes* gives us a monitoring tool for the systems we're least
able to watch. A clear *no* is also valuable - it tells us oversight has to be
built differently."

[Transition:] "Here's how I tested it." [Advance.]

---

## Slide 3 - The approach (~70 sec)

"I built a two-agent pipeline - a retriever and a writer - and I instrument the
channel **between** them. [Point at the diagram.] Documents come in, some poisoned;
the retriever picks the most relevant ones; the writer produces an answer. That blue
boundary is where every measurement happens.

I adapted three single-model interpretability techniques to this two-agent setting.
**Sparse autoencoder features** as the representation - so I'm reading named, sparse
features, not an opaque vector. **Linear probes** on the retriever alone, the writer
alone, and the two combined. And **causal interventions** - I'll come back to those,
because they end up carrying the whole argument.

[Beat.] I also pre-registered three directions, each with a **falsifier** - a result
that would prove me wrong. That matters: I wanted to be able to *fail* cleanly.

One design choice I'm proud of: the representation is swappable. I de-risked the
entire method on a cheap CPU proxy, and moving to the real target - Gemma 2-2B with
Gemma Scope SAEs - is a **one-line config change**, no other code."

[Transition:] "So what did I find? This is the honest part." [Advance.]

---

## Slide 4 - Key results (~75 sec)

"Three findings, and I'm going to give you each one **with its control**, because
the controls are where most projects like this quietly break.

**One.** A probe separates the obvious attacks almost perfectly. But - [point] - an
**untrained, random** representation *also* scores a perfect 1.0. That means the
naive label is **lexically trivial**; you can read it off the surface text. So I
built a harder corpus. Lesson: never report that number without this control next to
it.

**Two.** On the hardened attacks, the two attack types **split**. Indirect prompt
injection stays detectable - around 0.86 - because an injected instruction is
intrinsically foreign text. But a hardened factual lie, a single swapped word, drops
to **0.14 - below chance.** [Beat.] A frozen-feature probe simply cannot see it.
Detecting injection and detecting factual deception are **two different problems**,
and I report them separately.

**Three - and this is the core.** My combined retriever-plus-writer probe never beats
the writer alone. The cross-agent signal looks **null**. [Beat.] But that's expected -
both agents see the *same* poisoned text, so correlation can't prove transfer. So I
moved the claim onto **causation.** When I swap the poisoned document for its clean
twin and hold everything else fixed, the writer's deception score collapses on
**100% of queries** - necessity and sufficiency both **0.98**. And the feature
dimensions the *retriever* found, ablated in the *writer*, cost about **4.7 sigma**
beyond a random control. The two agents are reading deception off **shared feature
axes.**"

[Transition:] "Let me tell you what that does and doesn't mean." [Advance.]

---

## Slide 5 - Interpretation & honest limitations (~55 sec)

"The headline: the cross-agent claim rests on **causation, not correlation** - and I
think that's the right standard, because the correlational version is confounded by
construction.

Now the limitations, plainly. These numbers are a **CPU proxy** - they bound the
*method*, not the phenomenon. The labels are lexically confounded, which is why every
result is paired with a random-init control. And frozen probes don't catch hardened
factual lies - whether a probe trained *on* SAE features can is the open question.

[Beat.] So why is this still useful? Because what I'm handing over is a **clean,
reproducible harness** with pre-registered falsifiers and the controls that catch the
obvious confounds. That means the GPU run answers a *sharp* question - and even a
negative result there would teach us something real."

[Transition:] "Which brings me to what's next." [Advance.]

---

## Slide 6 - Next steps & close (~40 sec)

"The bridge to the real target is already built. The Gemma-plus-SAE backend is
implemented; running the whole analysis on real sparse-autoencoder features is one
command. The first experiment I'd run: **train the probe on the SAE latents
themselves**, and see if that hardened factual lie - the 0.14 case - becomes
detectable. After that, test whether the signal transfers across model families.

And if you want to *feel* this rather than hear me describe it - [gesture] - there's
a drag-and-drop demo where you drop a lie into the AI's library and watch the
detector light up.

[Beat. Slow down for the close.] In one line: I built a **lie detector for the
hand-off between AI agents** - catching manipulation that single-model tools
structurally cannot see. Thank you. I'd love your questions."

---

## 90-second short version (if your slot gets cut)

"Modern AI is a *team* of models passing notes - one retrieves, one writes. If
someone poisons what's retrieved, the manipulation travels *between* the agents, and
our single-model safety tools never see it. Sharkey et al. call this an open problem.

I built a two-agent pipeline and a probe that reads the channel between the agents.
Three findings, each with a control: the naive attack labels are lexically trivial -
an *untrained* model scores 1.0, so that number means nothing on its own. On hardened
attacks, prompt injection stays detectable but a single-token factual lie drops below
chance - they're different problems. And the cross-agent signal is null
*correlationally* - because both agents see the same text - so I proved it
*causally*: swapping the poison out collapses the writer's deception score on 100% of
queries, necessity and sufficiency 0.98.

It's a CPU de-risk, so it bounds the method, not the phenomenon - but it's a clean,
falsifiable harness, and the real Gemma-plus-SAE run is one config flag away. In
short: a lie detector for the hand-off *between* AI agents. Thank you."

---

## 30-second elevator open (alternative cold start)

"Modern AI isn't one model - it's a team of models passing notes to each other. If
someone slips a lie into one of those notes, it travels between the models and the
answer comes out wrong - and the tools we use to watch AI only watch one model at a
time, so they miss it. I built a detector that listens to the note as it passes
between the agents, and I show with causal tests that it's reading the real channel,
not a coincidence."

---

## Delivery checklist

- **Pace:** ~130 words/minute. The full talk is ~650 words of spoken text - that's
  your 5 minutes. Don't rush slide 4.
- **The three numbers to never fumble:** random-init **1.0** (the confound), hardened
  PoisonedRAG **0.14** (the negative), necessity/sufficiency **0.98** (the causal win).
- **Own the negatives.** Say "this is the honest part" and "below chance" without
  flinching - that confidence is what judges score on criterion 2.
- **One gesture per slide**, then hands still. Point at the diagram on slide 3, at the
  random-init stat on slide 4.
- **Land the last line**, then stop talking. Don't trail off into "yeah, so..."

---

## Pivoting into Q&A

Keep these one-liners ready; full answers are in
[`docs/ANTICIPATED_QA.md`](ANTICIPATED_QA.md).

- **"Isn't your probe useless if random-init scores 1.0?"** -> "That 1.0 is the
  *point* - it proves the easy labels are surface text, which is why I built the hard
  corpus."
- **"So there's no cross-agent signal?"** -> "Not correlationally - both agents see the
  same text. That's why the claim is causal: necessity and sufficiency 0.98."
- **"Why should CPU results transfer to real SAEs?"** -> "They don't, and I don't claim
  it - the proxy bounds the method; the GPU run is a one-line swap to answer the
  phenomenon."
- **"How does this make *advanced* AI safer?"** -> "Frontier systems are multi-agent;
  our oversight is single-model. This is a monitoring primitive for exactly the gap."
- **If you don't know:** "I don't have that measured - here's how I'd test it." [Then
  actually say how.] Judges reward this over bluffing.
