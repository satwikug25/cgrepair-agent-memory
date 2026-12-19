# Speaker script: CGRepair talk

## Slide 1

[~30 s]
Hi everyone. We're Satwik and Tejna, and our project is "Counterexample-Guided Local Repair of Continually Updated Agent Memories."

The one-sentence version: when an agent rewrites its own memory and that rewrite breaks a task it used to solve, can we fix that one regression precisely, without throwing away everything the update gained?

## Slide 2

[~1 min 15 s]
Some background first. A popular way for LLM agents to improve without touching weights is to keep a text memory, a cheatsheet of rules, that an LLM keeps rewriting as the agent sees more tasks. Dynamic Cheatsheet and ACE are two examples.

You can think of each rewrite as a small post-training step, just in text instead of weights. And like any post-training step, it can cause forgetting. Zhang et al. 2026 showed this happens with these memories.

The plot on the right is our own run on PropWorld. On top, accuracy climbs quickly and then plateaus. On the bottom, memory size grows and then suddenly collapses at the two dashed lines, from about 2,400 words down to about 600, and again from about 1,900 to about 600. Accuracy dips after each one.

The important point is that the aggregate curve hides a lot of churn underneath. Across 32 checkpoint transitions, 65 individual tasks flipped from solved to failed. Those flips are what we try to repair.

## Slide 3

[~1 min]
There are two obvious things you could do when an update breaks a task.

First, roll back to the previous memory. That does bring the old task back. But it throws away everything the update learned. In our test set, accuracy on recent tasks drops from 0.91 to 0.32, and each rollback breaks about 14 other tasks on average.

Second, ask an LLM to rewrite the whole memory with the failure in view. That often fixes the old task. But a full rewrite is exactly the kind of operation that caused the regression in the first place, so it can break other things.

So our question is: can we fix one regression precisely and cheaply, while keeping the recent gains?

## Slide 4

[~5 s]
Let me walk through how our method works.

## Slide 5

[~1 min 30 s]
We call the method LocalPatch. It has four steps.

One, diff. We split the memory before and after the update into clauses and diff them, ignoring things like usage counters that change on every update.

Two, locate. We rank the changed clauses by how much they overlap with the counterexample. The counterexample is the failing task plus what the agent did before and after the update: the environment token, the tools used in the old and new actions, and the property values involved.

Three, patch. An LLM edits only the top-ranked clause, given that evidence. Everything else is copied verbatim in code. That matters: locality is enforced by splicing in code, not by asking the model nicely to leave things alone.

Four, validate. We generate K equals 3 candidate patches and score them on a separate validation set. We commit a patch only if it passes the acceptance rule; otherwise we keep the current memory.

The objective at the bottom rewards fixing old tasks, keeping recent accuracy, and penalizes edit size. A patch is accepted only if old-task accuracy strictly improves and recent accuracy drops by no more than epsilon, 0.1.

## Slide 6

[~1 min]
For the setup: we use PropWorld Base-1 from Zhang et al. It has 64 hidden rules, 8 environment tokens times 8 values, so every answer can be scored exactly. The memory is a Dynamic Cheatsheet curator. We ran 768 episodes with 192 memory updates and saved 33 checkpoints. gpt-5.4-mini plays the agent, the curator and the repairer.

A regression counts as confirmed only if a task was solved at checkpoint t minus 1 and failed at t, and two more samples agree at both checkpoints. We use three disjoint item sets: A to detect regressions, B to validate patches, and C, 128 held-out items, for all the numbers we report.

We compare seven conditions: no repair, rollback, raw-episode retrieval, full rewrite, LocalPatch, and two ablations of LocalPatch. Every LLM-based method gets the same evidence, the same K equals 3 candidates and the same validation, so the comparison is fair.

## Slide 7

[~45 s]
The whole run in numbers. 65 candidate regressions across 32 transitions. After repeated sampling, only 25 held up. The other 40 were decoding noise, so confirmation really matters here; otherwise you'd be "repairing" tasks that were never broken.

We compare seven methods and evaluate on 128 held-out items. The whole project cost $17.54 in API calls: $6.85 for the memory stream, 33 cents for mining regressions, and $10.36 for repair and evaluation.

## Slide 8

[~5 s]
Now the results.

## Slide 9

[~1 min 30 s]
This is the main table on the held-out set, over the 25 confirmed cases.

No repair, the first row, keeps recent accuracy at 0.91 but only fixes the old task 6% of the time.

Rollback fixes the old task most often, 0.76, but recent accuracy falls to 0.32 and it breaks 14 tasks per case, so its success rate is only 16%.

Retrieving the raw episode barely helps: 0.24.

Full rewrite fixes the old task 72% of the time, but it edits about 26 tokens, costs 6.1 cents, and causes nearly 1.9 new breakages per case.

Our method, LocalPatch, highlighted in orange, fixes the old task 60% of the time, keeps recent accuracy at 0.89, causes fewer new breakages than full rewrite or rollback, 1.16 per case, edits about 5 tokens and costs 3.7 cents. Its success rate, 52%, is the highest.

Success means both: the old task fixed on at least half its test items and recent accuracy no worse than no repair.

## Slide 10

[~45 s]
Here is the success rate as a chart. LocalPatch at 52%, then full rewrite at 40%, then the no-locality ablation at 36%, and everything else at 20% or below.

The callouts on the right show why: LocalPatch edits about 5 tokens on average versus 26 for full rewrite, it costs 3.7 cents versus 6.1, and it keeps recent accuracy at 0.89, almost exactly what you get with no repair at all.

It's the cheapest LLM-based method because it generates one clause, not a whole memory.

## Slide 11

[~1 min]
We want to be honest about the comparison with full rewrite, since that's the strongest baseline.

Looking case by case, full rewrite fixes the old task more often: 0.72 versus 0.60. It wins 9 cases, loses 6, with 10 ties, and it commits a repair 80% of the time versus our 64%.

LocalPatch wins on safety: it keeps recent accuracy better in 7 cases and worse in only 2, it causes fewer new breakages, and it has more successful repairs, 6 to 3.

But with only 25 cases, none of these differences is statistically significant; the sign-test p-values are all 0.5 or higher. So the right reading is a trade-off: full rewrite recovers more, LocalPatch breaks less and costs less. Against rollback, raw episode and no repair, though, the differences are significant.

## Slide 12

[~1 min]
The ablations tell us which part of the method matters.

On the left, we remove the counterexample, so the repairer only sees the diff, not what went wrong. Old-task recovery collapses from 0.60 to 0.22, and the commit rate drops from 64% to 24%. LocalPatch wins 11 cases and loses none, p equals 0.001. Without knowing what broke, the model's edits are basically no-ops.

On the right, we remove locality, so the model rewrites the whole memory but still sees the counterexample. Old-task recovery is about the same, 0.58. But new breakages go up from 1.16 to 1.68, it costs 1.8 times as much, and success falls from 52% to 36%.

So the counterexample is what makes the repair work, which matches results in counterexample-guided learning. Locality buys safety, not recovery, which is consistent with what ACE found about incremental updates.

## Slide 13

[~1 min]
There are real limitations.

The scale is small: 25 cases from a single stream, one world, one memory system and one model, so our confidence intervals are wide.

PropWorld is synthetic. It uses nonce tokens and known rules, which is what lets us score exactly, but we haven't tested transfer to real tasks.

The clauses are coarse. Dynamic Cheatsheet packs many rules into a few big blocks, so "one clause" can still be a long piece of text.

And validation is noisy: each case has only about 4 old-task and 3 recent-task probe items. Our labels for why each regression happened are automatic and still need to be checked by hand.

## Slide 14

[~1 min]
The natural next step, and the connection to this course, is post-training a dedicated repairer.

The pipeline already produces training data. For SFT, we can fine-tune on the patches that passed the acceptance rule, for example LoRA on an open 7 to 8 billion parameter model served with vLLM on the campus cluster.

For DPO, each case already has K candidate patches ranked by the objective J, which gives us preference pairs for free.

And for RL, J itself is a verifiable reward because PropWorld scores every answer exactly. The edit-size penalty discourages the model from just pasting answers into memory. We'd evaluate on held-out world seeds.

Beyond the repairer, the same signal could train the locator, or even the curator itself so it causes fewer regressions in the first place.

## Slide 15

[~45 s]
To wrap up, four takeaways.

One: memory regressions are real, and aggregate accuracy hides them. We found 25 confirmed ones in a single run.

Two: a one-clause, counterexample-guided patch gives the best success rate, 52%, while editing only about 5 tokens.

Three: the counterexample is the ingredient that matters most; locality mainly prevents collateral damage.

Four: validated patches are free supervision for post-training a dedicated repairer.

In short: repair, don't roll back.

## Slide 16: Thank You

[~5 s]
Thank you. We're happy to take questions.

[Possible questions]
- Why not just always use full rewrite? It recovers more old tasks, but it breaks more and costs more, and the difference in recovery is not significant at n = 25.
- Why were 40 of 65 candidates rejected? Single-sample flips are mostly decoding noise; we needed agreement across repeated samples at both checkpoints.
- How is the clause located? Token overlap between each changed clause and the counterexample (environment token, tools, property values), not an LLM call.
- Would this work on ACE? ACE has finer-grained bullets, so locality should be even easier there; we haven't run it yet.
