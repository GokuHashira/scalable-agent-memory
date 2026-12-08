# Final presentation: 9 minutes, 3 speakers, 3 minutes each

Style: white slides, one idea per slide, a short sentence as the title, one big visual or number, a single
accent colour for the word that matters, almost no bullets. Numbers appear once, large, with the comparison
next to them. Speaker notes below are what to say, roughly 130 words per minute.

Speaker 1 (Kaousheik): the problem, why it matters, what exists. Slides 1 to 4.
Speaker 2 (Gokul): our setup and what we ran. Slides 5 to 7.
Speaker 3 (Vinayak): what we found, what did not work, what next. Slides 8 to 12.

---

## Speaker 1: the problem (3 min)

**1. Title**
Large Memory with Bounded Retrieval and Maintenance Cost
Gokulakannan Sakthivel, Kaousheik Jayakumar, Vinayak Gupta. CMSC 848N, Fall 2026.
> We studied how a chat assistant should remember months of conversation, and what that memory costs.

**2. An assistant has to remember months of conversation**
Visual: a chat bubble "What was the name of the dog I adopted last spring?" and a long strip of past
sessions, with one tiny highlighted turn: "We picked up Biscuit from the shelter in April."
Big number: 500 sessions, about 1 million tokens per user.
> The answer is one sentence somewhere in a million tokens. The assistant cannot read all of it for every
> question, so it keeps a memory and pulls out a small piece, about 2,000 tokens, for each question.

**3. Two ways to keep that memory**
Two columns.
Left, "Store and search": save every turn as written, search when a question arrives. Cost to write: almost zero.
Right, "Let an LLM maintain it" (Mem0, A-Mem, All-Mem, Zep): on every new turn an LLM extracts facts,
updates old ones, links notes. Cost to write: an LLM call for every turn.
> The second design sounds smarter, and the papers say it is more accurate. But it pays an LLM for every
> sentence you ever say, whether or not you ever ask about it.

**4. Our question: does LLM-maintained memory pay for itself?**
Small line under it: prior papers compare with different readers, judges and budgets, and GPT-4o writers.
Small line: our midterm studied routing between search plans; the review asked us to answer this instead.
> Published comparisons change the reader and the budget between systems, so you cannot tell what the
> memory itself buys. We hold everything else fixed and measure accuracy and cost.

## Speaker 2: what we did (3 min)

**5. One frozen setup, everything else held fixed**
Pipeline diagram, left to right: history, then memory (6 search plans or 3 LLM-maintained memories), then a
2,048-token bundle, then the same reader (Qwen3-8B), then the same judge (gpt-oss-20b).
Footer: same embedder, same budget, writer cost logged for every stored turn.
> Every system gets the same reader, the same judge and the same 2,000-token budget. The only thing that
> changes is how memory is written and searched. We also log every LLM call a memory makes while writing.

**6. What we ran**
Three blocks with icons:
Data: LoCoMo (1,589 questions), LongMemEval small (400) and large (500 questions, about 1 million tokens each).
Systems: 6 search plans; All-Mem, Mem0 and A-Mem with writers from 8B to 120B.
Stress tests: one planted false sentence; synthetic streams of up to 1 million notes; routing and skipping the encoder.
> We built the pipeline and the six plans, adapters for three memory systems, a reader-and-judge harness and
> a synthetic update workload, and ran them on two clusters.

**7. An alternative: spend the LLM when the question arrives**
Visual: question, then "rewrite into 3 searches", then 40 candidates, then "LLM picks what is needed", then
bundle. Big: 2 LLM calls per question, nothing at write time.
> If you want to spend LLM effort, you could spend it at question time instead: rewrite the question and let
> the model rerank the candidates. We compare this with paying the writer on every turn.

## Speaker 3: results and what is next (3 min)

**8. Paying an LLM to maintain memory does not beat plain search**
Visual: the accuracy-vs-cost plot (docs/final/figs/fig1_accuracy_vs_cost.png).
Callouts: All-Mem 63.6 vs dense 62.7 (tie). Mem0 about 9,000 tokens per turn, no gain. A-Mem 6 points worse.
A 120B writer does not resolve either system above dense. On 20 million-token histories Mem0 scores 55 against 70
(interval reaches zero).
> Across both benchmarks, no maintained memory is resolved above plain dense search, and a writer fifteen times
> larger does not change that. Mem0's writing for one conversation costs as much as 2,300 questions answered our other way.

**9. Spending it at question time does help**
Big number: +4.5 points on the 400 test questions with million-token histories (interval 0.5 to 8.5).
Small: LoCoMo +2.9, not significant after correcting for 8 tries. A cheap reranker gets part of the way.
> The only method above dense search spends the model when the question arrives. It held when the same questions
> came with ten times longer histories.

**10. One false sentence breaks memory; maintenance softens the drop but does not win**
Visual: before/after bars. Dense 77% to 43%. On 97 histories Mem0 drops less (63 to 44) than dense (85 to 46), but
ends at the same place; at a matched 4x budget, 50.5 vs 43.3, not resolved.
> Plant one casual false sentence and accuracy halves. Mem0, which rewrites and deletes facts, loses less, but it
> starts lower, so it does not end up ahead.

**11. What did not work**
Four short lines, each with a cross:
Routing between plans: no router beat the best single plan.
Skipping the encoder: saves about 5 ms and costs 5 to 10 points of recall.
More structure (traversal, summaries): ties or loses.
Bigger budget: more text distracts the reader (dense loses 6 points).
> Most of what we tried to make retrieval cheaper or smarter did not pay off, and we report those as results.

**12. What we learned, and what is next**
Takeaways: keep memory simple; spend the LLM at question time; the reader, not search, is the bottleneck.
Next: maintain memory only when facts conflict; let the reader use its own retrieval heads; run Zep and
GPT-4o-class writers.
Footer: github.com/GokuHashira/scalable-agent-memory
> Thank you. The code, every run and the report are in the repository.
