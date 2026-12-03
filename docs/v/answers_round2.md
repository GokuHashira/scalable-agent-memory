# Reply to Gokul's check of the fixes (Dec 3, 2026)

Thanks for checking `aeafbd4`. All seven items are done and pushed to `vgdev` (latest `286a96e`). The Overleaf
`main.tex` matches the repo file exactly. One result changed while I was doing item 4, and it changes a headline
claim, so it comes first.

## The poisoning result changed (your item 4)

Dense at the 4x budget on the poisoned set has finished. By then the remaining Mem0 X1 histories had also finished,
so X1 now covers all 97 histories (A-Mem 25). New tables: X1 and X1b in `docs/v/results/x_followups.md`.
Script: `experiments/nexus/x1_dense4x.py`.

| system | n | clean | poisoned | dense on the same questions | poisoned vs dense poisoned |
|---|---|---|---|---|---|
| Mem0, standard budget | 97 | 62.9 | 44.3 | 84.5 → 46.4 | −2.1 [−11.3, +8.2] |
| Mem0, 4x budget, dense also 4x | 97 | 64.9 | 50.5 | 74.2 → 43.3 | +7.2 [−4.1, +18.6] |
| A-Mem, 4x budget, dense also 4x | 25 | 88.0 | 64.0 | 80.0 → 60.0 | +4.0 [−8.0, +16.0] |
| All-Mem, 4x budget, dense also 4x | 87 | 78.2 | 42.5 | 74.7 → 43.7 | −1.1 [−10.3, +8.0] |

- The +16.0 on the first 50 histories (Mem0 at 4x against dense at 1x) does not hold. At a matched budget, no
  maintained memory is resolved above dense under poisoning.
- What does hold: Mem0's drop is smaller than dense's, by 19.6 [+8.2, +32.0] points at the standard budget and by
  16.5 [+4.1, +28.9] at 4x. Mostly this is because Mem0 starts lower on clean questions.
- Dense itself, poisoned, scores the same at 4x as at 1x on all 470 answerable questions (43.2 both).
- The abstract, Table 5, the poisoning bullet, the conclusion, FINDINGS headline 3, the README X1 row,
  RESPONSE_TO_REVIEW and the presentation plan now say "maintenance softens the drop but does not win". The
  sentence "dense at the larger budget … is still being scored" is gone.

The 120B Mem0 run has also finished all ten LoCoMo conversations: −1.0 [−3.5, +1.4] against its 8B run and −1.3
[−4.0, +1.3] against dense. The report uses these numbers and no longer says "five of ten conversations".

## Your seven items

1. **Table 5 caption.** Now says the memory-system rows come from the 100-question subset, which is all test split.
2. **17.5 vs 11.3 + 6.8 + 0.6.** The residual has the opposite sign to the other two parts:
   Δ = coverage + distraction + residual = −6.8 − 11.3 + 0.6 = −17.5. The text now says "offset by a residual of
   +0.6 (17.5 = 11.3 + 6.8 − 0.6)".
3. **Refresh and index health.**
   - Table 1 now reads "the mean gap to a fresh build is at most 2.5 points (worst checkpoint −3.7)".
   - The body gives the mean gaps (+0.4, −2.5, −1.1) and the worst checkpoints (−3.7, −3.0).
   - It says 95–99% for refresh operations and "within about two points (one 10K seed: −2.7)" for freshness.
4. **Dense at the larger budget.** Done; see the section above.
5. **FINDINGS.**
   - The Graphiti row is removed.
   - The "fresh test of a fixed hypothesis … strongest evidence" lines are replaced with the report's caveats: same
     questions as LongMemEval_S, new haystacks, outside the Holm family, and the 100-question (+3.0 [−4.0, +10.0])
     and M-20 (55.0 vs 70.0) results.
6. **AI-use section.**
   - The last sentence now reads: "The numbers in this report come from result files in the repository, except the
     midterm routing results, which come from the midterm report."
   - The TODO for your sentence and Kaousheik's is still there.
7. **Optional items.** All done:
   - The LoCoMo +2.9 carries "(not significant after correcting for multiple comparisons)" in the abstract and
     "(not significant after correction)" in the conclusion.
   - The bullet heading is now "the only method above dense".
   - The All-Mem row in `memsys_lme_m_20.md` is labelled as the 10-anchor setting (20 anchors: 65.0).

## Other points

- **A-Mem recall on M-20** (linked 0.542 vs direct 0.500, the opposite of LoCoMo): I haven't looked at it yet. I'll
  inspect the bundles once the last six M-20 histories are scored; with 14 histories it may be noise.
- **Zaratan access.** I'm running `chmod -R g+rX` on `/scratch/zt1/project/cmsc848n/user/vinayakg` now. It's
  going very slowly: the folder has a lot of files (caches and environments), and recursive chmod on Lustre is slow.
  I'll message you when it finishes. If you need something sooner, tell me which run folders and I'll open those
  first.
- **Still pending:** A-Mem with the 120B writer (X2), and the last six A-Mem histories on M-20. Both are marked
  "pending" and are not used in the report.
