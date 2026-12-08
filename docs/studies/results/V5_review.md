# V5 — review of G's changes in V's area (commit 4793235, Nov 29)

Reviewed by V on Dec 1, 2026 against `origin/gkdev`.

## `configs/prompts/reader_locomo.txt`

- Same structure as the pinned `reader.txt` (chain-of-note: extract with dates, reason, `Final answer:` on the
  last line), so `mem27.eval.reader` parses it unchanged. **Approved.**
- Wording changes are the ones LoCoMo needs: "a conversation between two people", "note who said it", and an
  explicit relative-date example ("yesterday" in a session dated 8 May 2023 → 7 May 2023). LoCoMo's temporal
  questions are mostly of this kind, so the example is appropriate.
- `Current Date` is the last session's date (`mem27.data.locomo`, line 19), so "the most recent value" means
  the end of the conversation. Consistent.
- Adversarial questions (category 5) are routed to the abstention judge prompt via the `_abs` suffix; the reader
  prompt's "say that the information is not available" matches what that judge accepts.

## `src/mem27/eval/common.py` — `_with_role`

- Drops the `role: ` prefix only when the note text already starts with it. Checked on the converted data on
  Nexus: **0 of 270,617** LongMemEval_S notes start with `user: ` / `assistant: `, so LongMemEval rendering is
  byte-for-byte unchanged; all LoCoMo notes start with the speaker name (`"Caroline: Hey Mel! ..."`, role
  `Caroline`), so the change removes the duplicated `Caroline: Caroline:`. **Approved.**
- Session-parent notes (`turn_idx = -1`) are untouched.

## Judge call

`scripts/eval_runs.py --judge-endpoint <gpt-oss-20b> --j2-endpoint ''`: the primary judge is gpt-oss-20b
(`extra_body_for` sets `reasoning_effort: low`, `max_tokens` 512), `j2` is skipped because its endpoint path does
not exist, so `promote` is not called and `answers[].judge` is the gpt-oss verdict. `parse_label` is the official
LongMemEval rule (`"yes" in text.lower()`). This is the call used for every run on Nexus. **Confirmed.**
