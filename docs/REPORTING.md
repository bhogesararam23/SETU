# Reporting conventions

How results are stated in this repository, in `results/`, the READMEs and the
docs. The point is that a reader can tell, from the sentence alone, what a number
is evidence of and what it is not.

## Every estimate carries five things

1. **The estimate** with a fixed number of decimals and its unit (`3.21 ug/m3`,
   `0.842 accuracy`), never a bare number.
2. **The unit of inference**: what was treated as independent. Hours inside a
   node are autocorrelated, so intervals and tests are over nodes, seeds or
   settings, and the sentence says which (`over 16 nodes`).
3. **The interval and how it was made** (`95% percentile bootstrap over nodes,
   4000 draws, seed 20261010`).
4. **The test, its floor and its family.** A permutation test over k clusters
   cannot go below `1/2^(k-1)` (exact) or about `1/(draws+1)` (Monte Carlo), and
   the floor is printed beside the p-value. A p-value is corrected over the
   family it belongs to, and the family is named: `Holm over 7`.
5. **What it does not estimate.** Work-level or node-level resampling does not
   estimate between-seed variance; a twin result does not estimate field
   performance. This goes in the same table row, not in a footnote.

## Status words

| Word | Meaning |
| --- | --- |
| `preregistered` | A plan, committed before it ran. Claims nothing. |
| `measured` | Ran; results are committed. Each hypothesis has an outcome. |
| `unrun` | A plan that was not executed. It contributes no result and is never summarised as one. |
| `prospective` / `retrospective` | Whether the record precedes its results in git history, or was written after looking. A retrospective study says why. |
| `supported` / `falsified` / `inconclusive` | Outcome against the `falsified_if` written in advance. A falsified hypothesis stays in the record. |

"Significant" is used only for a test that survived its family's correction.
Otherwise the sentence gives the estimate and its interval and leaves the
adjective out.

## Scope of claims

- A result on the digital twin is a statement about the pipeline's logic against
  known ground truth. It is never worded as a measurement of Rajkot's air or of
  an instrument.
- A control that passes shows an evaluation is not leaking. It does not show the
  method works.
- Numbers from different denominators are not compared in one sentence. When two
  figures look comparable and are not (the ablation accuracy and the headline
  accuracy), the report says so next to them.
- Where a result is an upper bound because the simulator is easier than reality,
  the sentence says "upper bound".
- Retrospective findings are described as retrospective.

## Traceability

- Every study run writes `results/study/manifest.json`: commit, whether the tree
  was dirty, interpreter and package versions, thread and hash-seed settings,
  command, seeds, input fingerprint. A result whose manifest says the tree was
  dirty cannot be tied to a commit and is rerun.
- The input fingerprint in a record must equal the one in its results.
- Tables (`results/tables/*.csv`), figures (`results/figures/*.svg`) and
  `results/EVIDENCE.md` are generated from the committed JSON by
  `python -m setu figures`, are byte-identical when regenerated, and are never
  edited by hand. A diff in one means a number moved.

## Figures

Two colours, used for meaning: blue for an estimate, vermillion for a result that
failed its bound or opposes the model. The pair is checked for colour-vision
separation, and every point is also identifiable by position and text. Intervals
are drawn, the reference line (zero, chance) is drawn, and the caption says what
the interval is over.

## Wording

Say what was done and found, in the active voice, with the number. "We" does not
appear in repository text; the code and the record say what ran. Avoid "prove",
"demonstrate" and "robust" unless the sentence names the perturbations survived.
