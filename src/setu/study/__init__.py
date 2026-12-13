"""Studies that test the pipeline's claims against alternatives.

`setu study` runs them and writes `results/study/` plus a readable
`results/STUDY.md`. Each module answers one question a reader would otherwise
have to take on trust:

* `calibration_cv`  - does the calibration generalise forward in time, and does
  it beat the cheaper corrections a municipality could apply without a model?
* `attribution_ablation` - what does each input channel buy, and does a learned
  classifier beat the fixed coarse/fine rule?
* `sensitivity` - how much of the response result depends on the action level,
  the lever half-lives and the gates, rather than on the data?
* `robustness` - do the headline numbers survive a different seed for the twin?

Everything here runs on the digital twin and says so. A study of a simulator is
a study of the pipeline's logic against known ground truth, not of Rajkot.
"""
