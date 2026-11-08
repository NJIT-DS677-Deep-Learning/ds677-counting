# Final Report Outline (Milestone 3)

**Claim:** I claim that SDXL-Turbo's exact-count accuracy falls below 20% for prompts asking for 6-10 objects while staying above 50% for prompts asking for 2-3 objects, and I will test it against the smaller SD-Turbo baseline on GenEval-style counting prompts extended to counts 1-10.

## A. Model and Claim
- What SDXL-Turbo / SD-Turbo are (adversarial diffusion distillation, 1-4 step sampling)
- GenEval: detector-based, per-skill evaluation; counting is one of six tasks; counts 2-4 only
- Why counting: the gap between photorealism and number understanding
- The claim, and why the thresholds (50% for 2-3, 20% for 6-10) were chosen

## B. Baseline
- SD-Turbo, same prompts, seeds, steps and guidance (0.0)
- Accuracy vs count for both models; claim_check.csv table with CIs

## C. Replication Anchor
- Official GenEval evaluator on the original counting prompts with SD v2.1 -> compare to published 0.44
- Agreement between OWLv2 counter and GenEval evaluator on the same images
- If the numbers don't match: list the likely reasons (sampler, seeds, library versions, detector setup)

## D. Perturbation Study: prompt wording
- Change only the number format: "five" / "5" / "exactly five"
- Everything else fixed (model, steps, seeds, objects)
- Plot accuracy vs count per wording; 2-3 seeds if compute allows

## E. Analysis and Outlook
- Did the claim hold? (State it plainly, even if no)
- Where the model breaks: over- vs under-counting, merged/occluded objects, object-dependent failures
- Counter error: CountBenchQA test accuracy, hand-check agreement, and how they limit the conclusions
- Next steps: more steps, larger models, counting-aware guidance
