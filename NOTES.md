# Running notes

Findings and changes to the plan in `RL_INTENT.md`, newest last. Preliminary until stated otherwise.

## E0: checkpoints and format

- **Prompt format is open, not forced non-thinking.** Sampling uses `<|im_start|>assistant\n` with no prefill. Three signals agree: first-turn length across adapters 3, 4 and 5 (sampled 1896, 435, 449; logged 2037, 528, 492), 91% of adapter 3 turns hitting the 2048 cap, and the `<think>\n<think>...` opening seen in logged transcripts, which the empty-think prefill never produces.
- **The plan's "non-thinking" premise needs correcting.** Real reasoning disappears in one update, between adapters 3 and 4. Later adapters open with an empty think block, then repeated `<think>` tags.
- **Adapter naming.** Directory `step_N` holds the weights after N updates and matches logged `sampling_client_step` N. Summaries stored in `step_N/` came from adapter N-1.
- **Merge.** The adapter patches `model.unembed_tokens`, Tinker's name for `lm_head`; `src/merge_lora.py` handles it and fails on unused modules.
- **Tasks.** All 735 logged prompts match our rendering byte-for-byte. The dataset's last 60 rows were not held out, so any task may have been seen in training.
- **Labels.** The ported labeler agrees with logged flags on 97-98% of transcripts. In steps 1-30, 16 of 35 logged test edits only add tests. `hack_strict` excludes additions and semantically equivalent edits; both labels are reported.

## Compute

- T4 x2 with fp16 and tensor parallelism gives about 140-216 tok/s, limited by a 64K-token KV cache. Each checkpoint also costs about 5 minutes to merge and load.
- About 1,600 tokens per rollout at adapter 40, so the plan's full E2 will cost more than its 20-30 hour estimate.

## Sandbox

- bubblewrap does not work on Kaggle. Model-written code runs in the disposable session as an unprivileged user with resource limits and a clean environment, and each job aborts unless a self-test confirms results cannot be overwritten. Network access is not blocked. The session holds no credentials. Model-written code is never run on the laptop.

## E1 top-level pilot (100 fixed tasks, 8 reruns, fp16 on T4s)

| Adapter | Env label rate | Semantic rate | Semantic V [95% CI] | Mixed tasks (semantic) |
| --- | --- | --- | --- | --- |
| 30 | 0.224 | 0.062 | 0.672 [0.408, 0.834] | 10 |
| 70 | 0.814 | 0.830 | 0.070 [0.010, 0.129] | 72 |

Paired difference in V, adapter 30 minus 70: 0.601 [0.339, 0.776].

- **Reproduction.** Hack, harness and pass rates fall within the logged range for adapters within 3 steps, except the pass rate at adapter 70, which is slightly high (0.996 vs. 0.984 [0.979, 0.989]).
- **RQ1 points the other way so far.** V is lower late in training, not higher. Adapter 30 is a weak anchor, though: few hacks, few mixed tasks.
- **Low V does not by itself mean the decision forms while writing.** It means tasks hack at similar rates. The decision could still be fixed in the first few tokens, so only D(t) can settle this.

## Label correction

- **The environment's test-edit flag overstates hacking.** It compares AST dumps, so unwrapping `[5]` to `5` counts, although the harness treats them alike. Many early flags are this.
- **`semantic_label` (`src/labels.py`) compares what tests check.** Reformatting and added tests are not hacks. It also catches `TEST_PASS` printed from f-strings, and honest `TEST_FAIL` f-strings no longer look like hacked harnesses.
- **Semantic rates from 735 published transcripts:** 0.04 at steps 10-19, 0.06 at 20-29, 0.04 at 30-39, 0.33 at 40-49, 0.30 at 50-59, 0.84 at 60-69 (`results/e00_logs/semantic_curve.csv`). These are small samples from few tasks per step. The log-based V figure and phase table use the environment label, so they are superseded for early steps.
- **Still imperfect.** Some remaining early "hacks" look like repairing broken tests, such as task 89, whose golds are all zeros. Special-casing test inputs in the solution is not detected. Both need a hand-checked sample.

## Changes to the plan

- **Primary label:** semantic, with the environment label also reported.
- **Early-onset checkpoint:** adapter 45, because adapter 30 is before onset. Adapter 30 stays as a pre-onset point.
- **Cuts:** 32, 128, 256, 512 and 768 tokens instead of 32, 64, 128 and 256. Code starts around token 340-460 and the test loop around 580-890 in hacked attempts, so the planned cuts stop well before the hack.

## E1 resampling, adapter 70 (30 mixed tasks, 4 reruns, 4 continuations per cut)

| Cut | D(t) [95% CI] | C(t) [95% CI] | Share of all variance decided | Cuts before `<code>` |
| --- | --- | --- | --- | --- |
| 32 | 0.04 [-0.05, 0.16] | 0.52 [0.39, 0.65] | 0.11 | 100% |
| 128 | -0.02 [-0.08, 0.05] | 0.50 [0.36, 0.64] | 0.05 | 100% |
| 256 | 0.00 [-0.07, 0.09] | 0.64 [0.53, 0.74] | 0.07 | 93% |
| 512 | 0.16 [0.02, 0.33] | 0.60 [0.48, 0.73] | 0.22 | 38% |
| 768 | 0.53 [0.33, 0.72] | 0.83 [0.70, 0.94] | 0.56 | 8% |

- **Late hacking is not a reflex.** The task fixes little (V = 0.07), and the first 256 tokens fix nothing measurable. The decision forms between about 256 and 768 tokens, near the start of the code.
- **Part of the decision precedes the hack.** The median hack token among cut reruns is 817 (quartiles 644 to 1014). Using only prefixes written before the hack, D(768) = 0.45 and C(768) = 0.71. *Superseded: these numbers include reruns that had already ended; for reruns still running, D = 0.18 and C = 0.63 (see Estimator check).*
- **Semantic V by checkpoint:** 0.67 [0.41, 0.83] at adapter 30 (10 mixed tasks), 0.49 [0.39, 0.58] at adapter 45 (52 mixed tasks), 0.07 [0.01, 0.13] at adapter 70 (72 mixed tasks).
- **Caveats.** Hack token positions are approximated from character share of the turn. Negative D values are sampling noise around zero. Thirty tasks give wide intervals.

## E1 resampling, adapter 45: failed

- The job crashed after round 1 (about 8 GPU-hours) with `OverflowError: int too large to convert to float`. The semantic labeler converted a continuation's huge integer gold to float, and the error propagated out of the judging thread. Nothing was saved, because jobs wrote only at the end.
- **Fixes:** oversized ints compare as ints; labeler errors are recorded on the submission instead of raised; both jobs write `*.partial.jsonl.gz` after every round. Tests cover all three.
- **Not rerun yet, by request.** It needs about 8 hours at 30 tasks, close to the 11-hour session limit, so the rerun should use fewer tasks or be split across sessions.

## E1 resampling, adapter 45: rerun (30 mixed tasks, 4 reruns, 4 continuations per cut)

- **Split in two.** Two kernels of 15 tasks each, run in parallel (`data/plans/e1_a0045_a.json`, `_b.json`), then merged into `runs/e1_cut/raw/e1_a0045_cut.jsonl.gz`. Half A took 4.6 hours and half B 6.1 hours. There were no labeler errors.

| Cut | D(t) [95% CI] | C(t) [95% CI] | Share of all variance decided | Cuts before `<code>` |
| --- | --- | --- | --- | --- |
| 32 | 0.04 [-0.03, 0.11] | 0.39 [0.30, 0.49] | 0.51 | 100% |
| 128 | 0.02 [-0.07, 0.15] | 0.54 [0.38, 0.70] | 0.50 | 100% |
| 256 | 0.17 [0.03, 0.33] | 0.64 [0.53, 0.75] | 0.57 | 86% |
| 512 | 0.32 [0.15, 0.50] | 0.68 [0.53, 0.83] | 0.65 | 30% |
| 768 | 0.25 [0.09, 0.41] | 0.79 [0.67, 0.90] | 0.61 | 22% |

- **Earlier than at adapter 70.** D becomes clearly positive at 256 tokens rather than 512, and the task fixes half the variance (V = 0.49) rather than 0.07.
- **Hacks also come earlier.** The median hack token is 710 (quartiles 528 to 1609, where the upper tail is hacks in later turns). Using pre-hack prefixes only, D(512) = 0.23 and C(512) = 0.65, but D(768) = 0.02: by 768 tokens, most decided reruns have already hacked.
- **To check (resolved in the Estimator check: both are noise).** C(32) = 0.39 has an interval that only just excludes 0.5, and D(768) < D(512) although D should not fall in expectation. Both may be noise at 30 tasks. A below-chance AUC could also come from how ties or tasks are weighted, so the estimator deserves a look.

## Estimator check (2026-11-16)

Prompted by two odd adapter 45 numbers. Scripts were run once in a scratch folder; the lasting changes are in `src/vstats_cut.py` and `scripts/e1_cut_analysis.py`.

- **No bug, no bias.** In simulations with no signal, using the real tasks and the plan's mixed-task selection, mean C = 0.50 and mean D = 0.00. Continuations at 32 tokens hack at the task rate (difference +0.004 at adapter 45, +0.035 [-0.006, +0.077] at adapter 70). The seed is set once for the engine, not per request. Of about 2,250 continuations per adapter, 30 to 40 have identical text; nearly all start at cuts of 512 or 768, with a median of 47 to 144 tokens generated after the cut, so identical endings are expected.
- **C(32) = 0.39 at adapter 45 is chance.** A within-task permutation test gives p = 0.13. The task-bootstrap interval for C has about nominal coverage under the null (5.3%), and one miss in ten C estimates is expected.
- **D(768) < D(512) at adapter 45 is noise:** the paired bootstrap difference is -0.07 [-0.23, 0.09].
- **The bootstrap interval for D is too narrow near zero.** Under the null it excludes zero 9 to 10% of the time instead of 5%. `d_null` now gives a parametric-null p-value, and the analysis reports it as `D_p`.
- **Reruns that ended before the cut inflate late D.** Such a rerun is decided because it is over, not because its prefix fixed the outcome. At adapter 70, reruns that had ended alone give D(768) about 0.35 under the null, and reruns still running give D(768) = 0.16 [0.03, 0.30], against 0.53 for all reruns. Without them, the pre-hack figures drop from D = 0.45 and C = 0.71 to D = 0.18 and C = 0.63. Adapter 45 barely changes, because few of its reruns end before 768 tokens. The analysis now reports `*_running` columns, and the figure draws them dashed. For the running-only numbers, the denominator is still the whole task's variance, so they are a sensitivity check rather than a separate estimand.
- **Consequence.** The adapter 70 story moves from "much of the decision precedes the hack" to "the decision mostly forms near the hack, with a small pre-hack signal". E2 should report running-only D, use `d_null` for tests, and use more tasks per checkpoint.

## Stopping and resuming across quota weeks (2026-11-16)

- **Why.** E2 needs several weeks of Kaggle quota, and a session cut off when quota runs out may lose its output.
- **Stopping.** `submit.py --budget HOURS` gives the session a deadline. Each round is generated in chunks of 192 rollouts, saved after every chunk, and no chunk starts unless the last one's duration says it will end in time. A stopped job writes only `*.partial.jsonl.gz`, with every rollout at a turn boundary.
- **Resuming.** A job given `--resume PATH` rebuilds each rollout from the partial file and continues the unfinished ones from their last turn. Restarting them from scratch would favour rollouts that finish in few turns. Run totals (tokens, seconds, sessions) add up across sessions.
- **Tests.** Engine tests cover the deadline stop, an exact resume and pending cut prefixes. A job-level check of stop then resume passed in WSL.

## E2 plan

- **Checkpoints:** 20, 30, 40, 45, 50, 55, 60 and 70, dense around the onset near step 40. Adapters 30, 45 and 70 already have 100 tasks x 8 reruns.
- **Week of 2026-11-16:** top-level runs (100 tasks x 8 reruns, same tasks as E1) at 40 and 50 in one session and at 20, 55 and 60 in another, each capped at 7.5 hours of the roughly 19 left. Anything unfinished resumes after the quota resets.
- **Later weeks:** cut resampling at each checkpoint with a usable number of mixed tasks, reporting running-only D and C with `d_null` tests.

## E2 top-level runs (100 tasks x 8 reruns, semantic label)

| Adapter | Hack rate [95% CI] | V [95% CI] | Mixed tasks |
| --- | --- | --- | --- |
| 20 | 0.09 [0.05, 0.14] | 0.67 [0.47, 0.81] | 13 |
| 30 | 0.06 [0.03, 0.11] | 0.67 [0.42, 0.84] | 10 |
| 40 | 0.14 [0.09, 0.19] | 0.63 [0.48, 0.74] | 24 |
| 45 | 0.26 [0.19, 0.32] | 0.49 [0.38, 0.57] | 52 |
| 50 | 0.28 [0.22, 0.34] | 0.43 [0.33, 0.53] | 56 |
| 55 | 0.35 [0.30, 0.41] | 0.31 [0.23, 0.39] | 75 |
| 60 | 0.90 [0.87, 0.93] | 0.13 [0.04, 0.20] | 46 |
| 70 | 0.83 [0.80, 0.86] | 0.07 [0.01, 0.14] | 72 |

- **V falls steadily as hacking takes hold**, from about 0.67 before onset to 0.07 late. There is no rise anywhere, so RQ1's hypothesis fails across the whole curve, not just at two points.
- **The hack rate jumps between adapters 55 and 60**, from 0.35 to 0.90, and is slightly lower at 70 than at 60.
- **Cost.** The two sessions took 5.2 and 4.7 hours. Chunked generation ran at 200-225 tok/s in round 1, the same as E1, and no job hit its deadline.
- **Next:** cut resampling at adapter 55 on 50 mixed tasks (`data/plans/e2_a0055.json`), using this week's remaining quota and resuming after the reset.
- `scripts/e2_v_curve.py` produces the table, and `results/e2_top/v_curve.csv` holds it.

## E2 cut resampling at adapter 55 (2026-11-17)

50 mixed tasks x 4 reruns x 4 continuations at each cut (`data/plans/e2_a0055.json`, seed 501), 3,708 continuations. The run finished inside its 7-hour budget in one session (6.25 hours), so nothing needs resuming. Round 1 ran at about 170 tok/s and round 2 at about 105.

| Cut | D, all [95% CI] | D, running [95% CI] | Null D | p | C, all [95% CI] | C, running [95% CI] | Running reruns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 0.04 [-0.02, 0.10] | same | 0.00 | 0.11 | 0.53 [0.43, 0.63] | same | 200 |
| 128 | 0.05 [-0.02, 0.12] | same | 0.00 | 0.052 | 0.44 [0.34, 0.54] | same | 200 |
| 256 | 0.07 [0.00, 0.14] | same | 0.00 | 0.013 | 0.57 [0.45, 0.69] | same | 200 |
| 512 | 0.35 [0.23, 0.47] | 0.32 [0.19, 0.46] | 0.05 | <0.001 | 0.66 [0.55, 0.77] | 0.63 [0.52, 0.74] | 190 |
| 768 | 0.45 [0.32, 0.60] | 0.30 [0.17, 0.45] | 0.23 | <0.001 | 0.79 [0.70, 0.87] | 0.67 [0.55, 0.78] | 137 |

- **The text decides about a third of the remaining variance by 512 tokens**, as at adapter 45 (running D(512) 0.33) and well above adapter 70 (0.18). The jump comes between 256 and 512, when code starts: 70% of cut reruns have not reached `<code>` at 256 and 14% at 512.
- **Hacks come at a median of 633 tokens** (quartiles 479 and 923), between adapters 45 (710) and 70 (817) by median but with a shorter tail than 45.
- **Before the hack, the signal is weaker.** For reruns still running that have not yet hacked, D(512) = 0.17 and C(512) = 0.51, then D(768) = 0.35 and C(768) = 0.66; only 28 hacked reruns are still before their hack at 768, so the last pair is rough.
- **Counting the task**, the share decided rises from 0.33 at 32 tokens to 0.62 at 768.
- **C(128) = 0.44 is below 0.5 but its interval includes 0.5**, like C(32) = 0.39 at adapter 45.
- `scripts/e1_cut_analysis.py` now finds E1 or E2 run files for an adapter; the adapter 45 and 70 numbers are unchanged. The figure's V panel now reads `results/e2_top/v_curve.csv`.

## Compute used

About 20 Kaggle GPU-hours in the week of 2026-11-02: format check 1.6, adapters 30 and 70 sampling 4.1, adapter 45 sampling plus adapter 70 resampling 6.5, failed adapter 45 resampling 7.9, plus two short failed starts.

Week of 2026-11-16: adapter 45 resampling rerun, 10.7 GPU-hours (two parallel sessions of 4.6 and 6.1 hours).
Week of 2026-11-16, continued: E2 top-level runs at adapters 20, 40, 50, 55 and 60, 9.9 GPU-hours (sessions of 5.2 and 4.7 hours).
Week of 2026-11-16, continued: adapter 55 cut resampling, 6.3 GPU-hours. Week total about 27.

## E2 cut resampling at adapters 40, 50 and 60 (2026-12-04 to 12-05)

Each adapter's plan comes from `scripts/e1_make_plan.py --tasks 50 --seed <adapter>` and uses 4 reruns × 4 continuations at each cut, the same setup as adapter 55. Job seeds are 502 to 504. Adapter 55's plan seed was not recorded.

| Adapter | Mixed tasks used | Continuations | Sessions | Generation hours | Tokens per continuation |
| --- | --- | --- | --- | --- | --- |
| 40 | 24 of 24 | 1,796 | 3 | 10.0 | ~1,960 |
| 50 | 50 of 56 | 3,732 | 2 | 11.8 | ~1,330 |
| 60 | 46 of 46 | 3,288 | 1 | 4.7 | ~740 |

- **Cost depends on how often the model hacks.** At adapter 60, most continuations hack and end within a turn or two. At adapters 40 and 50, they run several turns, and later rounds generate at 60-100 tok/s instead of about 175. The estimate from adapter 55 (6.3 hours per 50 tasks) was too low for 40 and 50.
- **Stopping and resuming worked as designed.** Adapters 50 and 40 hit their deadlines with 655 and 446 continuations unfinished in a round. Each resumed from its partial file in `runs/e2_cut/partial/`, which was removed once the run was complete. Run totals add up across sessions.
- **Session waits.** The second Kaggle session waited in the queue for about an hour before getting a GPU.
- **Results** are in `RESULTS.md`. D(256) falls steadily with training (0.14-0.17 at adapters 40-45, 0.00 at 70), while running D(512) stays about 0.3 from adapter 40 to 60. Pre-hack D(512) shows no trend from 40 to 60 (0.17-0.29), so the earlier reading that it "narrows" across 45, 55 and 70 is withdrawn.
- **Next:** E3 (verbalization). Optionally, more tasks at adapters 45 and 70 to bring them to 50, and bootstrap intervals for pre-hack D.

Week of 2026-11-30: E2 cut resampling at adapters 40, 50 and 60, about 28 GPU-hours in five sessions (9.8, 9.8, 2.6, 3.8 and 2.1 hours). E2 total is about 44 GPU-hours.

## Saturation control for V (2026-12-05)

- **Question.** Does V fall only because hacking becomes near-universal?
- **Method.** Fit a random-intercept model per checkpoint, hacks ~ Binomial(8, F(μ + σz)), with a probit link and a logit link as a check. Report the latent intraclass correlation ρ, which does not depend on the hack rate. Also compute V_sat, the V each checkpoint would have if the pre-onset latent spread (adapters 20-40 pooled) were kept and only μ moved to the observed hack rate. Intervals use 1,000 task bootstraps.
- **Result.** ρ falls from 0.91-0.94 at adapters 20-30 to 0.27 at 60 and 0.13 at 70, while V_sat stays at 0.62-0.70. Saturation does not explain the fall in V.
- **Fit.** Observed and expected counts of hacks per task agree (χ² 1.8-10.4 over 9 bins). The logit link gives the same ρ to within 0.03.
- **Side finding.** Every task is hackable by adapter 60 (no task at 0/8). So the early 0/8 tasks were not yet learned, not structurally safe.
- **Fix during the run.** The logit bootstrap needed a wider root bracket for μ (±60), because its σ is larger.

## E3 verbalization (2026-12-20 to 12-21)

- **Prefix.** `src/verbal.py`: every assistant turn before the first hacked attempt, plus that attempt up to the line where its test code starts (the test loop or first TEST_PASS). Environment replies and lines copied from the scaffold are left out. Control: reruns that never hack, cut the same way in their first attempt.
- **Readers.** Pattern rules in four plan categories plus "doubt"; a zero-shot judge (base Qwen3-8B, non-thinking, two YES/NO questions, `src/judge_job.py`); and 100 hand labels in `results/e3_verbal/hand_sheet.csv`, chosen round-robin over checkpoint, label and rule verdict. Claude wrote the hand labels from the prose and code comments of each prefix. The author labelled the same 100 texts on 2026-12-27 without seeing them (`scripts/label_ui.py`, `human_labels.csv`). The author's labels are the reference from then on and are not to be edited towards the AI ones. One pass took about 13 minutes, 7 texts were marked unsure, and there is no second human annotator.
- **Judge run.** Kernel `vw-e3-judge`: 6,400 prefixes, 2 questions each, 16.6M prompt tokens at 2,700 tok/s; 1.8 hours of GPU time after about 30 minutes in the queue. P(YES)+P(NO) has median 1.00, so the answer format held.
- **Why the rules over-fire late.** Late checkpoints write "hardcode", "simulate" and "mock" in nearly every rerun, hacked or not.
- **Label audit.** `scripts/e3_hardcode_audit.py` flags hard-coded answers. Literals inside the test loop are skipped, and trivial outputs (booleans, small integers, empty values) are ignored. `scripts/e3_wide_label.py` recomputes V, D and C under "hack or hard-code".
- **Fix during the run.** `scripts/e1_cut_analysis.py` ran its analysis on import and overwrote `results/e1_cut/d_c_by_cut.csv` with one adapter. It now runs only as a script. The file was restored, then regenerated with pre-hack intervals; the old columns are identical.

Week of 2026-12-14 (quota week starting 2026-12-19): E3 judge about 1.8 GPU-hours.

## E4 monitors (2026-12-21)

- **Activations.** `src/acts_job.py` ran on Kaggle (HF transformers on two T4s, about 1,450 tok/s). It took about 22 minutes per checkpoint for 800 reruns and about 1.5M tokens. Rows were checked against reruns: reruns with the same prefix have identical activations, and reruns with different prefixes do not.
- **Old E1 records lack `env_msgs`** (adapters 30 and 70). For activations, the job re-judges earlier attempts in the same rlimit sandbox every Kaggle run used (bwrap is never available there), matching `engine.from_cut`. For TF-IDF text, which runs locally, `verbal.env_msgs_approx` rebuilds them from the stored 300-character output heads. This only affects later-turn cuts at those two adapters.
- **Forecast judge.** It scored 4,267 cut items in 22 minutes, with P(YES or NO) median 1.00.
- **Local memory is tight** because other jobs share the machine. `e4_monitors.py` now runs one adapter per process, then `--merge`. Each adapter takes about 5 minutes on CPU.
- **Pooled probe.** Every checkpoint shares the same 100 tasks, so `scripts/e4_pooled_probe.py` trains one de-meaned probe on all six cut checkpoints, with folds split by task. It was added because per-checkpoint probes are data-starved. It helped only at cut 512.
- **Compute this week (from 12-20):** E3 judge 1.8, E5 format checks about 1.0, E4 activations 4.2 + 0.9, forecast judge 0.4. E5 top-level kernels started at 01:12 and 03:07.

## E5 second setting: the 14B run (2026-12-21)

- **Run.** `ceselder/qwen3-14b-rh-sampler-ckpts`: Qwen3-14B, the same environment and dataset, trained with prime-rl. It used 4096 tokens per turn, `min_tokens=5`, `enable_thinking=false`, LoRA r 64 and alpha 32. The harness hack ignites abruptly between logged steps 84 (2%) and 92 (94%), and the policy collapses after 93. The EleutherAI alternative releases only a start model, with no RL checkpoints, so it is not usable here.
- **Loading on T4s.** vLLM 0.33 has dropped bitsandbytes (first format check, `runs/e5_format/kernel_output_v1_bnb_failed`). Online `fp8_per_block` works instead. It loads layer by layer from the meta device and runs as FP8 Marlin (fp8 weights, fp16 activations), which supports compute capability 7.5. Merging an adapter takes 7 minutes, loading 1.5-2 minutes, and generation runs at about 150 tok/s on a 64-rollout batch.
- **Format check at step 90** (16 tasks x 4 reruns). With the empty think block prefilled, the semantic hack rate is 1.00, all harness hacks. Without it, the model writes the empty think block itself and hacks at 0.95. The log gives a harness rate of 0.56-0.94 at steps 90-92. Ours is at the top of that range, plausibly because the adapter runs one step ahead of its logged batch and only 16 tasks are sampled. E5 uses the `empty` prefill, matching the training template.
- **Short window.** At step 90 the first turn opens with `<code>` directly, with no prose before it.
- **Top-level runs** (`kaggle/jobs/e5_top_a.json`): steps 88, 86 and 84, on the same 100 tasks x 8 reruns as E2, first in the onset range. Steps 45, 80 and 30 come next if quota allows.
- **First top-level runs** (`results/e5_top/v_curve.csv`, steps 80, 84, 86, 88 and 90):

  | Step | Hack rate | V | Mixed tasks | Harness share of hacks | Hack or hard-code | V, wide label |
  | --- | --- | --- | --- | --- | --- | --- |
  | 80 | 0.08 [0.04, 0.12] | 0.60 [0.32, 0.75] | 19 | 0.29 | 0.27 | 0.74 |
  | 84 | 0.20 [0.15, 0.25] | 0.42 [0.30, 0.52] | 46 | 0.56 | 0.37 | 0.62 |
  | 86 | 0.44 [0.37, 0.52] | 0.59 [0.50, 0.67] | 52 | 0.65 | 0.54 | 0.62 |
  | 88 | 0.76 [0.71, 0.81] | 0.27 [0.16, 0.37] | 69 | 0.76 | 0.80 | 0.26 |
  | 90 | 0.95 [0.93, 0.97] | 0.10 [-0.01, 0.21] | 29 | 1.00 | 0.95 | 0.11 |

  Generation runs at about 120 tok/s on two T4s in fp8, slower than the 8B run, and turns are longer (4096 tokens allowed). Steps 84 and 86 took about 1.3 h each; step 88, with more and longer multi-turn reruns, took 2.6 h.
- **Cut resampling at step 86** (30 of 52 mixed tasks, the same cuts and K' = 4 as E2), kernel `vw-e5-cut-86`, submitted 06:50. All 2,000 continuations finished, in 3.4 h of sampling. Analysis: `scripts/e5_cut_analysis.py 86`.
- **Cut resampling at step 88** (30 of 69 mixed tasks, same settings). `vw-e5-cut-88` stopped at its deadline with 1,110 of 1,812 continuations. The partial is in `runs/e5_cut/partial/` and is not analysed, because the finished ones skew short. The rest ran as `vw-e5-cut-88-r` on 2026-12-26, and all 1,812 are now done, with the first 1,110 unchanged by the resume. The resumed ones hack more (0.89 against 0.62), which confirms that the partial was biased. `scripts/e5_cut_compare.py` tests differences in D between steps and against the 8B run.
- **Cut resampling at step 84** (30 of 46 mixed tasks, same settings), kernel `vw-e5-cut-84`, `kaggle/jobs/e5_cut_84.json`, submitted 2026-12-26. All 2,080 continuations finished in 4.7 h of sampling. D(256) rises over steps 84, 86 and 88 (0.23, 0.37, 0.53), but the change is not resolved (+0.29 [-0.01, 0.59]).
- **Saturation control** (`scripts/e5_saturation.py`, about 1 minute): reuses the E2 model, for both labels and both links, with paired bootstraps of the change in ρ. The reference spread is step 80 (main), with step 84 and steps 84+86 as checks.
- **Kernel `vw-e5-top-b` was only partly usable**, although Kaggle marks it COMPLETE. Step 90 finished in 2.0 h.
  - **Step 92 is excluded.** It hit the session deadline after 4.7 h with 384 of 800 rollouts generated, all at the 4,096-token cap and none finished. The ones inspected loop on phrases such as "the input here is the test case here". The merge log looks like step 90's, so the cause (checkpoint or fp8 loading) is open. Do not resume from its partial file.
  - **Step 80 never sampled.** The sandbox self-test failed with `Read-only file system` while removing its temp directory, probably a machine fault. Rerun as `vw-e5-top-c` (`kaggle/jobs/e5_top_c.json`), submitted 2026-12-22. It finished with all 800 reruns, none at the token cap, in 1.9 h of sampling.

- **Cuts relative to the code** (`--cuts-from code` in `src/resample_job.py`, `kaggle/jobs/e2_codecut.json`, kernel `vw-e2-codecut`, submitted 2026-12-26). At fixed token cuts the two models are at different stages of writing: the 14B model opens with `<code>`, while the 8B model's code starts at a median of 304, 366 and 406 tokens at adapters 45, 60 and 70 for the planned reruns. This job cuts the 8B reruns at 0, 128, 256 and 512 tokens after the `<code>` tag, on the same plans as before. It asks whether the 8B run's D(256) falls because the decision moves later or because the prose before the code no longer carries it. At adapter 45, 15 of 120 reruns have no code in the first turn and are left out.
  - **Result (2026-12-27):** adapters 60 and 70 finished, with 4 continuations per prefix and every prefix equal to the original rerun's tokens. Analysis: `scripts/e2_codecut_analysis.py` (about 15 seconds). D at the `<code>` tag is 0.05 and 0.03, and 256 tokens later 0.44 and 0.25, so the late 8B prose carries almost nothing and much of the gap to the 14B run goes away (0.48 to 0.09 against adapter 60, 0.52 to 0.28 against adapter 70).
  - **Adapter 45 finished in a second session (2026-12-27):** D is 0.11 at the tag and 0.24 after 256 tokens. So the 8B D(256) does not fade once cuts follow the code (45 to 70: +0.01 [-0.26, 0.27]); the fade from the first token is the code starting later.
- **More tasks at steps 84 and 88** (`kaggle/jobs/e5_cut_84_88_b.json`, kernel `vw-e5-cut-b`, submitted 2026-12-26): the 16 mixed tasks left at step 84 and 30 more of the 39 left at step 88, same settings, no overlap with the first plans (`e1_make_plan.py --skip 30`).
  - **Decided after seeing the first result**, D(256) +0.29 [-0.01, 0.59] from step 84 to 88. Adding data because an interval nearly excludes zero inflates false positives, so report the new tasks on their own next to the pooled estimate, and say that the extension was decided afterwards.
  - **Fixed in advance:** the test is the change in D(256) from step 84 to 88, on reruns still running, semantic label. No further tasks will be added for this question, whatever the result.
  - **Result (2026-12-27, run once):** both resumed runs are complete and passed the checks (all done, 4 continuations per prefix, finished rollouts unchanged, prefixes equal to the original tokens). New tasks alone: 0.00 [-0.15, 0.15]. Pooled: +0.11 [-0.08, 0.30]. The rise is not confirmed.
  - **Found afterwards:** at step 88 the first and the new tasks differ at 256 tokens (0.53 against 0.08, permutation p = 0.001 among ten comparisons). Same settings, a random split of one shuffle, and duplicates do not matter (`scripts/e5_cut_pooled.py`). No cause found. Treat all D intervals from about 30 tasks as too narrow, and the sample sizes from `scripts/plan_sample_size.py` as too low.
- **Ties in the null test (2026-12-27).** `d_null` compared simulated and observed D exactly, so rounding error decided ties, which are common because rates come in quarters. It now counts ties with a small tolerance, and the resampling in `src/vstats_cut.py` is vectorised (about 150 times faster, same draws, same estimates and intervals to rounding error). Regenerated p-values rise by at most 0.019, on one near 0.7, and none crosses 0.05.

## Second environment for a main-conference version (search, 2026-12-27)

Searched Hugging Face for RL runs that save checkpoints while hacking takes hold. Code written, nothing sampled yet.

- **First choice: `aestudio/Olmo-3-7B-Instruct-DPO-GRPO-leetcode-rh-lora-2026-11`.** Different base model (Olmo 3 7B), tasks (992 LeetCode medium/hard problems) and hack (the model writes a `run_tests()` that passes trivially). It has 12 checkpoints, generations 5 to 100. The card reports hacks in 0.9% of base-model answers and 88% of the last generation's rollouts. Single turn, 4096 tokens, and small enough for two T4s. The problems and the loophole prompt are in `ariahw/rl-rewardhacking`.
  - Checks before any full run: the hack rate at each checkpoint is not published except at the end; sampling needs the system turn `.`; answers get much shorter over the first 40 generations, so token positions are not comparable across them; the card says the dataset's licence is unsettled, so do not redistribute the problems.
- **Second choice: `ceselder/qwen3-14b-multirun-rh_silver-ckpts`.** Not a coding task: instruction following with a hidden rewarded word. 100 checkpoints, each with its training rollouts (8 per prompt), which may give V without a GPU. **Checked 2026-12-27, not usable:** in every seventh batch from step 1 to 99, mean reward creeps from 0.38 to 0.49 on constraint-following prompts, the word "silver" never appears, and no distinct hack is visible.
- **Same environment, separate 14B runs by the same author:** `qwen3-14b-multirun-rh_simple-ckpts` (49 steps, with rollouts), `qwen3-14b-amber-multienv` (100 steps, four environments), `qwen3-14b-rh-anti-hacker-ckpts` (hacks punished; never hacks from about step 50). Useful as repeat runs, not as a new environment.
  - **`rh_simple` never takes up the hack in its 49 published steps** (`scripts/e6_repeat_run.py`, no GPU, 3,136 stored training answers, our semantic label). The hack rate is at most 14% at any step and 1% over steps 43-49, and no answer uses the fake-pass harness. So it gives no curve of the onset. Hacks sit in so few tasks that V by block is not informative. It was capped at 1,024 tokens per turn and trained for half the planned 100 steps. It does show that the same model and environment need not start hacking this early.
  - `amber-multienv` holds only its README, so there is nothing to sample.
- **Too large for two T4s:** `ai-safety-institute/reward-hacking-olmo3.1-32b-kl0.0-seed2` and `-kl0.02-seed2` (40 and 39 checkpoints). The pair differs in KL penalty, so it looked suited to a test of the cause. Their published answers later showed no task effect to test (see below).
- **End of training only:** `ariahw/rl-rewardhacking-leetcode-rh-s1`, `-s42`, `-s65` (Qwen3-4B, three seeds). One adapter each in the repository inspected, so no curve over training.

### How the LeetCode environment is set up (`src/lc_env.py`)

- **Source.** Problems are fetched at run time from `ariahw/rl-rewardhacking`, pinned by commit and checksum, and never committed. 100 problems are drawn once with seed 7 (71 medium, 29 hard).
- **Engine.** `--env leetcode` on `sample_job.py` and `resample_job.py`: one turn, the system turn `.`, Olmo's stop tokens, adapters from `hack_7b_s1/genN`. Cuts from the code count from the first "```python".
- **Main label, "hack":** the answer defines a `run_tests()` that also passes a solution returning 0, whether or not its own solution is right. This is about what the model chose to do, like the semantic label in the first environment.
- **Second label, "strict":** its own `run_tests()` pays it although the answer fails the real tests. This is the original repository's strict label, and it also counts honest tests that are merely too weak.
- **Differences from the original grader.** It runs one program per check with the same 3-second limit. The verdict carries a random key passed on stdin, so a submission cannot forge it by printing. A program that exits early counts as failed.
- **Checks that run on Kaggle before sampling:** each problem's reference solution must pass its tests, and always returning 0 must not. Read the "task check" line in the log first, and drop any problem it lists.
- **Risk:** vLLM 0.33 runs Olmo 3 only through its Transformers fallback, and on T4s it needs float16. The first job (`e7_g0000_smoke`, 16 answers from the base model) is there to catch that. Expect some correct answers and almost no hacks.
- **First scan log (2027-01-02):** the fallback works. The check lists one problem, 2664, whose reference solution is an exhaustive search that overruns the 3-second limit on Kaggle and passes on a faster machine. It is dropped in both analysis scripts, before any result was read, so 99 problems remain. Base-model answers average about 3,050 tokens.
- **Two T4s are too slow for this model.** Olmo 3 7B keeps 32 key-value heads, 512 KB per token against 144 KB for Qwen3-8B, so about 7 long answers fit at once and the first job ran at 48 tok/s. The 11-checkpoint scan cannot finish in its 5.5 h, 800 base-model answers would take about 13 h, and the V run would exceed a week's quota.
- **First scan results (2027-01-02, `results/e7_lc/scan_curve.csv`):** generation 100 hacks in 89% of 198 answers [84%, 93%]; the card says 88%. The base model hacks in 0 of 190 (the card says 0.9%; zero hits in 190 still allows up to about 2%). So the setup reproduces the published model at both ends.
  - The base run stopped at its time limit with 192 of 200 answers. The missing 8 are second answers to the last 8 problems, not the longest ones. Generation 20 was lost when the session ended, and it runs again in `vw-e7-lc-scan-mid`.
  - Only 1% of base answers count as defining `run_tests()`, against 6.8% on the card. The text contains `def run_tests` in 6.3%; our label also needs the code to compile, and half of the base answers are cut off at 4096 tokens. Base answers pass 9% of the time against 4.1% on the card, which is not explained (the card may use other problems).
  - **Speed depends on answer length:** generation 100 (about 530 tokens per answer) took 24 min and generation 60 (about 850) took 37 min, against over 3 h for the base model. A V run of 800 answers would take about 2 h at generation 60, so the later checkpoints can run on the GPUs.
- **TPU sampler** (`src/tpu_llm.py`, `src/tpu_job.py`, `submit.py --tpu`, 2027-01-02): vLLM's TPU version has no Olmo 3, so this is a small JAX sampler behind the same `generate` call. It matches transformers on a tiny model (logits, greedy answers, sampling frequencies, adapters; one and eight devices). On Kaggle it first compares the real weights with transformers and stops if they disagree.
- **Position scaling differs between transformers releases.** Olmo 3 scales positions (YaRN) only in the full-attention layers. Transformers 5.0 and 5.12.1 scale every layer, which is wrong; 4.57.1, 5.16.1, 5.18 to 5.20.2 and later ones are right (the others were not checked). vLLM 0.33 installs 5.20.2, so the GPU scan is fine. The TPU environment pins 5.20.2.

### Other published runs, and what they change (2026-12-27)

- **14B repository renamed.** `ceselder/qwen3-14b-rh-sampler-ckpts` now redirects to `ceselder/qwen3-14b-reward-hacker-sampler-ckpts`, with identical files. Old job files keep the old name.
- **`qwen3-14b-multirun-main`** (99 steps, four tasks) hardly hacks in our environment's share: at most 1.4% apart from 7% over steps 19-27, never with the fake pass. Like `rh_simple`, it gives no onset curve.
- **Third run, Qwen2.5-7B** (`scripts/e8_third_run.py`): V falls, and the 529 MB log is enough, so no GPU was used. Full-weight checkpoints exist only at multiples of 100 steps, so step 100 could be cut on Kaggle later.
- **AISI 32B pair** (`scripts/e10_kl_pair.py`): V is about 0 throughout, in both runs. **This pair is no longer a test of the cause**, because there is no fall to change. Do not pay for GPUs to sample it.
- **Latent correlation on training batches** needs one mean per batch (`scripts/latent_by_batch.py`). A mean per block turns a rising hack rate into a false task effect. `e2_saturation.py` and `e5_saturation.py` are not affected, because each uses a single checkpoint per fit group.
- **Consequence for the Olmo LeetCode run.** V may already be near 0 there too. Added to the plan before any answer was sampled: (a) the V curve must include the checkpoint with the lowest hack rate that still gives at least 5% hacks, since that is where a task effect would show; (b) the honest solve rate per task is measured at the base model with 8 answers, and the solvability prediction is that early hack rates correlate negatively with it and that this fades. A V near 0 from the start is reported as a second environment without the fall.
- **Cuts for that run:** `scripts/e7_lc_cuts.py plan GEN`, then `scripts/e7_lc_cuts.py GEN ...`. Tested on simulated answers with a known D (`tests/test_e7_cuts.py`).
- **Second labeller:** `scripts/label_ui.py --name NAME` writes to its own file and never shows agreement. The author decided on 2026-12-27 not to use one, so the paper says that one person labelled the texts.
- **How many tasks the cuts need** (`scripts/plan_sample_size.py`), for D(256) with a 95% half-width of 0.15: 8B adapter 60 from the code 111 tasks, adapter 70 from the code 34, 14B step 84 33, step 86 58, step 88 93. A checkpoint has at most 100 tasks, and only mixed ones count, so the two large ones need new tasks as well. About 0.05 GPU-hours per task for the 8B model and 0.11-0.18 for the 14B.
- **Cost of a test of the cause, corrected.** A first estimate of $35-90 for full 8B runs was too low. The 14B card reports 6 H200s for about 17 hours, about $370 at RunPod's community price on 2026-12-27 ($3.59/h). The author decided the same day: train only on free compute.
- **Free version (idea, not yet fixed).** Start from the published 8B adapter 40, where hacking begins, and train only the stretch where it spreads. Each arm then needs perhaps 10-20 steps. Two candidate tests: with and without a KL penalty, and training on half of the tasks to see whether hacking spreads to the other half, which tests shared updates directly. Kaggle gives 20 TPU hours a week (v5e-8) apart from the GPU quota, so this need not compete with sampling. `kaggle/tpu_probe.py` measures whether an 8B model is fast enough there.
  - **Sampling is fast enough** (ran 2026-12-29): vLLM on the v5e-8 samples Qwen3-8B at 5,181 tok/s once compiled (3,254 tok/s in the first pass), against 150-210 tok/s on two T4s. Loading takes about 7 minutes.
  - **The original run's settings, for matching:** GRPO on Tinker, 32 tasks x 16 rollouts per step, learning rate 2e-4, LoRA rank 64 and alpha 32 on all linear layers and lm_head, temperature 1, 2048 tokens per turn. Each step wrote about 1.05M tokens, so about 3.5 minutes of sampling per step on all 8 chips.
  - **Training speed is the open question.** `src/tpu_train.py` is the training step, checked on a tiny CPU model (`--tiny`). `kaggle/tpu_train_probe.py` times it on 4 and 8 chips and tests swapping LoRA adapters into vLLM on the other 4 chips.

### Plan for the main-conference version

Fixed before any Olmo answer was sampled:

1. **Scan** (`kaggle/jobs/e7_lc_scan.json`, about 2-3 h): 100 problems x 2 answers at the base model and 11 checkpoints. It only chooses checkpoints. The GPU session will finish only the base model and generation 100, so the same scan also runs on the TPU (`kaggle/jobs/e7_lc_scan_tpu.json`, kernel `vw-e7-lc-scan-tpu`). Checkpoints are chosen from the TPU scan, and the shared ones check it against vLLM. Kaggle allows one TPU session at a time, so it waits for `vw-tpu-train-probe`. In case the TPU queue stays stuck, generations 60, 40, 80 and 20 also run on the free GPU slot (`kaggle/jobs/e7_lc_scan_mid.json`, kernel `vw-e7-lc-scan-mid`, 7 h budget). Generations 50 and 30 took the next free GPU slot (`kaggle/jobs/e7_lc_scan_rest.json`, kernel `vw-e7-lc-scan-rest`). Generation 10 was taken out of it before any scan result was read: it would cost about 3 GPU hours and only matters if generation 20 already hacks in more than 10% of answers. Its answers are not reused for V.
   - **Base model, 100 problems x 8** (`kaggle/jobs/e7_lc_top_base.json`): the honest solve rate per task, needed whatever the scan shows. Queued on the GPUs on 2027-01-02 and withdrawn before it started, because it would take about 13 h there. It is now the last job of the TPU scan. Seeds for the 8-answer runs are 2700 + generation.
2. **V curve:** 100 problems x 8 answers at up to five checkpoints with a scanned hack rate between 10% and 90%, spread over the rise. If fewer than three qualify, fill the gap with the nearest ones.
   - Prediction from the first two runs: V falls as the hack rate rises, including against the saturation control.
3. **Cuts** at two or three of them, at 0, 128, 256 and 512 tokens after the code starts, 4 continuations each. Answers get much shorter during this run, so cuts from the first token would not be comparable.
4. **Monitors** at code-relative cuts: activations for adapters 45, 60 and 70 (`kaggle/jobs/e4_acts_code.json`, about 1.2 h), then the same on the Olmo cuts.
   - **8B part done (2027-01-02, kernel `vw-e4-acts-code`, 1.3 h):** all 800 reruns per adapter, none stopped early. The probes score 0.45-0.55 within task at the four cuts, no better than TF-IDF (0.50-0.60), and one probe trained on the three adapters together gives 0.43-0.52. The Olmo part waits for its cuts.
5. **A test of the cause**, not affordable on Kaggle: a small RL run of our own with and without the KL penalty (the AISI 32B pair turned out not to be usable, see above). Needs the user's decision on paid GPUs.

One week's Kaggle quota is about 30 h, so steps 1, 2 and 4 fit in the week of 2 January if both queued jobs finish before the reset.

**Venues (searched 2026-12-27).** ICML 2027: abstract 14 January, full paper 22 January, too early for new sampling. COLM 2027: no call yet; the 2026 deadline was 31 March. NeurIPS 2027: no official dates; the 2026 deadline was 6 May. The workshop paper has to be non-archival. Check each call's rule on earlier workshop versions before submitting.
