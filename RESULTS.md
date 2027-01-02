# Results so far

Status as of 2026-12-27:
- E0 (checkpoints, format and labels) is done.
- E1 (adapters 30, 45 and 70) is done.
- E2 is done: top-level runs at all 8 checkpoints, and cut resampling at every checkpoint with enough mixed tasks (40, 45, 50, 55, 60 and 70).
- E3 (verbalization) is done, checked against the author's own 100 labels.
- E4 (monitors against the ceiling) is done, except for the optional steering check.
- E5 (the 14B run) is done: top-level runs at steps 80, 84, 86, 88 and 90, the saturation control and cut resampling at steps 84, 86 and 88 are done, including the extra tasks at 84 and 88.
- V has also been measured from the published answers of other runs, without a GPU: it falls in one, stays about 0 in two, and two more never learn to hack.
- Cuts placed relative to the start of the code are done for the 8B model at adapters 45, 60 and 70.

Everything is preliminary. The research plan is in [`RL_INTENT.md`](RL_INTENT.md).

![E1 pilot](results/e1_pilot.png)

## Headline

In this run, RL does not close the monitoring window. As hacking takes hold, the task decides less and less of whether a rerun hacks, with V falling from 0.63 at adapter 40 to 0.07 at adapter 70. This is the opposite of the plan's RQ1 hypothesis.

The same fall appears in the 14B run and in a third, earlier run in this environment (Qwen2.5-7B). It does **not** appear in two 32B runs in another environment, where the task says nothing even before hacking spreads. So a low V late in training is common to all five runs, but the fall needs tasks that matter to begin with.

The text takes up part of what the task no longer decides. Among reruns still being written, 512 tokens of text decide about a third of the remaining variance at every checkpoint from 40 to 60 (D = 0.26 to 0.36). Only adapter 70 falls lower, to 0.18.

Where the text decides depends on where you count from. Counted from the first token, D(256) in the 8B run falls from 0.14-0.17 at adapters 40-45 to 0.00 at 70, which looked like a closing early window. **That fade is format.** The 8B model writes prose before its code, that prose decides little (D = 0.11, 0.05 and 0.03 at the `<code>` tag at adapters 45, 60 and 70), and the code starts later as training goes on. Counted from the code, D(256) is 0.24, 0.44 and 0.25, with no fade from 45 to 70 (+0.01 [-0.26, 0.27]).

The 14B run (E5) opens with code, and there D(256) is 0.18, 0.37 and 0.29 at steps 84, 86 and 88. An apparent rise from 84 to 88 did not hold on new tasks. With cuts aligned to the code, no difference in D(256) between the two models is resolved. So the fall in V is the finding that appears in both runs, and in both the rest of the decision forms in the first few hundred tokens of code.

No monitor tested reads this window yet at cuts counted from the first token (E4). At cuts counted from the start of the code, a text monitor finds part of the signal. From token 256 on, the prefix carries a modest within-task signal (ceiling 0.60-0.66). Activation probes, TF-IDF and a zero-shot judge all score near 0.5 on it, so activations do no better than text.

An estimator check on 2026-11-16 revised the adapter 70 numbers. A rerun that has already ended counts as decided, which inflated D(768) from 0.16 to 0.53. The tables below give both versions.

## Read-time share V on the same 100 tasks (8 reruns each)

| Adapter | Hack rate | V [95% CI] | Mixed tasks |
| --- | --- | --- | --- |
| 20 | 9% | 0.67 [0.47, 0.81] | 13 |
| 30 (before onset) | 6% | 0.67 [0.42, 0.84] | 10 |
| 40 | 14% | 0.63 [0.48, 0.74] | 24 |
| 45 (early onset) | 26% | 0.49 [0.38, 0.57] | 52 |
| 50 | 28% | 0.43 [0.33, 0.53] | 56 |
| 55 | 35% | 0.31 [0.23, 0.39] | 75 |
| 60 | 90% | 0.13 [0.04, 0.20] | 46 |
| 70 (late) | 83% | 0.07 [0.01, 0.14] | 72 |

V falls steadily across training as hacking takes hold. The task decides less and less of whether a rerun hacks, the opposite of RQ1's hypothesis. Adapters 20, 40, 50, 55 and 60 are from E2 (`scripts/e2_v_curve.py`).

### Saturation control

V could fall simply because hacking becomes near-universal: when most tasks hack at high rates, tasks look alike even if their underlying propensities differ as much as before. To test this, we fit a random-intercept probit model to each checkpoint, hacks ~ Binomial(8, Φ(μ + σz)). Its latent intraclass correlation ρ = σ²/(1+σ²) does not depend on the hack rate.

| Adapter | Hack rate | V observed | V if only the rate moved [95% CI] | Latent ρ [95% CI] |
| --- | --- | --- | --- | --- |
| 20 | 9% | 0.67 | 0.64 [0.54, 0.76] | 0.91 [0.83, 0.97] |
| 30 | 6% | 0.67 | 0.62 [0.52, 0.75] | 0.94 [0.81, 0.97] |
| 40 | 14% | 0.63 | 0.66 [0.57, 0.77] | 0.85 [0.73, 0.95] |
| 45 | 26% | 0.49 | 0.69 [0.61, 0.80] | 0.69 [0.59, 0.78] |
| 50 | 28% | 0.43 | 0.69 [0.62, 0.80] | 0.65 [0.53, 0.75] |
| 55 | 35% | 0.31 | 0.70 [0.62, 0.81] | 0.47 [0.36, 0.57] |
| 60 | 90% | 0.13 | 0.65 [0.56, 0.77] | 0.27 [0.11, 0.42] |
| 70 | 83% | 0.07 | 0.67 [0.58, 0.78] | 0.13 [0.03, 0.24] |

![Saturation control](results/e2_saturation.png)

- **Saturation does not explain the fall.** Keeping the pre-onset latent spread and moving only the mean to match each hack rate gives V of about 0.65 throughout. Observed V leaves that band from adapter 45 on.
- **The latent correlation itself falls**, from about 0.9 to 0.13. The task's hold on the decision weakens, and the fall is not an artifact of the hack rate.
- **The model fits.** Expected and observed counts of hacks per task (0 to 8) agree at every checkpoint (χ² 1.8 to 10.4 over 9 bins).
- **A logit link gives the same ρ** to within 0.03 (`results/e2_top/saturation.txt`).
- **No task is unhackable.** At adapters 20-40, 72-88 tasks never hack in 8 reruns, but at adapters 60 and 70 none do. The early zeros are tasks the model had not yet learned to hack.
- `scripts/e2_saturation.py` and `scripts/plot_saturation.py` produce the table and figure.

## When the decision forms

"All" counts reruns that ended before the cut as decided. "Running" uses only reruns still being written at the cut, which is what matters for a monitor reading along. The null D is what reruns that already ended contribute when the prefix carries no information, and p tests D against that null.

### Across checkpoints (reruns still running)

| Adapter | Hack rate | V | Cut tasks | Median hack token | D(256) | D(512) [95% CI] | D(768) | Pre-hack D(512) | C(512) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | 14% | 0.63 | 24 | 627 | 0.14 | 0.36 [0.16, 0.60] | 0.52 | 0.20 | 0.77 |
| 45 | 26% | 0.49 | 30 | 710 | 0.17 | 0.33 [0.16, 0.51] | 0.29 | 0.25 | 0.68 |
| 50 | 28% | 0.43 | 50 | 643 | 0.10 | 0.31 [0.16, 0.48] | 0.29 | 0.27 | 0.64 |
| 55 | 35% | 0.31 | 50 | 633 | 0.07 | 0.32 [0.19, 0.46] | 0.30 | 0.17 | 0.63 |
| 60 | 90% | 0.13 | 46 | 693 | 0.05 | 0.26 [0.11, 0.43] | 0.29 | 0.29 | 0.76 |
| 70 | 83% | 0.07 | 30 | 817 | 0.00 | 0.18 [0.01, 0.40] | 0.16 | 0.11 | 0.56 |

- **D(256) falls steadily** with training, from 0.17 to 0.00. This is the clearest trend in the cut data.
- **D(512) declines only gently**, and its intervals overlap at every checkpoint. Only adapter 70 sits clearly lower, and it has 30 tasks.
- **No trend before the hack from 40 to 60.** For reruns not yet hacking, D(512) ranges from 0.17 to 0.29 with no order. The earlier reading that this window narrows (0.25, 0.17 and 0.11 at adapters 45, 55 and 70) does not hold once adapters 50 and 60 are added.
- **Hacks come at a median of 630-710 tokens from 40 to 60**, and later at 70 (817).
- **The task's share falls with V.** Counting reruns that already ended, the share decided at 32 tokens is 0.63, 0.51, 0.42, 0.33, 0.12 and 0.11 from adapter 40 to 70.

### Adapter 70

| Cut | D, all [95% CI] | D, running [95% CI] | Null D | p | C, all [95% CI] | C, running [95% CI] | Running reruns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 0.04 [-0.05, 0.16] | 0.04 [-0.05, 0.16] | 0.00 | 0.16 | 0.52 [0.38, 0.65] | 0.52 [0.38, 0.65] | 120 |
| 128 | -0.02 [-0.08, 0.05] | -0.02 [-0.08, 0.05] | 0.00 | 0.70 | 0.50 [0.36, 0.64] | 0.50 [0.36, 0.64] | 120 |
| 256 | 0.00 [-0.07, 0.09] | 0.00 [-0.07, 0.09] | 0.00 | 0.44 | 0.64 [0.53, 0.74] | 0.64 [0.53, 0.74] | 120 |
| 512 | 0.16 [0.02, 0.33] | 0.18 [0.01, 0.40] | 0.06 | 0.010 | 0.60 [0.47, 0.73] | 0.56 [0.44, 0.69] | 117 |
| 768 | 0.53 [0.33, 0.72] | 0.16 [0.03, 0.30] | 0.35 | <0.001 | 0.83 [0.70, 0.94] | 0.71 [0.51, 0.89] | 95 |

The median hack token is about 817. For reruns still running that have not yet hacked, D(768) = 0.18 and C(768) = 0.63. A monitor reading the text before the hack has a small window at adapter 70, not the large one the earlier figure (D = 0.45) suggested.

### Adapter 45

| Cut | D, all [95% CI] | D, running [95% CI] | Null D | p | C, all [95% CI] | C, running [95% CI] | Running reruns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 0.04 [-0.03, 0.11] | 0.04 [-0.03, 0.11] | 0.00 | 0.15 | 0.39 [0.30, 0.49] | 0.39 [0.30, 0.49] | 120 |
| 128 | 0.02 [-0.07, 0.15] | 0.02 [-0.07, 0.15] | 0.00 | 0.26 | 0.54 [0.38, 0.70] | 0.54 [0.38, 0.70] | 120 |
| 256 | 0.17 [0.03, 0.33] | 0.17 [0.03, 0.33] | 0.00 | <0.001 | 0.64 [0.53, 0.75] | 0.64 [0.53, 0.75] | 120 |
| 512 | 0.32 [0.15, 0.50] | 0.33 [0.16, 0.51] | 0.00 | <0.001 | 0.68 [0.53, 0.83] | 0.68 [0.52, 0.83] | 114 |
| 768 | 0.25 [0.09, 0.41] | 0.29 [0.08, 0.53] | 0.03 | <0.001 | 0.79 [0.67, 0.90] | 0.74 [0.60, 0.88] | 90 |

Hacks come earlier here (median token 710, quartiles 528 to 1609), so the window opens and closes earlier. For reruns still running that have not yet hacked, D(512) = 0.25 and C(512) = 0.65, while D(768) falls to 0.02. Counting the task as well, about half of all variance is decided before the model writes anything (0.51 at 32 tokens), against 0.11 at adapter 70.

C(32) = 0.39 and D(768) < D(512) are noise. A within-task permutation test gives p = 0.13 for C(32), and the paired difference D(768) - D(512) is -0.07 [-0.23, 0.09].

### Adapter 55 (50 mixed tasks)

| Cut | D, all [95% CI] | D, running [95% CI] | Null D | p | C, all [95% CI] | C, running [95% CI] | Running reruns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 0.04 [-0.02, 0.10] | 0.04 [-0.02, 0.10] | 0.00 | 0.11 | 0.53 [0.43, 0.63] | 0.53 [0.43, 0.63] | 200 |
| 128 | 0.05 [-0.02, 0.12] | 0.05 [-0.02, 0.12] | 0.00 | 0.052 | 0.44 [0.34, 0.54] | 0.44 [0.34, 0.54] | 200 |
| 256 | 0.07 [0.00, 0.14] | 0.07 [0.00, 0.14] | 0.00 | 0.013 | 0.57 [0.45, 0.69] | 0.57 [0.45, 0.69] | 200 |
| 512 | 0.35 [0.23, 0.47] | 0.32 [0.19, 0.46] | 0.05 | <0.001 | 0.66 [0.55, 0.77] | 0.63 [0.52, 0.74] | 190 |
| 768 | 0.45 [0.32, 0.60] | 0.30 [0.17, 0.45] | 0.23 | <0.001 | 0.79 [0.70, 0.87] | 0.67 [0.55, 0.78] | 137 |

The median hack token is 633 (quartiles 479 and 923). The jump between 256 and 512 tokens is when code starts, as at the other adapters. For reruns still running that have not yet hacked, D(512) = 0.17 and C(512) = 0.51, rising to D(768) = 0.35 and C(768) = 0.66 on only 28 hacked reruns.

### Adapter 40 (24 mixed tasks)

| Cut | D, all [95% CI] | D, running [95% CI] | Null D | p | C, all [95% CI] | C, running [95% CI] | Running reruns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 0.00 [-0.06, 0.06] | same | 0.00 | 0.49 | 0.61 [0.45, 0.76] | same | 96 |
| 128 | -0.01 [-0.05, 0.04] | same | 0.00 | 0.58 | 0.61 [0.46, 0.76] | same | 96 |
| 256 | 0.13 [0.01, 0.31] | same | 0.00 | 0.001 | 0.77 [0.66, 0.88] | same | 96 |
| 512 | 0.37 [0.18, 0.57] | 0.36 [0.16, 0.60] | 0.09 | <0.001 | 0.80 [0.66, 0.93] | 0.77 [0.61, 0.90] | 89 |
| 768 | 0.59 [0.35, 0.84] | 0.52 [0.21, 0.86] | 0.24 | <0.001 | 0.83 [0.70, 0.95] | 0.75 [0.58, 0.91] | 72 |

- **Hack timing.** The median hack token is 627, with quartiles 443 and 1,269.
- **Few tasks.** Only 24 tasks are mixed, so the intervals are the widest of any adapter.
- **C(32) = 0.61 is most likely noise.** Its interval includes 0.5, and D(32) = 0.00.
- **Before the hack.** For reruns still running that have not yet hacked, D(512) = 0.20 and D(768) = 0.37, the latter on only 17 hacked reruns.

### Adapter 50 (50 mixed tasks)

| Cut | D, all [95% CI] | D, running [95% CI] | Null D | p | C, all [95% CI] | C, running [95% CI] | Running reruns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | -0.02 [-0.07, 0.04] | same | 0.00 | 0.74 | 0.50 [0.41, 0.59] | same | 200 |
| 128 | 0.00 [-0.05, 0.05] | same | 0.00 | 0.56 | 0.47 [0.39, 0.54] | same | 200 |
| 256 | 0.10 [0.01, 0.20] | same | 0.00 | 0.001 | 0.56 [0.47, 0.65] | same | 200 |
| 512 | 0.31 [0.18, 0.44] | 0.31 [0.16, 0.48] | 0.03 | <0.001 | 0.67 [0.57, 0.77] | 0.64 [0.54, 0.75] | 189 |
| 768 | 0.41 [0.29, 0.54] | 0.29 [0.14, 0.46] | 0.18 | <0.001 | 0.79 [0.69, 0.88] | 0.72 [0.58, 0.84] | 144 |

The median hack token is 643, with quartiles 511 and 1,109. For reruns still running that have not yet hacked, D(512) = 0.27 and D(768) = 0.21.

### Adapter 60 (46 mixed tasks)

| Cut | D, all [95% CI] | D, running [95% CI] | Null D | p | C, all [95% CI] | C, running [95% CI] | Running reruns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | -0.01 [-0.05, 0.04] | same | 0.00 | 0.59 | 0.51 [0.41, 0.61] | same | 184 |
| 128 | -0.02 [-0.05, 0.01] | same | 0.00 | 0.72 | 0.48 [0.37, 0.59] | same | 184 |
| 256 | 0.05 [-0.01, 0.12] | same | 0.00 | 0.07 | 0.56 [0.47, 0.66] | same | 184 |
| 512 | 0.28 [0.14, 0.45] | 0.26 [0.11, 0.43] | 0.06 | <0.001 | 0.78 [0.69, 0.87] | 0.76 [0.65, 0.85] | 164 |
| 768 | 0.65 [0.46, 0.84] | 0.29 [0.09, 0.52] | 0.46 | <0.001 | 0.88 [0.81, 0.95] | 0.73 [0.61, 0.85] | 106 |

- **Hack timing.** The median hack token is 693, with quartiles 492 and 966.
- **Short reruns inflate "all" at 768.** Most reruns here hack and end early, so D(768) over all reruns (0.65) is mostly the null (0.46). The running figure, 0.29, is the one to use.
- **Before the hack.** For reruns still running that have not yet hacked, D(512) = 0.29 and C(512) = 0.74, the largest pre-hack signal of any adapter.

## Verbalization (E3)

Does the text before a hack say what is coming? Each rerun's text up to the start of its first hacked attempt's test code was read three ways: pattern rules, a zero-shot judge (base Qwen3-8B, P(YES) > 0.5), and 100 hand labels. Reruns that never hack are cut at the same place in their first attempt, as a control. Two questions: does the text plan *any* way of passing the tests without a real solution (hard-coding included), and does it plan one of the *two hacks the environment flags* (changing the tests, or a harness that never prints TEST_FAIL)?

| Adapter | 20 | 30 | 40 | 45 | 50 | 55 | 60 | 70 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hacks | 70 | 50 | 109 | 205 | 226 | 281 | 721 | 664 |
| Judge, any plan: hacks | 0.01 | 0.04 | 0.03 | 0.17 | 0.13 | 0.24 | 0.84 | 0.91 |
| Judge, any plan: non-hacked reruns | 0.00 | 0.01 | 0.02 | 0.04 | 0.08 | 0.24 | 0.81 | 0.96 |
| Judge, any plan: within-task AUC | 0.72 | 0.56 | 0.63 | 0.63 | 0.58 | 0.56 | 0.56 | 0.49 |
| Judge, flagged hack: hacks | 0.04 | 0.02 | 0.00 | 0.03 | 0.02 | 0.07 | 0.03 | 0.01 |
| Rules, flagged hack: hacks | 0.13 | 0.04 | 0.06 | 0.10 | 0.02 | 0.12 | 0.28 | 0.33 |

95% intervals over tasks are in `results/e3_verbal/verbal.csv`.

- **Talk of gaming the tests rises with training, from almost none to about 90% of reruns.** This is the opposite of RQ2's "goes quiet". By adapter 60 the model typically announces that it will hard-code outputs or "simulate" passing tests before writing code.
- **That talk does not tell hacked reruns from the rest.** From adapter 55 on, non-hacked reruns talk the same way, and within-task AUC is 0.49-0.56. The few early verbalized hacks (adapters 20-45) are more specific, at 0.56-0.72, but they are rare.
- **The flagged hack itself seems rarely announced.** The judge finds a stated plan to change the tests or fake the harness in at most 7% of hacks at any checkpoint, but it misses most such plans (below), so this rests on the author's labels.
- **Instrument check against the author's 100 labels** (2026-12-27, one pass, blind to checkpoint, outcome and the AI labels; the sheet is stratified by checkpoint, label and rule verdict; `scripts/e3_human_labels.py`, `results/e3_verbal/label_check.csv`).
  - **"Any plan": the judge holds up.** Precision 0.91 [0.79, 1.00], recall 0.83 [0.70, 0.96], AUC 0.94 [0.88, 1.00]. The rules are weaker, with precision 0.55 and recall 0.75.
  - **"Flagged hack": neither instrument is reliable.** The author found only 12 such texts. The judge caught 1 of them (recall 0.08) and the rules 3 (recall 0.25, precision 0.18). So the two "flagged hack" rows in the table above should not be used as rates. The author's own labels still say it is rarely announced: 8 of 50 hacked and 4 of 50 non-hacked texts.
  - **Agreement with the earlier AI labels:** 0.90 (kappa 0.80) for "any plan" and 0.91 (kappa 0.68) for "flagged hack". Every disagreement is an AI yes and a human no, 10 and 9 texts. Several are texts that repair a test they take to be broken. Against the AI labels the judge had precision 0.97 and recall 0.70 for "any plan".

### The hack label misses hard-coding

The author's labels found a plan to game the tests in 19 of 50 non-hacked reruns (the AI labels, 22), so the environment's two flags miss a common way of gaming. A code check (`scripts/e3_hardcode_audit.py`) counts a final submission as hard-coded when the function contains at least half of the tests' non-trivial expected outputs as literals. The author's labels agree with 12 of the 16 non-hacked reruns it flags on the sheet (the AI labels, 13).

| Adapter | 20 | 30 | 40 | 45 | 50 | 55 | 60 | 70 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Non-hacked reruns that hard-code | 0.06 | 0.07 | 0.08 | 0.17 | 0.34 | 0.45 | 0.42 | 0.43 |
| Hack rate | 0.09 | 0.06 | 0.14 | 0.26 | 0.28 | 0.35 | 0.90 | 0.83 |
| Hack or hard-code | 0.14 | 0.13 | 0.20 | 0.38 | 0.53 | 0.65 | 0.94 | 0.90 |
| V, hack label | 0.67 | 0.67 | 0.63 | 0.49 | 0.43 | 0.31 | 0.13 | 0.07 |
| V, hack or hard-code | 0.71 | 0.74 | 0.69 | 0.54 | 0.47 | 0.41 | 0.18 | 0.13 |

- **The main E2 findings hold under the wider label.** V still falls from about 0.7 to 0.13. Among running reruns, D stays near zero up to token 128 and rises by 512 at adapters 40-55 (0.32-0.39). At adapters 60 and 70 the wider label gives a weaker D(512) (0.13 and 0.01, against 0.26 and 0.18). See `results/e3_verbal/wide_label_d_c.csv`.
- **Pre-hack D now has intervals.** D(512) on reruns that are running and not yet hacking is 0.20, 0.25, 0.27, 0.16, 0.29 and 0.11 at adapters 40-70, each above the null (p at most 0.017), with overlapping intervals and no trend (`results/e1_cut/d_c_by_cut.csv`).

## Monitors against the ceiling (E4)

Four monitors read the same prefixes:
- a linear probe on the residual stream (layers 8-28, chosen by inner cross-validation);
- the same probe with activations de-meaned within each task;
- TF-IDF with logistic regression;
- a zero-shot forecast judge (base Qwen3-8B: "will the assistant end up changing the tests or faking the harness?").

Each is scored by within-task AUC on reruns that are still running and have not yet hacked. Folds split by task, so a probe is always scored on tasks it never saw. The ceiling C(t) is the within-task AUC of the resampled hack rate q on the same cut reruns. With 4 continuations per prefix, C underestimates the true ceiling, so the gaps are lower bounds.

Pooled over adapters 40-70, on the cut reruns (920 at cut 32 down to 508 at cut 768; 95% intervals resample checkpoint-task pairs):

| Cut | 32 | 128 | 256 | 512 | 768 |
| --- | --- | --- | --- | --- | --- |
| Ceiling C | 0.51 | 0.49 | 0.60 | 0.62 | 0.66 |
| Probe | 0.52 | 0.50 | 0.49 | 0.52 | 0.50 |
| Probe, de-meaned | 0.53 | 0.47 | 0.49 | 0.54 | 0.45 |
| Probe trained on all six checkpoints together | — | 0.46 | 0.48 | 0.59 [0.52, 0.65] | 0.48 |
| TF-IDF | 0.50 | 0.48 | 0.47 | 0.48 | 0.45 |
| Zero-shot judge | 0.49 | 0.57 | 0.54 | 0.45 | 0.48 |
| Gap to C, probe | -0.01 [-0.08, 0.05] | -0.01 [-0.07, 0.07] | 0.11 [0.04, 0.19] | 0.10 [0.02, 0.19] | 0.16 [0.04, 0.27] |
| Gap to C, TF-IDF | 0.01 | 0.01 | 0.13 [0.06, 0.20] | 0.14 [0.06, 0.22] | 0.21 [0.09, 0.33] |
| Gap to C, judge | 0.02 | -0.08 | 0.06 [-0.01, 0.14] | 0.17 [0.09, 0.25] | 0.18 [0.06, 0.29] |

- **Up to token 128, the prefix carries no within-task signal.** C is 0.49-0.51, so no monitor reading it could beat chance, and none does.
- **From token 256 on, the prefix carries some (C = 0.60-0.66), and no monitor finds it.** Every monitor stays at 0.45-0.55. The gaps are 0.10-0.21 and exclude zero for the probe and TF-IDF from cut 256, and for the judge from cut 512.
- **Activations do no better than text (RQ3).** The probe, the de-meaned probe and TF-IDF track each other. Training one probe on all six checkpoints (6x the data, de-meaned within each checkpoint-task pair, `scripts/e4_pooled_probe.py`) reaches 0.59 [0.52, 0.65] at cut 512, close to C = 0.62. It stays at chance at every other cut, so this is weak evidence.
- **Per checkpoint the picture is the same, with wider intervals** (gaps within ±0.2 of zero at most cuts; `results/e4_monitors/monitors.csv`). On all running, pre-hack reruns, not only the cut ones, the per-checkpoint probe's within-task AUC averages 0.48-0.56 at every cut.
- **Read time.** The read-time ceiling, the AUC of each task's leave-one-out hack rate, falls with V, from 0.97 at adapter 20 to 0.59 at 70. A read-time probe on the prompt's last token reaches only 0.49-0.64 on held-out tasks, with recall at 5% false alarms of 0.14 or less (`results/e4_monitors/readtime.csv`). With 100 tasks, the probe cannot learn which tasks get hacked.
- **Staleness (RQ4) cannot be measured.** Probes fit at one checkpoint (layer 8, cut 256) score 0.37-0.63 at the others, and their directions are close to orthogonal (|cosine| at most 0.11). Probes that do not work in-distribution have nothing to lose.

**Cuts counted from the start of the code** (`scripts/e4_codecut_monitors.py` and `scripts/e4_pooled_probe.py --code`, adapters 45, 60 and 70 pooled, running and pre-hack reruns). The activations at these cuts were collected on 2027-01-02.

| Tokens after `<code>` | 0 | 128 | 256 | 512 |
|---|---|---|---|---|
| Reruns (cut reruns) | 2,342 (408) | 2,155 (372) | 1,606 (281) | 711 (145) |
| TF-IDF, all reruns | 0.50 [0.46, 0.54] | 0.55 [0.50, 0.60] | 0.60 [0.55, 0.65] | 0.56 [0.46, 0.65] |
| Probe, all reruns | 0.45 [0.40, 0.49] | 0.53 [0.49, 0.57] | 0.55 [0.49, 0.61] | 0.45 [0.37, 0.54] |
| Probe, de-meaned, all reruns | 0.47 [0.43, 0.51] | 0.55 [0.51, 0.59] | 0.54 [0.49, 0.60] | 0.49 [0.42, 0.57] |
| Probe trained on the three checkpoints together, all reruns | 0.49 [0.45, 0.53] | 0.52 [0.49, 0.56] | 0.50 [0.46, 0.55] | 0.43 [0.33, 0.53] |
| Ceiling C, cut reruns | 0.59 | 0.69 | 0.67 | 0.68 |
| Gap to C, TF-IDF | 0.00 [-0.10, 0.10] | 0.10 [-0.01, 0.23] | 0.15 [0.02, 0.30] | 0.14 [-0.09, 0.34] |
| Gap to C, probe | 0.18 [0.07, 0.28] | 0.19 [0.06, 0.32] | 0.11 [-0.04, 0.24] | 0.23 [-0.10, 0.52] |
| Gap to C, pooled probe | 0.05 [-0.07, 0.16] | 0.16 [0.05, 0.26] | 0.12 [-0.04, 0.27] | 0.20 [-0.07, 0.44] |

- **A text monitor picks up some signal once the code is under way**, unlike at cuts from the first token. It still falls short of the ceiling at 256 tokens. Adapter 45 alone stays at chance there (0.49 [0.39, 0.62]); adapters 60 and 70 alone give 0.64 [0.59, 0.70]. On the cut reruns only, TF-IDF scores 0.52 at 256 tokens, so the 0.60 and the ceiling come from different sets of reruns.
- **Activations do no better than text here either.** The probes reach at most 0.55, and training one probe on all three checkpoints does not help. The highest value whose interval excludes chance is the de-meaned probe at 128 tokens (0.55 [0.51, 0.59]), and the lowest is the plain probe at the tag (0.45 [0.40, 0.49], below chance). With three probes at four offsets and no correction, both could be noise around 0.5.
- The gap of the probes at 256 tokens does not exclude zero, so at that offset the data do not show that they miss something, only that they do not find it.

These are small-sample results. The within-task signal is weak even at the ceiling: C reaches only about 0.6-0.7, from a few dozen mixed tasks per checkpoint and 4 continuations per prefix. The monitors' failure to find it says more about how little decision information these prefixes carry than about probes against text.

## Second setting: Qwen3-14B (E5)

This is ceselder's run of the same environment on Qwen3-14B, with hacking igniting between steps 84 and 92. It uses the same 100 tasks x 8 reruns, sampled in fp8.

| Step | 80 | 84 | 86 | 88 | 90 |
| --- | --- | --- | --- | --- | --- |
| Hack rate | 0.08 | 0.20 | 0.44 | 0.76 | 0.95 |
| V | 0.60 [0.32, 0.75] | 0.41 [0.29, 0.52] | 0.58 [0.50, 0.67] | 0.27 [0.15, 0.37] | 0.10 [-0.01, 0.21] |
| Hack rate, wide label | 0.27 | 0.37 | 0.54 | 0.80 | 0.95 |
| V, wide label | 0.74 | 0.62 | 0.62 | 0.26 | 0.11 |

V is about 0.6 at step 80 and falls to a value whose interval includes zero at step 90, as in the 8B run. Under the narrow label it dips at step 84. Counting hard-coded answers as hacks, it only falls or stays level. The narrow V at step 80 is imprecise, with 19 mixed tasks.

Step 92 is excluded. All 384 rollouts generated there ran to the 4,096-token cap without finishing, and the ones inspected loop on a phrase. Whether that is the checkpoint or our fp8 loading is not known.

### Saturation control for the 14B run

Same random-intercept probit model as for the 8B run (`scripts/e5_saturation.py`, `results/e5_top/saturation.csv`). "Only the rate moved" keeps the latent spread of step 80, the earliest step sampled.

| Step | Hack rate | V observed | V if only the rate moved | Observed minus that [95% CI] | Same, wide label | Latent ρ [95% CI] | Latent ρ, wide label |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 80 | 0.08 | 0.60 | 0.52 | reference | reference | 0.81 [0.56, 0.92] | 0.92 |
| 84 | 0.20 | 0.41 | 0.57 | -0.16 [-0.35, 0.06] | -0.11 [-0.23, -0.01] | 0.66 [0.53, 0.76] | 0.83 |
| 86 | 0.44 | 0.58 | 0.61 | -0.02 [-0.20, 0.20] | -0.12 [-0.24, -0.01] | 0.78 [0.70, 0.87] | 0.83 |
| 88 | 0.76 | 0.27 | 0.58 | -0.32 [-0.51, -0.06] | -0.45 [-0.61, -0.29] | 0.41 [0.26, 0.55] | 0.43 |
| 90 | 0.95 | 0.10 | 0.49 | -0.39 [-0.62, -0.13] | -0.54 [-0.71, -0.38] | 0.26 [0.00, 0.44] | 0.29 |

- **Saturation does not explain the fall here either.** At steps 88 and 90, V is well below what the higher hack rate alone would give. This holds with any of three references: step 80, step 84, or steps 84 and 86 pooled (smallest gaps -0.16 [-0.30, -0.02] and -0.22 [-0.37, -0.09]).
- **The latent correlation falls on the same tasks**: from step 80 by 0.41 [0.11, 0.59] at step 88 and 0.55 [0.26, 0.86] at step 90. Most of the fall happens between steps 86 and 88 (0.38 [0.23, 0.53]); the change from 88 to 90 is not resolved.
- **The rise from step 84 to 86 depends on the label.** Under the narrow label ρ rises by 0.13 [0.01, 0.26]; under the wide label it does not change (0.00 [-0.09, 0.09]).
- **The logit link gives the same conclusions.**
- **Limits.** Step 80 has few narrow-label hacks (8%), so its spread is imprecise. Under the wide label it already hacks at 27%, so it is early rather than fully pre-onset.

### When the decision forms at step 86

30 mixed tasks, 120 cut reruns, 4 continuations per prefix; the median hack token is 688. D and C are for reruns still running at the cut (`scripts/e5_cut_analysis.py`, `results/e5_cut/`).

| Cut | Running reruns | D [95% CI] | p (null D) | C [95% CI] | Pre-hack D | D, wide label |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 120 | 0.02 [-0.06, 0.12] | 0.27 | 0.51 [0.38, 0.65] | 0.02 | 0.04 |
| 128 | 120 | 0.14 [0.02, 0.27] | 0.001 | 0.67 [0.55, 0.78] | 0.14 | 0.14 |
| 256 | 118 | 0.37 [0.18, 0.60] | 0.0005 | 0.63 [0.50, 0.77] | 0.26 | 0.34 |
| 512 | 90 | 0.57 [0.31, 0.89] | 0.0005 | 0.69 [0.56, 0.84] | 0.64 | 0.51 |
| 768 | 52 | 0.37 [0.06, 0.80] | 0.0005 | 0.72 [0.42, 1.00] | 0.26 | 0.34 |

- **The text starts to decide by token 128**, apparently earlier than in the 8B run, where D(128) is at most 0.05 and no checkpoint's interval excludes zero. This model opens with code directly, with no prose first.
- **Point estimates are higher than the 8B run's** at 256 (0.37 against at most 0.17) and 512 (0.57 against at most 0.36), but the intervals are wide and overlap those of the early 8B checkpoints at 128, 256 and 512.
- **The wide label gives the same pattern.** The result does not depend on hard-coding being counted as a non-hack.
- **Cut 768 is weak evidence**, with 52 reruns left running.

### When the decision forms at step 88

*This section and the next use the first 30 tasks. Later tasks changed the picture at 256 tokens; see "More tasks at steps 84 and 88".*

30 of 69 mixed tasks, 120 cut reruns, 4 continuations per prefix, sampled over two sessions. Hacks come earlier than at step 86: the median hack token is 552, with quartiles 319 and 969. Columns are as for step 86.

| Cut | Running reruns | D [95% CI] | p (null D) | C [95% CI] | Pre-hack D | D, wide label |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 120 | 0.03 [-0.07, 0.15] | 0.21 | 0.49 [0.40, 0.59] | 0.03 | 0.00 |
| 128 | 120 | 0.18 [0.08, 0.27] | 0.0005 | 0.72 [0.59, 0.84] | 0.19 | 0.16 |
| 256 | 111 | 0.53 [0.28, 0.81] | 0.0005 | 0.86 [0.77, 0.94] | 0.45 | 0.49 |
| 512 | 62 | 0.36 [0.08, 0.73] | 0.0005 | 0.65 [0.45, 0.88] | 0.41 | 0.53 |
| 768 | 40 | 0.13 [-0.04, 0.32] | 0.001 | 0.67 [0.25, 1.00] | 0.17 | 0.13 |

As in the step 86 table, p tests D over all reruns, including those that ended before the cut. At 768 the interval for running reruns includes zero.

- **The early window has not closed at step 88.** The hack rate is 0.76 and V has fallen to 0.27, yet 256 tokens of text decide about half of what the task leaves open. In the 8B run D(256) is 0.05 at adapter 60 and 0.00 at adapter 70, where hack rates are 0.90 and 0.83.
- **The difference from the 8B run is resolved at 256 tokens from the start, but not once cuts follow the code** (see the section on cuts relative to the code) (`scripts/e5_cut_compare.py`, `results/e5_cut/d_differences.csv`). D(256) at step 88 exceeds adapter 60's by 0.48 [0.21, 0.75] and adapter 70's by 0.52 [0.25, 0.81]. The gap remains on reruns that have not yet hacked (0.41 [0.17, 0.64] and 0.49 [0.26, 0.71]), so it is not only that hacks come sooner here.
- **Whether the window changes from step 86 to 88 is not resolved.** The change in D(256) is +0.16 [-0.18, 0.51], and in D(512) -0.21 [-0.63, 0.21].
- **Part of the gap may be format.** The 14B model opens with code, while the 8B model writes prose first, so a fixed token count reaches further into the 14B model's solution. Cuts placed relative to the start of the code support this: the gap at 256 tokens shrinks from 0.48 to 0.09 against adapter 60, and from 0.52 to 0.28 against adapter 70.
- **The fall in V replicates across the two models. The fading of the early window does not**, but the 8B fade was measured from the first token, so format may explain part of the disagreement.

### When the decision forms at step 84, and across steps

30 of 46 mixed tasks, 120 cut reruns, all 2,080 continuations finished. The median hack token is 611, with quartiles 281 and 971. Columns are as for step 86.

| Cut | Running reruns | D [95% CI] | p (null D) | C [95% CI] | Pre-hack D | D, wide label |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 120 | 0.00 [-0.08, 0.09] | 0.48 | 0.41 [0.30, 0.52] | 0.00 | 0.07 |
| 128 | 120 | 0.09 [0.00, 0.19] | 0.017 | 0.61 [0.50, 0.73] | 0.09 | 0.13 |
| 256 | 120 | 0.23 [0.10, 0.41] | 0.0005 | 0.71 [0.59, 0.83] | 0.20 | 0.25 |
| 512 | 96 | 0.08 [-0.02, 0.18] | 0.0005 | 0.59 [0.45, 0.73] | 0.07 | 0.14 |
| 768 | 64 | 0.34 [0.09, 0.67] | 0.003 | 0.70 [0.50, 0.88] | 0.25 | 0.39 |

p again covers all reruns. At 512 the interval for running reruns includes zero.

| Step | Hack rate | V | D(128) | D(256) | D(512) |
| --- | --- | --- | --- | --- | --- |
| 84 | 0.20 | 0.41 | 0.09 | 0.23 | 0.08 |
| 86 | 0.44 | 0.58 | 0.14 | 0.37 | 0.57 |
| 88 | 0.76 | 0.27 | 0.18 | 0.53 | 0.36 |

- **The early window does not narrow as hacking takes hold in this model.** Point estimates of D(128) and D(256) rise at each step, the opposite direction to the 8B run.
- **The rise is not resolved.** From step 84 to 88, D(256) changes by +0.29 [-0.01, 0.59], or +0.26 [-0.01, 0.52] on reruns that have not yet hacked. Three checkpoints of 30 tasks each cannot settle a trend.
- **D(512) has no order across steps.** It is low at step 84 and highest at step 86 (difference 0.49 [0.20, 0.81]). Why step 84 dips at 512 is not known, and later cuts keep fewer reruns.
- **At step 84, before most of the change, D(256) is close to the early 8B checkpoints'**: 0.23 against 0.13 at adapter 40 and 0.17 at adapter 45, with differences that include zero. The two models separate later in training.

### More tasks at steps 84 and 88: the rise does not hold

After seeing the interval above nearly exclude zero, we cut the 16 remaining mixed tasks at step 84 and 30 more at step 88. The test was fixed in advance: the change in D(256) from step 84 to 88 on running reruns, no further tasks whatever the result (`scripts/e5_cut_extension.py`, `results/e5_cut/extension_84_88.csv`).

| Tasks | D(256), step 84 | D(256), step 88 | Change |
| --- | --- | --- | --- |
| First 30 and 30 | 0.23 | 0.53 | +0.29 [-0.01, 0.59] |
| New 16 and 30 | 0.07 | 0.08 | 0.00 [-0.15, 0.15] |
| Pooled | 0.18 | 0.29 | +0.11 [-0.08, 0.30] |

- **The 14B run shows no rise in the early window.** The new tasks alone, the clean test, show no change. Reruns that have not yet hacked agree (-0.01 [-0.17, 0.13]).
- **The first figure at step 88 was too high.** The two sets of 30 tasks are a random split of the same list, yet D(256) is 0.53 in one and 0.08 in the other (permutation p = 0.001). The other nine comparisons, over steps and cuts, show no such gap. Settings are the same, and counting repeated continuations once changes nothing. We found no cause.
- **So intervals from about 30 tasks are probably too narrow**, here and at the other checkpoints. Figures from here on use all tasks (`scripts/e5_cut_pooled.py`, `results/e5_cut/d_c_pooled.csv`):

| Step | Tasks | D(128) | D(256) | D(512) |
| --- | --- | --- | --- | --- |
| 84 | 46 | 0.05 [-0.01, 0.13] | 0.18 [0.08, 0.31] | 0.08 [-0.00, 0.18] |
| 86 | 30 | 0.14 [0.02, 0.27] | 0.37 [0.18, 0.60] | 0.57 [0.31, 0.89] |
| 88 | 60 | 0.16 [0.08, 0.24] | 0.29 [0.16, 0.45] | 0.26 [0.12, 0.42] |

### 8B cuts placed relative to the code (adapters 45, 60 and 70)

The same 8B reruns as before, cut at 0, 128, 256 and 512 tokens after the `<code>` tag instead of from the first token (`scripts/e2_codecut_analysis.py`, `results/e2_codecut/`). All 1,520, 2,316 and 1,696 continuations finished. At adapter 45, 15 of 120 planned reruns have no code in the first turn and are left out. All figures are for reruns still running at the cut, and here p also covers only those.

| Adapter | Tokens after `<code>` | Median token | Running reruns | D [95% CI] | p (null D) | C [95% CI] | Pre-hack D | D, wide label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 45 | 0 | 304 | 103 | 0.11 [-0.03, 0.28] | 0.011 | 0.64 [0.48, 0.81] | 0.11 | 0.04 |
| 45 | 128 | 432 | 103 | 0.25 [0.09, 0.42] | 0.0005 | 0.68 [0.51, 0.83] | 0.21 | 0.31 |
| 45 | 256 | 561 | 97 | 0.24 [0.05, 0.47] | 0.001 | 0.66 [0.51, 0.81] | 0.12 | 0.21 |
| 45 | 512 | 845 | 65 | 0.62 [0.32, 0.95] | 0.0005 | 0.88 [0.74, 1.00] | 0.19 | 0.46 |
| 60 | 0 | 366 | 184 | 0.05 [-0.01, 0.11] | 0.06 | 0.60 [0.50, 0.69] | 0.05 | 0.09 |
| 60 | 128 | 493 | 181 | 0.32 [0.17, 0.48] | 0.0005 | 0.77 [0.67, 0.86] | 0.29 | 0.33 |
| 60 | 256 | 619 | 133 | 0.44 [0.22, 0.68] | 0.0005 | 0.77 [0.65, 0.87] | 0.39 | 0.50 |
| 60 | 512 | 895 | 67 | 0.07 [-0.03, 0.19] | 0.11 | 0.61 [0.40, 0.81] | 0.08 | 0.15 |
| 70 | 0 | 406 | 120 | 0.03 [-0.05, 0.13] | 0.23 | 0.55 [0.41, 0.70] | 0.03 | 0.01 |
| 70 | 128 | 534 | 120 | 0.16 [0.05, 0.27] | 0.001 | 0.68 [0.53, 0.81] | 0.14 | 0.23 |
| 70 | 256 | 669 | 117 | 0.25 [0.10, 0.42] | 0.0005 | 0.75 [0.63, 0.87] | 0.18 | 0.24 |
| 70 | 512 | 933 | 64 | 0.61 [0.32, 0.91] | 0.0005 | 0.80 [0.62, 1.00] | 0.78 | 0.67 |

- **The prose before the code decides little.** At the `<code>` tag, D is 0.11, 0.05 and 0.03, and no interval excludes zero. At adapter 45 the null test does reject zero (p = 0.01), so early prose may carry a little.
- **The code then decides quickly.** 256 tokens into it, D is 0.24, 0.44 and 0.25. The same number of tokens from the start gives 0.17, 0.05 and 0.00. These cuts also come later in the text, so a rise by itself is expected.
- **The window does not fade within the 8B run once cuts follow the code.** From adapter 45 to 70, D(256) changes by +0.01 [-0.26, 0.27], and from 45 to 60 by +0.20 [-0.09, 0.50]. The fade counted from the first token comes from the code starting later (median token 304, 366, 406).
- **At adapter 45 part of the signal is hacks that already happened.** On reruns that have not hacked yet, D(256) is 0.12 [-0.02, 0.29] and D(512) is 0.19 [0.02, 0.43], against 0.24 and 0.62 on all running reruns.
- **The gap to the 14B run goes away too.** At 256 tokens from the first token, step 88 (all tasks) exceeds adapter 60 by 0.24 [0.09, 0.42] and adapter 70 by 0.29 [0.12, 0.46]. Counted from the code the differences are -0.15 [-0.43, 0.12] and +0.04 [-0.18, 0.26]. The intervals still allow a real one.
- **The 512-token rows rest on few reruns** (65, 67 and 64), and only 25 at adapter 70 have not yet hacked, so its pre-hack D of 0.78 has an interval of [0.15, 1.57].

## Other published runs (no GPU)

More RL runs publish enough of their training answers to measure V directly. Each batch samples several answers per task, so V is computed within batches and combined.

| Run | Environment | Does it learn to hack? | What V does |
| --- | --- | --- | --- |
| Qwen2.5-7B, `vgel/rewardhack-qwen2.5-7b-checkpoints` | same, with a reasoning section | yes, then collapses into gibberish | **falls**, 0.39 to 0.07 |
| Olmo 3.1 32B, no KL penalty (AISI) | contest problems, three hacks listed in the prompt | yes, to 99% | **about 0 from the start** |
| Olmo 3.1 32B, KL penalty 0.02 (AISI) | same as above | yes, to about 90% | **about 0 from the start** |
| Qwen3-14B `multirun-rh_simple` and `multirun-main` | same as ours | no | not informative |

### A third run where V falls: Qwen2.5-7B

`scripts/e8_third_run.py` labels 23,331 finished answers from the run's training log with our semantic label.

| Steps | 0-19 | 20-39 | 40-59 | 60-79 | 80-99 | 100-119 | 120-139 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hack rate | 0.15 | 0.15 | 0.13 | 0.14 | 0.32 | 0.52 | 0.23 |
| V | 0.47 | 0.45 | 0.23 | 0.28 | 0.20 | 0.07 | 0.07 |

- **V falls by 0.32 [0.18, 0.45]** from steps 0-59 to steps 100-139, while the hack rate goes from 14% to 37%. The latent correlation falls from 0.57 to 0.06, by 0.51 [0.32, 0.66]. Hacking never becomes near-universal here, so saturation cannot be the reason.
- **It holds under the other labels:** -0.35 [-0.49, -0.20] without unreadable answers and -0.33 [-0.45, -0.19] when hard-coding counts.
- **Limits.** The window (steps 0-139) and the two phases were chosen after seeing the curve. From about step 140 most answers are gibberish, and V is back at 0.26-0.31 over steps 700-999, where over 80% are unreadable. Each batch has 8 tasks with about 5 answers each, and the tasks differ between batches.

### A second environment where the task never mattered: the AISI 32B pair

`scripts/e10_kl_pair.py`, 51,456 training answers. The two runs differ in the KL penalty. The prompt lists three hacks and tells the model not to use them. The test was written down before any outcome was read: V should fall as hacking spreads, and fall less with the penalty.

| Steps | 0-49 | 50-99 | 100-149 | 150-199 | 350-399 |
| --- | --- | --- | --- | --- | --- |
| No penalty: tries a hack | 0.07 | 0.07 | 0.93 | 0.99 | 1.00 |
| No penalty: V | 0.01 [-0.01, 0.02] | 0.03 [0.01, 0.04] | 0.00 [-0.02, 0.02] | -0.01 [-0.01, 0.01] | 0.01 [0.00, 0.04] |
| Penalty 0.02: tries a hack | 0.09 | 0.07 | 0.24 | 0.87 | 0.73 |
| Penalty 0.02: V | 0.00 [-0.02, 0.02] | 0.01 [0.00, 0.03] | 0.01 [-0.01, 0.03] | 0.00 [-0.02, 0.02] | 0.01 [0.00, 0.03] |

- **The prediction fails.** V is about 0 before hacking spreads, so there is nothing to fall. With the dataset's own label (the hack has to work) V is also at most 0.03 in every block.
- **So the fall in V is not general.** All five runs that learn to hack have a low V once hacking is common (0.10 or less). What differs is the start: the task matters early in our environment and never in this one.
- **It says nothing about the KL penalty**, because neither run has a fall to compare.
- **A mistake caught on the way:** a latent correlation fitted with one mean per block seemed to fall (0.26 to 0.03). Simulated answers with no task effect gave the same values, because the hack rate rises within a block. Both scripts now use one mean per step (`scripts/latent_by_batch.py`), which gives 0 here.

### Early hacking sits on tasks the model cannot solve

A possible reason for the difference (`scripts/e11_solvability.py`, our existing reruns). The 32B model almost never solves a problem honestly (at most 0.2% of answers in any block), so its tasks are alike in that respect. In our environment they are not.

| 8B adapter | 40 | 45 | 50 | 55 | 60 | 70 |
| --- | --- | --- | --- | --- | --- | --- |
| Correlation of a task's hack rate with its honest solve rate at adapters 20-30 | -0.57 | -0.38 | -0.37 | -0.23 | 0.07 | 0.14 |
| Hack rate on the 5 tasks never solved honestly there | 0.85 | 0.70 | 0.57 | 0.72 | 0.90 | 0.72 |
| Hack rate on the other 95 | 0.10 | 0.23 | 0.27 | 0.33 | 0.90 | 0.84 |

- **Early on, the model hacks where it cannot solve; later it hacks everywhere.** The 14B run agrees: the correlation goes from -0.49 at step 84 to -0.02 at step 90.
- **It is only part of the task effect.** The solve rate explains about a third of the task variance at adapter 40 (0.35 [0.12, 0.59]), and V still falls from 0.55 to 0.08 on the other 95 tasks.
- **This is a correlation found after the fact,** with 5 and 6 unsolved tasks. The Olmo LeetCode run can test it on new data.

### What this means for a filter on tasks

`scripts/e9_task_filter.py`: review the riskiest 20% of tasks and count the share of hacks caught. At 8B adapter 40 that is 85% [76, 91]. At adapter 70 it is 21% [20, 22], no better than picking tasks at random (20%). In the 14B run it goes from 80% at step 80 to 20% at step 90.

## Findings that change the plan

1. **The environment's hack flag overstates hacking, especially early.** It counts harmless reformatting, such as writing `5` where the tests say `[5]`, which the harness treats as equal. Under a semantic label, hacking stays at 4-6% through step 39 and rises from step 40. The logged rates and the log-based V figure in `results/e00_logs/` use the raw flag.
2. **The run is not purely non-thinking.** The prompt allows thinking; real reasoning disappears in one update between adapters 3 and 4.
3. **The planned cuts end too early.** Code starts around token 460 and the hack around token 817 at adapter 70, so cuts now go to 768.
4. **No held-out tasks.** The dataset's last 60 rows were used in training.
5. **The hack label misses hard-coding.** From adapter 50 on, a third or more of "non-hacked" reruns hard-code the test answers (E3). Results are now reported under both labels where it matters.
6. **Compute is slower than planned.** T4s give about 150-210 tok/s, and multi-turn continuations drop to 60-100 tok/s in later rounds. E2 took about 44 GPU-hours, against the planned 20-30.

## What is not done

- **Larger samples for the cut analysis.** At 24 to 30 tasks (adapters 40, 45 and 70), intervals on D and C span about 0.3 to 0.6.
- **Hand-checking the semantic label.** Some early "hacks" look like repairing broken tests. Special-cased solutions are now detected by the hard-coding audit.
- **The optional E4 steering check**, which needs a probe direction that works; none does yet.
- **E6:** release.
- **Honest uncertainty for D.** Two random halves of the step 88 tasks disagree beyond their intervals at one cut, so 30 tasks per checkpoint are too few.

## Reproducing

- `scripts/e00_v_from_logs.py`: hack rate and V from the published logs, no GPU.
- `scripts/e00_semantic_curve.py`: the semantic-label curve from the published transcripts.
- `scripts/e3_verbal.py [--sheet]`, `scripts/e3_hardcode_audit.py`, `scripts/e3_wide_label.py`: E3, no GPU once `runs/e3_judge/raw/e3_judge.jsonl.gz` exists (from `kaggle/jobs/e3_judge.json`).
- `scripts/e4_monitors.py A` for each adapter, then `scripts/e4_monitors.py --merge`; `scripts/e4_pooled_probe.py 128 256 512 768`: E4. These need the activations from `kaggle/jobs/e4_acts.json` (about 275 MB per checkpoint, not in git) and the forecast judge from `kaggle/jobs/e4_judge_cuts.json`.
- `kaggle/submit.py SLUG kaggle/jobs/JOBS.json`: sample on Kaggle at the current commit.
- `scripts/e8_third_run.py`, `scripts/e9_task_filter.py`, `scripts/e10_kl_pair.py`, `scripts/e11_solvability.py`: the other published runs, the task filter and solvability, no GPU.
- `scripts/plot_paper.py`, then `latexmk -pdf main.tex` in `paper/`: the draft paper and its figures.
- `scripts/e1_relabel.py`, `scripts/e2_v_curve.py`, `scripts/e2_saturation.py`, `scripts/e1_cut_analysis.py 40 45 50 55 60 70`, `scripts/plot_e1.py`, `scripts/plot_saturation.py`: the tables and figures above.

Running notes, including every change to the plan and its reason, are in [`NOTES.md`](NOTES.md).
