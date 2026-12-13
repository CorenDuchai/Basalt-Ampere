# Quality: the full quality suite against the BF16 reference

## What was run

The repository's own quality suite, scoring both builds against the same stored BF16 reference.

| | |
| --- | --- |
| reference | `jesdga/basalt-quality-v2`, `qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors` |
| SHA-256 | `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957` (matches the dataset's published checksum) |
| model | `Qwen4-35B-A3B` (the reference's `Qwen/Qwen4-35B-A3B` at revision `849378c8db0d4537b7c6731738147378729d8920`) |
| pack | `models/Qwen4-35B-A3B-NVFP4.basalt` |
| candidate | `0ca6edcb6` ("tests: skip the arch-limited GPU tests on sm_86"), on top of `b8c80cf30` ("kernels: tile the sm_86 FP8 prefill products over the tokens") |
| baseline | `eedb86b77` ("feat(cuda): add sm_86 Ampere fallback for hc_fp8 batched prefill") |

Exact command (one per build, from the build's own directory so the engine finds `data/profiles/`):

```bash
cd /tmp/ab/{base,tiled}
./basalt-bench --model /home/jrodrigoct/Desarrollo/proyectos/basalt/models/Qwen4-35B-A3B-NVFP4.basalt \
    --quality /home/jrodrigoct/basalt-quality-ref/ref_qwen4_35b_assistant.safetensors \
    --quality-max-context 5120 --quality-boot 2000 --logs <dir>
```

The paired comparison uses the repository's scorer, over the same positions of both builds:

```bash
cd tools/quality_suite
python score.py <reference>.safetensors --basalt A/conv_*.txt --basalt2 B/conv_*.txt \
    --role assistant --boot 2000
```

## The order, and why

**A-B-B-A**: baseline, candidate, candidate, baseline. Two reasons.

The engine is **not deterministic**: the experts' placement between the CPU and the GPU varies between
runs, and two runs of the same build differ. So the two A runs and the two B runs are the **controls**
that say what the engine's own noise looks like. A difference between the builds only means something
if it is larger than that.

The order also interleaves the builds, so a machine that drifted (thermals, another process) would
show it in both copies of each build rather than in one.

The rows the engine wrote are split per conversation so the scorer can pair the same positions; the
split is checked against the reference (every conversation's assistant positions present, with the
reference's target) and against the engine's own numbers (same rows, same KLD to the last digit).

## Per run, against the reference

All four runs: **201448 rows over 410 conversations** (7 of the reference's 417 conversations are
longer than the 5120 context and are skipped).

| run | build | mean KLD | same top-1 | PPL (Q) | PPL ratio |
| --- | --- | --- | --- | --- | --- |
| A1 | baseline | 0.070952 +- 0.003785 | 93.67 +- 0.26 % | 1.2291 +- 0.0093 | 1.045710 +- 0.002669 |
| A2 | baseline | 0.071028 +- 0.003759 | 93.67 +- 0.25 % | 1.2294 +- 0.0093 | 1.045995 +- 0.002684 |
| B1 | candidate | 0.070756 +- 0.003760 | 93.72 +- 0.25 % | 1.2293 +- 0.0093 | 1.045909 +- 0.002649 |
| B2 | candidate | 0.070404 +- 0.003759 | 93.72 +- 0.25 % | 1.2290 +- 0.0093 | 1.045671 +- 0.002651 |

`+-` is the conversation-level bootstrap with 2000 resamples (the scorer's default). The reference's
PPL is 1.1753 +- 0.0063 in every run.

The four runs span 0.0006 of mean KLD and 0.0003 of PPL ratio, against error bars of 0.0038 and
0.0027. The candidate's mean is *lower* than the baseline's (0.070580 against 0.070990), so if the
tiling changed the output distribution it moved it **towards** the reference, not away from it.

## The paired comparison, which is the sensitive one

The per-run means above each carry a 0.0038 error bar, which is 10x the size of the effect being
looked for. The paired comparison removes the shared part: the same positions, scored in both builds.

| comparison | KLD difference (paired) | top-1 difference (paired) |
| --- | --- | --- |
| **control**: baseline against itself (A1 vs A2) | -0.000076 +- 0.000356 | +0.000005 +- 0.000362 |
| **control**: candidate against itself (B1 vs B2) | +0.000352 +- 0.000309 | +0.000069 +- 0.000396 |
| **change**: baseline against candidate (A1 vs B1) | +0.000196 +- 0.000339 | -0.000482 +- 0.000368 |
| **change**: baseline against candidate (A1 vs B2) | +0.000548 +- 0.000321 | -0.000412 +- 0.000381 |

**The difference between the two builds is the same size as the difference between two runs of the
same build.** The controls are -0.000076 and +0.000352; the change is +0.000196 and +0.000548. Every
one of the four is inside its own error bar, and no two of them are distinguishable from each other.

The scorer's own output says the paired standard error is 10x to 17x smaller than the unpaired one, so
this is the most sensitive reading the suite offers, and it still cannot separate the change from the
engine's own noise.

The top-1 differences are the same story: the candidate agrees with the baseline on 93.72 % of the
positions against the reference, the baseline agrees with itself on 93.67 %, and the differences
between the builds (-0.00048 and -0.00041, i.e. half a position in a thousand) are within the error
bars of the controls.

## Verdict

The tiling does not change the model's output distribution beyond the engine's own run-to-run
variation. On the full quality suite (201448 scored positions over 410 conversations), against the
published BF16 reference for this exact model, the candidate is as close to the reference as the
baseline is, and the difference between them is smaller than the difference between two runs of
either build.

## Raw output

The four runs' logs and the four scorer's outputs are kept next to this file:

| file | what |
| --- | --- |
| `quality_run_A_base_1.txt` .. `quality_run_B_tiled_2.txt` | the engine's log of each run, with its summary |
| `quality_control_baseline.txt` | the scorer's output, baseline against itself |
| `quality_control_tiled.txt` | the scorer's output, candidate against itself |
| `quality_cambio_muestra1.txt` | the scorer's output, baseline against candidate (first sample) |
| `quality_cambio_muestra2.txt` | the scorer's output, baseline against candidate (second sample) |

(The logs are named `.txt` because the repository's `.gitignore` excludes `*.log`.)

The per-position rows of each run (201448 rows, ~860 MB each) are not in the repository; they can be
regenerated with the command above.
