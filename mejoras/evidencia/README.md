# Evidence: sm_86 FP8 prefill token tiling

Everything here is reproducible from the repository at the revisions listed below.

## Revisions

| | |
| --- | --- |
| candidate | `0ca6edcb6d9a295d194925469b2bae62dd3e0a35` (branch `ampere-prefill-fix`) |
| baseline | `eedb86b77df943c808aac0bb3174c5e0c1368b4f` (the commit before the change) |
| candidate commit 1 | `b8c80cf30` "kernels: tile the sm_86 FP8 prefill products over the tokens" |
| candidate commit 2 | `0ca6edcb6` "tests: skip the arch-limited GPU tests on sm_86" |

## Hardware and configuration

| | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3060 12 GB, compute capability 8.6 (Ampere) |
| CPU | AMD Ryzen 7 5700X, 8 cores / 16 threads, DDR4-3600 |
| OS | Ubuntu 26.04.1, CUDA 13.3.73, driver 580.x |
| model | `models/Qwen4-35B-A3B-NVFP4.basalt` (Qwen4-35B-A3B, NVFP4) |
| expert placement | the VRAM expert tier from `data/profiles/qwen4exp-40x256.prof`, the profile the model pack names; the CPU expert tier with `--pool-workers 2` |
| power limit | not set: this is a consumer card with no power limit configured, so none is reported |

## What changed

Ampere has no FP8 tensor cores, so the prefill's FP8 products converted every weight and activation from
E4M3 to float in software, once per token. The conversion was 94 % of the prefill's GPU time: the mix
kernel's SASS is 114 `PRMT` and 102 `LOP3.LUT` against 6 `FFMA`.

The two kernels that carried the prefill now convert a block once into BF16 and reuse it for every token
in the block:

- `gr_up_mix_f8_ampere` (the hyper-connection up product's mix)
- `fp8_a8_gemm_ampere` (the FP8 A8 product)

A call's bits do not depend on the number of tokens it processes: the accumulator stays in a register
across the whole k, so the same row's sum is the same whatever the block's width.

## Parity

Two new tests, built only on `sm_86` (`BASALT_CUDA_CC LESS 89`):

- `tests/kernels/fp8_a8_gemm_ampere_test.cu`: the tiled product against the GEMV kernel it replaces and
  against a CPU product; the bits across widths (0 of 131072 outputs differ), a sentinel check and the
  zero token.
- `tests/kernels/gr_up_mix_f8_ampere_test.cu`: the tiled mix against the GEMV kernel it replaces and against
  a CPU product; the bits across widths (0 of 262144 outputs differ).

Both pass, as does the repository's own `fp8_a8_gemm_test`.

## Performance: the prefill

RTX 3060 12 GB, Qwen4-35B-A3B-NVFP4, a 3998-token prompt, the engine run directly with the same token
file for both builds. A-B-B-A, in run order:

```
A baseline  22453.5 ms   178.1 tok/s
B tiled     2211.1 ms   1808.1 tok/s
B tiled     2209.3 ms   1809.6 tok/s
A baseline  22417.6 ms   178.3 tok/s
```

**10.1x** (178 -> 1809 tok/s), with a spread of 0.08 % between the two runs of each build. Time to first
token: 31201.8 ms -> 9547.2 ms.

Per call, from nsys (`nsys profile --trace=cuda --sample=none`):

| kernel | baseline | tiled |
| --- | ---: | ---: |
| `gr_up_mix_f8_ampere` | 205.2 ms/call (68.0 %) | 6.3 ms/call (25.0 %) |
| `fp8_a8_gemm_ampere` | 80.0 ms/call (26.0 %) | 4.1 ms/call (16.0 %) |
| the `hc_fp8` group's share of the prefill's GPU time | 94 % | 41 % |

## Performance: the decode

64 tokens, A-B-B-A, in run order:

```
A baseline   518.3 ms   123.47 tok/s
B tiled      509.2 ms   125.69 tok/s
B tiled      512.0 ms   124.99 tok/s
A baseline   514.5 ms   124.38 tok/s
```

516.4 ms against 510.6 ms on the means: within the run-to-run spread, no regression. The decode does not
use either changed kernel (`gr_up_mix_f8` appears only under `src/models/qwen4exp/prefill/`).

## Quality

The full quality suite against the published BF16 reference for this exact model
(`jesdga/basalt-quality-v2`, `qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors`, SHA-256 verified
against the dataset's published checksum): **201448 scored positions over 410 conversations**, for both
builds, in A-B-B-A order.

| | mean KLD | same top-1 | PPL ratio |
| --- | --- | --- | --- |
| baseline | 0.070990 (mean of two runs) | 93.67 % | 1.045853 |
| candidate | 0.070580 (mean of two runs) | 93.72 % | 1.045790 |

Paired, over the same positions, the difference between the builds is **not separable from the
engine's own run-to-run variation**:

| comparison | KLD difference (paired) |
| --- | --- |
| control: baseline against itself | -0.000076 +- 0.000356 |
| control: candidate against itself | +0.000352 +- 0.000309 |
| change: baseline against candidate (sample 1) | +0.000196 +- 0.000339 |
| change: baseline against candidate (sample 2) | +0.000548 +- 0.000321 |

The full procedure, the per-run numbers, the exact commands and the raw output are in
[quality.md](quality.md).
