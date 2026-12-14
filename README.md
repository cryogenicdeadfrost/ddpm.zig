## ddpm.zig

> A **Denoising Diffusion Probabilistic Model** (Ho et al., 2020) built from souls of developers, and questionable life choices—**all in one Zig file**. (omg again)
> No PyTorch. No BLAS. No `libpng`. No 4 GB Nvidia Cards!!! (thank you Nvidia) 
> Just you, `zig 0.13.0`, 64-byte aligned memory slabs, and 1,000 reverse Markov steps on the potato PC.(ain't noone got money for ts)

![Denoising Animation](denoise.gif)

---

## Why?

Because I have permanent brain damage from using C in my last project.

Modern image, video, and protein-folding models all trace back to **Ho et al. (2020)** and yet almost every implementation hides the actual mechanics behind 14 layers of `diffusers`, `einops`, and autograd bullshit.

So I threw all of that in the bin and hand-wrote (again):
- The **forward noise jump** and **1,000-step reverse Markov chain** (Algorithms 1 & 2, to the T).
- A **cache-tiled, `4×VEC` register-blocked SIMD GEMM** (`yoloGemm`) and `im2col`/`col2im`. (because I have issues)
- An **IEEE-754 bit-shifting SIMD `exp(x)`** polynomial (`evilFastExpVec`) because scalar `expf` inside SiLU was fucking my CPU.
- **Exact hand-derived backpropagation** through GroupNorm, SiLU, Conv3x3, strided downsampling, nearest upsampling, skip concatenations, and bottleneck 2D Self-Attention. (i'm kidding Claude did the formulas!!)
- A **zero-dependency GIF89a encoder** because viewing `.ppm` files on Windows is a form of war crimee.

If you can read Zig (and understand a few unhinged function), you can understand Diffusion down to the silicon.(like I did lmao)

---

## What’s Inside

- **Faithful Ho et al. (2020) Math:** Linear variance schedule ($\beta_1 = 10^{-4} \to \beta_T = 0.02$, $T = 1000$), Eq. 4 forward diffusion, $L_{\text{simple}}$ MSE objective, Algorithm 2 reverse sampling with posterior variance $\tilde{\beta}_t$, and EMA shadow weights.
- **Full Paper U-Net:** Sinusoidal timestep embeddings + 2-layer MLP, Pre-Norm `ResBlock(t)` (GroupNorm $\to$ SiLU $\to$ Conv3x3 + time projection), 2× strided Conv downsampling, **bottleneck 2D Self-Attention**, and 2× upsampling with skip connections.
- **Bare-Metal CPU Performance:**
  - 64-byte aligned flat memory arenas (`carveTheSlab`)—zero allocations inside the training or sampling loop. (you ain't reading all this man)
  - Portable `@Vector` SIMD auto-sized to your CPU (`AVX2` / `AVX-512` / `NEON`). (huge benefits for the 4 people that'll run ts)
  - Lock-free multi-threaded mini-batching via `std.Thread.Pool` (per-thread scratchpads, zero false sharing, SIMD gradient reduction).
  - Fused SIMD Adam + global L2 norm clip + EMA in one flat sweep (`pleaseConverge`) with cosine LR warmup/decay. (nah man this was not good)
- **Standard Benchmark Loaders (Zero-Dep):** Native raw binary readers for **Fashion-MNIST / MNIST** (`IDX3-UBYTE`), **CIFAR-10** (`32×32` RGB `.bin` with `--class` filtering), plus a built-in 16×16 procedural dataset fallback so it runs immediately with zero downloads.
- **Paper-Faithful Validation (`eval`):** Held-out $L_{\text{simple}}$ MSE across low/mid/high noise buckets, **Exact Variational Lower Bound in Bits/Dim (Eq. 5–7)**, 1-step $\hat{x}_0$ **PSNR (dB)**, and a **Nearest-Neighbor Memorization Audit** (`nn_audit.ppm`).
- **Visuals Out of the Box:** Live 24-bit ANSI half-block (`▀`) terminal denoising, `.ppm` grids (`samples.ppm`), denoising filmstrips (`filmstrip.ppm`), and looping 4× upscaled `denoise.gif`.

Pure Zig 0.13.0 standard library. Absolute Cocaine!

---

## Quick Start

### 1) Verify the Calculus First (cause I did it lol)

Runs `evilFastExp` accuracy tests and a central finite-difference **gradcheck** across the full 3-channel RGB U-Net:

```bash
zig test ddpm.zig
```

### 2) Build With Native SIMD (always!)

```bash
zig build-exe ddpm.zig -O ReleaseFast -mcpu=native
```

### 3) Run Immediately (No Dataset Download Needed)

```bash
./ddpm train --steps 400 --batch 8
```

### 4) Train on a Real Benchmark

**Fashion-MNIST (28×28 grayscale — best speed-to-payoff on CPU):**
```powershell
# Download & extract train-images-idx3-ubyte from Zalando's Fashion-MNIST repo, then:
.\ddpm.exe train --mnist train-images-idx3-ubyte --steps 1000 --batch 8 --channels 24
```

**CIFAR-10 (32×32 full-color RGB):**
```powershell
# Download & extract cifar-10-binary.tar.gz, then train on e.g. class 6 (frogs) or class 1 (cars):
.\ddpm.exe train --cifar cifar-10-batches-bin/data_batch_1.bin --class 6 --steps 1200 --batch 8 --channels 32
```

Add `--resume` anytime to keep training from `ddpm.bin`.

---

## Usage & CLI Flags

```bash
# Train (saves ddpm.bin, runs self-check, dumps filmstrip.ppm + denoise.gif + nn_audit.ppm)
./ddpm train [--mnist <file> | --cifar <file> [--class 0..9]] \
             [--steps 1000] [--batch 8] [--channels 24] [--lr 1e-3] \
             [--threads N] [--save-every 250] [--max-imgs 5000] [--resume]

# Run held-out Table-1 style evaluation on saved ddpm.bin
./ddpm eval --mnist train-images-idx3-ubyte

# Sample a 2x2 grid + filmstrip + denoise.gif + memorization audit
./ddpm sample --mnist train-images-idx3-ubyte
```

---

## The Self-Check (Did I Actually Learn?)

Staring at a noisy MSE number and praying is not science. `isItActuallyLearningOrLyingToMe()` evaluates your EMA weights on the held-out 10% validation split using the actual metrics from Ho et al. (2020):

1. **Noise-Bucket MSE vs. Trivial Baseline:** Compares held-out $L_{\text{simple}}$ across low ($t \in [1, 333)$), mid ($[333, 666)$), and high ($[666, 1000)$) noise against predicting $\hat{\epsilon} = 0$ (`MSE = 1.0000`).
2. **Exact Variational Lower Bound (Bits/Dim, Eq. 5–7):** Computes $L_0$ (discretized Gaussian NLL via Abramowitz-Stegun `erf`), $\sum L_t$ (closed-form posterior KL), and $L_T$ (prior KL). Uniform random pixels = `8.00 bpd`; lower means the model actually compressed the data distribution.
3. **1-Step $\hat{x}_0$ PSNR (dB):** Measures clean image reconstruction quality at $t \in \{100, 300, 500, 800\}$.
4. **Memorization Audit (`nn_audit.ppm`):** Scans the training split for the closest L2 pixel match to every generated sample and writes a side-by-side `[Generated | Nearest Train]` strip with RMSE—proving it's synthesizing novel images, not copy-pasting.

---

## Architecture Cheat-Sheet (ts is ai slop btw)

```text
x_t ──► [Conv3x3] ──► [ResBlock + t] ──────────────────────────► (skip1) ──┐
                            │                                              │
                      [Downsample /2]                                      │
                            │                                              │
                      [ResBlock + t] ────────────────► (skip2) ──┐         │
                            │                                    │         │
                      [Downsample /2]                            │         │
                            │                                    │         │
            [Res + t] ─► [2D Self-Attn] ─► [Res + t]             │         │
                            │                                    │         │
                     [Upsample 2x] ─► [Concat] ◄─────────────────┘         │
                            │                                              │
                      [ResBlock + t]                                       │
                            │                                              │
                     [Upsample 2x] ─► [Concat] ◄───────────────────────────┘
                            │
                      [ResBlock + t] ─► [GN -> SiLU -> Conv3x3] ──► eps_hat
```

---

## Reading Guide (Like you guys read)

| What | Function / Section in `ddpm.zig` |
|---|---|
| Deterministic PRNG (`xoshiro256**`) | Section 1 (`Rng`) |
| SIMD `exp(x)` & `4×VEC` blocked GEMM | Section 2 (`evilFastExpVec`, `yoloGemm`) |
| GroupNorm, SiLU, Conv2D, Upsample | Section 3 (`im2col`, `col2imAcc`, `groupNormBwdAcc`) |
| Linear $\beta$ schedule & Eq. 4 noise | Section 4 (`Schedule`, `slapNoiseOnIt`) |
| 64-byte aligned arena & per-thread workers | Section 5 (`carveTheSlab`, `Model`, `Worker`) |
| Full U-Net forward & exact backward | Section 6 (`doTheUnetThing`, `undoTheUnetThing`) |
| Thread pool, cosine LR, fused Adam + EMA | Section 7 (`trainWorkerChunk`, `pleaseConverge`) |
| Algorithm 2 reverse sampling | Section 8 (`unfuckTheStatic`) |
| MNIST / Fashion-MNIST / CIFAR-10 loaders | Section 9 (`loadMnistIdx`, `loadCifar10Bin`) |
| ANSI truecolor, `.ppm`, & GIF89a encoder | Section 10 (`renderAnsi`, `writeDenoiseGif`) |
| Exact VLB BPD, PSNR, & NN audit | Section 11 (`isItActuallyLearningOrLyingToMe`, `auditMemorization`) |
| Finite-difference gradcheck | Section 13 (`zig test ddpm.zig`) |

---

## Limits & Scope

- **CPU-only, educational, and aggressively bare-metal.** No GPU, no FlashAttention, no DDIM/DPM-Solver shortcuts, no classifier-free guidance.
- Sampling runs all **1k reverse steps** faithfully as in Ho et al. (2020), so generating a 2×2 grid on CPU takes a few seconds to a minute depending on `--channels` and resolution.
- Pinned to **Zig 0.13.0** (Zig's stdlib loves breaking fuck you man).

---

## FAQ

**Q:** Why are half the functions named like a mental insane man wrote em?  
**A:** Because a mentally challenged "programmer" *did* write them, and `unfuckTheStatic()` is objectively better than `performReverseStochasticMarkovTransitionStep()`.

**Q:** My samples still look blurry after 300 steps.  
**A:** Idk man go ask Nano Banana or something. But Diffusion models are greedy for gradient steps. Run `--steps 1500` (or keep chaining `--resume`) and watch `eval`'s Bits/Dim and PSNR climb.

**Q:** Why did you write a GIF encoder from scratch?  
**A:** Because I have deep depression and Carpal Tunnel Syndrome.

---

## License

MIT cause ain't noone cares man

---

### TL;DR

```bash
zig test ddpm.zig && zig build-exe ddpm.zig -O ReleaseFast -mcpu=native && ./ddpm train
