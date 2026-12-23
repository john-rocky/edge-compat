---
family: qwen3_5
license: apache-2.0
model_id: qwen35-2b
source_url: https://huggingface.co/Qwen/Qwen3.5-2B
task: text-generation
---

# qwen35-2b

| | |
|---|---|
| **Task** | text-generation |
| **Family** | qwen3_5 |
| **Source** | https://huggingface.co/Qwen/Qwen3.5-2B |
| **License** | apache-2.0 |

## Conversion

| | |
|---|---|
| **Tool** | litert-torch, pinned base + Qwen3.5 hybrid patch (same v4 rank-<=4 chunk kernel as the 0.8B/4B); no model-specific additions — the 2B trips neither 4B wall litert-torch 115a136 + qwen35_hybrid_litert_torch.patch (unchanged from the 4B regeneration of 2026-08-14) |
| **Command** | `python convert_qwen35_hybrid.py Qwen/Qwen3.5-2B out_ship_2b  # full default set of prefill graphs; then scripts/set_activation_type.py --type fp32` |
| **Quantization** | int8 dynamic on linears + embedding (wi8fc); convs and the delta rule float; fp32 activations declared (GPU requirement) |

## Artifacts

| File | SHA-256 | Size (MB) |
|---|---|---|
| `Qwen3.5-2B_int8.litertlm` | `86c97baba6d3fb4109588562f0b9411e502c883be7fc2479f93ce3a6ea3efb6b` | 2018.54 |

## Performance

No benchmark data yet.

## Device runs (NPU / LiteRT-LM)

Model-level on-device results — measured behavior of this exact artifact on the recorded device, only meaningful together with that environment. Throughput is conditional on the measured prompt length (Prompt (tokens); '-' = the source stated none): rows differing only there are different measurements, not re-runs. Full records (failure classes, log evidence): `data/device_runs/0.16.0/2026-08-14/qwen35-2b__mac-m4-max.json`, `data/device_runs/0.16.1/2026-09-01/qwen35-2b__raspberry-pi-5.json`, `data/device_runs/prebuilt-adac974b/2026-10-12/qwen35-2b__pixel-8a.json`, `data/device_runs/prebuilt-adac974b/2026-10-13/qwen35-2b__galaxy-s26.json`, `data/device_runs/prebuilt-adac974b/2026-10-13/qwen35-2b__pixel-8a.json`.

| Device | Accelerator | Status | Full delegation | Output match | Prompt (tokens) | Latency p50 (ms) | Prefill tok/s | Decode tok/s | TTFT (ms) | Peak mem (MB) | Environment | Date | Provenance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| galaxy-s26 | gpu | pass | yes | - | 256 | - | 296.22 | 18.48 | 920 | 4671.8 | Galaxy S26 (SM-S942Q) · Qualcomm SM8850 · litert-lm prebuilt-adac974b · Android 16 | 2026-10-13 | measured |
| mac-m4-max | cpu | pass | - | - | 256 | - | 592.1 | 37.6 | 461.7 | - | mac-m4-max · litert-lm 0.16.0 | 2026-08-14 | measured |
| mac-m4-max | gpu | pass | - | - | 256 | - | 1485.71 | 114.34 | 181.1 | - | mac-m4-max · litert-lm 0.16.0 | 2026-08-14 | measured |
| pixel-8a | cpu | fallback | no | - | 256 | - | 140.34 | 9.69 | 1930 | 3085.09 | Pixel 8a · Tensor G3 · litert-lm prebuilt-adac974b · Android 16 | 2026-10-13 | measured |
| pixel-8a | gpu | load_failed | - | - | - | - | - | - | - | - | Pixel 8a · Tensor G3 · litert-lm prebuilt-adac974b · Android 16 | 2026-10-12 | measured |
| raspberry-pi-5 | cpu | pass | - | - | 256 | - | 55.1 | 4.25 | 4881.2 | 3863.0 | Raspberry Pi 5 Model B Rev 1.1 · Broadcom BCM2712 · litert-lm 0.16.1 · Linux-6.18.34+rpt-rpi-2712-aarch64-with-glibc2.41 | 2026-09-01 | measured |

## Pitfalls

- The 2B needs no model-specific change: linear-attention heads are ungrouped (16 k / 16 v, ratio 1), so the repeat_interleave branch that the GPU delegate rejects on the 4B is never traced, and the full default set of prefill signatures fits a 12 GB iPhone (GPU peak 5.33 GB during engine creation; the 248k-vocab per-signature cost is weight-size-dependent).
- fp32 activations mandatory on GPU (family requirement, declared in the bundle TOML).
- Checks on the shipped file: FP parity 48 positions top-1/top-5 100% / Pearson 1.0000 / KL ~0 (split harness scripts/parity_logits_bigmodel.py over an export with only the decode and prefill 32 / 16 signatures); 8-question check 8/8 on CPU and GPU on litert-lm 0.15.0 AND 0.16.0; prompt-length check CPU 40/40 + GPU 20/20; iPhone 17 Pro Metal composite 8-question test word-for-word identical to HF fp32 through answer 7 — including the model's own arithmetic slip on Q1 — then int8 diverges by one end-of-turn token and adds a correct 8th answer (24.33 tok/s decode / 237.7 prefill / TTFT 0.73 s / peak 5330 MB; CPU 16.17 / 206.5 / TTFT 0.77 s / peak 1522 MB). Mac bench (0.16.0, cache no, p256/d256, quiet): GPU 1485.71/114.34 TTFT 0.18 s vs CPU 592.1/37.6 TTFT 0.46 s.
- Honest quality note (HF card): on the composite 8-question test the CPU int8 path degrades hard at 2B scale — 3 of 8 answers, deterministically identical on Mac and iPhone (backend property, not device flakiness); single-question checks are 8/8 on every backend and both runtime versions. GPU is the fidelity path for this file.
- Pixel 8a (8 GB Android): GPU delegation is clean (zero rejections, 16865/16865 nodes on every compiled signature) but engine creation OOMs the phone — it rebooted mid-init; the fp32-expanded weight buffers exceed device RAM. CPU is separately blocked on this phone with 97% of its storage used: the XNNPACK weight cache needs ~another file-size of free disk and aborts with ENOSPC; --disable_weight_cache, --disable_cache=true and --cache_dir=:memory all fail to prevent the cache write on the pinned v0.16.0 litert_lm_main binary (2026-08-14). Apple-hardware-first release.

---

_Rendered by `edge-card` from `card.json` (the source of truth); edit the inputs, not this file._
