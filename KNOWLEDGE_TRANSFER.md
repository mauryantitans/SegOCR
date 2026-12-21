# SegOCR — Knowledge Transfer

> Everything you need to explain, defend, and demo this project in an interview.
> Author: Mourya Arnepalli · Northeastern University · Proposal April 2026, implementation May 2026.

---

## 1. The 30-second pitch

**SegOCR reformulates OCR as a single-pass, multi-class semantic segmentation problem.** Instead of the traditional detect → crop → recognize pipeline, every pixel is classified as background or one of 62 character classes (A–Z, a–z, 0–9). The class label of a pixel *is* the recognition result — detection and recognition are unified, so there is no crop boundary to lose information at and no detector error to propagate.

The enabling insight is the **oracle data generator**: because every character is rendered programmatically, the alpha channel of the rendered glyph *is* a pixel-perfect ground-truth mask. Arbitrarily large, perfectly labeled training data at zero annotation cost — something no real-world dataset provides at character-pixel granularity.

The whole system was trained on **free compute** (Colab T4s, then a 5-account Kaggle T4 ensemble), which forced a set of distributed-training and reproducibility engineering decisions that are themselves good interview material (§8).

---

## 2. Problem statement — why attack OCR this way?

Traditional OCR pipelines (detect text regions → crop → normalize → decode sequence) have structural failure modes:

| Failure mode | Why it happens | Why per-pixel classification helps |
|---|---|---|
| **Binarization dependency** | Low contrast / textured backgrounds break foreground separation | Learned features detect patterns below binarization thresholds |
| **Bounding-box limitations** | Boxes can't capture curved text or per-character rotation; info lost at crop edges | Pixel-level prediction is invariant to global geometry |
| **Error propagation** | Detector misses/merges are irrecoverable downstream | One pass; no handoff between stages |
| **Rigid assumptions** | Most systems assume horizontal, planar, well-resolved text | Training distribution covers rotation, curvature, deformation |

Target scenarios where conventional OCR fails: engraved/embossed text (pill imprints, metal plates), text on curved surfaces (bottles, cans), low-contrast text (watermarks), overlapping text, degraded documents, complex scene backgrounds.

**Core research question:** *Can character-level multi-class semantic segmentation, trained entirely on synthetic data, match or exceed dedicated OCR systems on challenging text?*

**Origin story (good to tell):** the project started from a practical problem — removing text that acted as *noise* in another image-processing pipeline. The binary "character vs. background" prototype worked, which prompted the question: if the model can find character pixels, can it also *identify* them? That generalization (2 classes → 63 classes) is SegOCR. The binary formulation survives as `--mode noise_removal` and the `binary_miou` metric.

### Positioning vs. prior work

| | CRAFT (2019) | Hi-SAM (2024) | SegOCR |
|---|---|---|---|
| Granularity | Character heatmap | Stroke→paragraph masks | Character-level pixel masks |
| Output | Bounding boxes | Binary text masks | **Multi-class character masks** |
| Recognition | No | No | **Yes — inherent** |
| Training data | Synthetic + weak supervision | Real annotated | **Fully synthetic, oracle labels** |

---

## 3. System overview

```
Font Library → Text Sampler → Renderer (the oracle) → Layout Engine
     → Compositor (+ 4-tier Background Generator) → Degradation Pipeline
     → image + semantic mask + instance mask + metadata          [Phase 1: generator]

Dataset → UNet (smp encoder) with 3 heads (semantic/affinity/direction)
       → Focal+Dice (+affinity BCE, +direction SmoothL1) loss
       → AdamW, warmup+poly, AMP, EMA, top-N checkpoint averaging  [Phase 2: training]

Logits → confidence gate → morphology → connected components
      → line clustering → reading order → text string             [Phase 4: decoder]

(Phase 3 = synthetic→real domain adaptation: designed, mostly stubbed — see §9)
```

Repo stats: **~9.5K lines of Python** (~5.5K library + scripts, ~2.9K tests), **185 tests in 24 files**, 32 commits (May 8–17, 2026). Config-driven throughout — every hyperparameter lives in `segocr/configs/default.yaml`, overridable via `--override key.path=value` on any CLI.

Character set (`segocr/utils/charset.py`): class 0 = background, classes 1–62 = characters. **Case-sensitive** — `A` and `a` are distinct classes. Tier 2 (+punctuation → 78 classes) and Tier 3 (+accented → 95+) are defined but Tier 1 is what's been trained.

---

## 4. Phase 1 — the synthetic data generator (the core contribution)

This is the most engineered part of the repo and where most interview depth lives. Pipeline order in `segocr/generator/engine.py`: background → (optional saliency) → render text → layout transform → composite → build instance/affinity targets → degrade + dilate masks → build direction field.

### 4.1 Renderer — the oracle (`generator/renderer.py`)

- Each glyph is drawn on a transparent RGBA canvas; **the alpha channel thresholded at 128 is the ground-truth mask.** No annotation tool ever touches the data.
- **2× supersampling**, then downsample: **LANCZOS for RGB, NEAREST for the mask.** This is a load-bearing detail — anti-aliasing on RGB is what makes synthetic images look real, but any interpolation on a class-ID mask creates fractional IDs (class 1.7 doesn't exist). This LINEAR-for-image / NEAREST-for-mask discipline is repeated in every geometric transform in the codebase.
- **The kerning trick:** the full string is drawn *once* so Pillow applies real kerning to the visible image; then each character is re-rendered *individually* at its kerned x-offset (computed via `font.getlength(prefix)` of the preceding substring) and that solo render's alpha becomes that character's mask. You get natural kerning *and* exact per-character masks. Overlaps resolve by z-order (later character wins), matching draw order.
- Output per text instance: RGBA strip, class mask, and per-character metadata (class ID, bbox, centroid, area).

### 4.2 Text sampling (`generator/text_sampler.py`)

- **70% corpus / 30% random.** Corpus text comes from weighted multi-corpus sampling — bundled mini-corpora (signs / receipts / names / numbers, so demos render "EXIT" and "TOTAL" rather than "XQZJW") plus optional Wikitext.
- **Adaptive rare-character oversampling:** natural English is heavily skewed ('e' ≈ 12.7%, 'z' ≈ 0.07%). The random 30% tracks the *running* character frequency across the generated dataset and boosts any character below uniform frequency by `rare_char_boost` — a closed feedback loop (the engine updates counts after every image) that self-balances the class distribution as generation proceeds.
- Case is sampled from a configured distribution (lower/upper/mixed/title).

### 4.3 Layout — 6 spatial modes (`generator/layout.py`)

| Mode | Weight | Technique |
|---|---|---|
| horizontal | 0.30 | none |
| rotated | 0.18 | `warpAffine`, canvas resized to rotated bbox so nothing clips |
| curved | 0.18 | sinusoidal / circular / bezier y-displacement via `cv2.remap` |
| perspective | 0.13 | random 4-point `getPerspectiveTransform` |
| deformed | 0.08 | coarse 4×4 random displacement grid, cubic-upsampled, `cv2.remap` (TPS-style elastic) |
| paragraph | 0.13 | stacks pre-rendered lines with sampled pitch/alignment — added after observing the model failed on document-style images |

Character metadata (centroids, bboxes) is pushed through the *same* transform matrices so labels stay aligned.

### 4.4 Backgrounds — 4-tier complexity curriculum (`generator/background.py`)

| Tier | Share | Content |
|---|---|---|
| 1 solid | 10% | solid colors, linear/radial gradients |
| 2 procedural | 20% | multi-octave value noise (small random grids cubic-upsampled per octave — deliberately *not* per-pixel Perlin, which would be Python-loop slow), colormapped or two-color blended |
| 3 natural | 50% | random crops from COCO/DTD, with a 200-image in-RAM preload buffer to amortize disk I/O |
| 4 adversarial | 20% | **text-like glyph patterns that are *not* labeled as text**, color-matched crops, dense clutter — teaches the model to ignore text-like structure |

Every tier has a fallback chain (tier 3/4 silently degrade to procedural if no images are downloaded), so **the generator never crashes and works out-of-the-box** before any external data exists.

### 4.5 Compositing (`generator/compositor.py`)

Six visual modes: standard, semi-transparent, textured fill, outline (mask minus its erosion), shadow, and **emboss** — the clever one: the binary mask is treated as a **height map**, Gaussian-blurred, Sobel gradients taken, and shaded by a random light angle. Text becomes a brightness modulation with *no color difference at all* — exactly the engraved/embossed regime where classical OCR dies.

Color strategy: 40% **contrast-aware** (picks a color meeting the real WCAG 4.5:1 luminance-contrast formula against the local background mean), 30% random, 30% deliberately **low-contrast** (background-mean ± 30 — near-camouflage hard examples). The class mask passes through compositing unchanged.

### 4.6 Degradation with mask-aware blur (`generator/degradation.py`)

Noise, JPEG compression (called out in-code as the single most impactful degradation for real-world generalization), brightness/contrast/gamma, optical distortion, shadows, occlusion — via albumentations plus hand-rolled ops.

**The subtle one: blur is pulled *out* of the albumentations `Compose` and applied manually** so the kernel size is known — then each class's mask region is **dilated by a matching radius** so the ground truth covers the visible blur "ghost." Semantic, instance, and affinity masks are dilated *together* (a bug fix in the git history: dilating only semantic clipped bboxes). All other degradations leave the silhouette unchanged and need no mask update.

### 4.7 Smart placement (`generator/saliency.py`)

30% of samples use **saliency-guided placement**: score = `(1 − local edge density) · (1 − local color variance)`, computed with box filters over Canny output and an `E[X²]−E[X]²` variance trick; candidate positions are evaluated in O(1) each via an **integral image**, then sampled uniformly from the top ~15% so identical backgrounds don't produce identical placements. The other 70% stay uniform-random — deliberately, because domain randomization *needs* the diversity. Honest limitation, documented in-code: it's image-space only (can't tell a wall from a sky).

### 4.8 Training targets (`generator/targets.py`)

Three targets derive from the semantic mask + metadata:

- **Instance mask** (uint16) — unique ID per character occurrence.
- **Affinity mask** — word grouping. Word IDs are assigned by a gap heuristic (new word when inter-character gap > 1.5× median character width per line), then `cv2.line` links are drawn between adjacent same-word centroids so the affinity head gets supervision *on the inter-character pixels*.
- **Direction field** (H, W, 2) — every foreground pixel gets a vector toward its instance centroid, normalized by the max magnitude in that instance. **Purpose: disambiguate rotation-symmetric glyphs** (M↔W, 6↔9, O↔0) — a rotated "M" and a "W" have identical silhouettes but opposite centroid-vector fields. This concern dates back to the first brainstorming notes.

**Storage decision:** only semantic + instance + metadata are written to disk; affinity and direction are **recomputed on the fly in the PyTorch dataset** (~1 ms CPU vs ~1 MB/sample disk — the float32 direction field would dominate storage).

### 4.9 Determinism

`generate_one(index)` seeds `random` and `np.random` **from the sample index**, so the same index always produces the same image. This is what makes the distributed story (§8) work: `--index-offset` gives each worker a mathematically disjoint, individually reproducible shard. Multiprocessing uses `spawn` context (Windows-safe) with `imap_unordered`.

---

## 5. Phase 2 — model and training

### 5.1 Architecture (`segocr/models/`)

- **UNet baseline** built on `segmentation_models_pytorch` (smp) — a deliberate choice to avoid the fragile mmcv/mmsegmentation dependency stack (SegFormer via mmseg is scaffolded but stubbed; mmseg doesn't install cleanly on Windows).
- Pragmatic twist: `smp.Unet` is configured with `classes = head_features` (32–64), i.e. **smp's segmentation head is repurposed as a shared feature projection**, and three thin 1×1-conv heads sit on top:

| Head | Output | Loss | Weight |
|---|---|---|---|
| semantic | (B, 63, H, W) | Focal CE (γ=2) + Dice | 0.5 + 0.5 |
| affinity | (B, 1, H, W) | BCE, pos_weight=5 | 0.3 |
| direction | (B, 2, H, W) | SmoothL1, **foreground-masked** | 0.2 |

Heads are individually toggleable via config. Encoders: any smp encoder (production runs used ImageNet-pretrained ResNet-18 for T4 budgets).

### 5.2 Losses (`segocr/models/losses.py`) — details worth citing

- **Dice without the one-hot OOM:** a naive one-hot at (B, 63, 512, 512) is ~63× the per-class peak memory and OOM'd a T4 (it's a fix in the git history). Dice is computed per-class in a loop instead. Background is excluded from Dice by default.
- **Direction loss is normalized by foreground pixel count**, not image size — background is ~95% of pixels, so an unmasked mean would drown the signal.
- **Class weighting:** inverse-frequency, normalized so the median foreground class = 1.0, background forced to 0.2, capped at 10× so ultra-rare classes can't destabilize training.

### 5.3 Training loop (`segocr/training/train.py`)

- Iteration-based (not epochs). AdamW, linear warmup → polynomial decay (power 0.9) via a `LambdaLR` closure.
- **AMP** (`torch.cuda.amp`) when CUDA is available.
- **EMA of weights** — `torch.optim.swa_utils.AveragedModel` with a custom `avg_fn` (decay 0.999), updated every step. **Evaluation and checkpoints use the EMA weights.**
- **Top-N checkpoint averaging** — keeps best-N checkpoints by val mIoU, and at end of training averages the top 3 into `averaged_best.pth` (float tensors mean-averaged, non-float passed through).
- EMA + averaging exist for a specific reason: the **pilot study showed heavy across-epoch instability** (per-epoch weights gave wildly different inference results). The design note: try cheap smoothing first; only reach for exotic fixes (Nested Learning was considered) if smoothing is insufficient.
- **Resume:** checkpoints store iteration + model + optimizer + EMA; `--resume-latest DIR` globs `checkpoint_*.pth` *and* `snapshot_*.pth` and picks the highest iteration. The scheduler is fast-forwarded by stepping it `iteration` times.
- **Reproducibility:** `--seed` seeds Python/NumPy/torch (CPU+CUDA) and each DataLoader worker (`seed + worker_id`); `--reproducible` adds cudnn-deterministic. Every run writes **`run_manifest.json`**: git SHA + dirty flag, full config snapshot, seed, GPU name, library versions, `PYTHONHASHSEED`, timestamp — everything someone needs to recreate the run.
- wandb is optional and wrapped in try/except so logging failure can't kill a 9-hour headless run.
- A CLI subtlety worth mentioning: when `--override` is used, `train_model.py` dumps the merged config to a temp YAML and passes *that* path down, because the trainer re-loads config from disk and would otherwise silently ignore overrides.

### 5.4 Dataset (`segocr/training/dataset.py`)

- Loads `images/ semantic/ instance/ metadata/`; rebuilds affinity + direction per `__getitem__` (see §4.8).
- Deterministic train/val split by filename hash (5% val). *(Known caveat: it uses Python's salted `str` hash, so the split is only stable if `PYTHONHASHSEED` is fixed — the manifest records it but training doesn't set it. Fine to volunteer as a "what would you fix" answer.)*
- Photometric augmentation only (flip, HSV jitter, grayscale) — **no geometric aug**, because the generator already covers geometry; ImageNet normalization.

### 5.5 Evaluation during training (`segocr/training/evaluator.py`)

Streaming (C×C) confusion matrix (`bincount` on `target*C + pred`), producing three mIoU variants each eval:

- `miou` — all classes present in pred or target (absent classes masked out so they don't drag the mean).
- `fg_miou` — foreground only — **the true OCR signal** (background is ~95% of pixels, so plain mIoU is inflated).
- `binary_miou` — collapse 1..62 → 1 — sanity floor + the noise-removal deliverable.
- Plus **per-class IoU** for all 63 classes every eval — rare-character regressions are invisible in any mean.

---

## 6. Phase 4 — the decoder: pixels → text (`segocr/postprocessing/`)

Fully implemented, no watershed, no learned components:

1. **`cleanup_prediction`** — pixels with max-softmax < 0.5 → background; per-class morphological open+close (2×2); drop connected components < 20 px.
2. **`extract_instances`** — per-class 8-connected components → `CharacterInstance(class_id, bbox, centroid, area)`; filtered by bbox side ∈ [8, 256] px.
3. **`recover_text`** — sort by y-centroid, split into lines where vertical gap > 0.5× median char height (a sort-and-split degenerate 1D DBSCAN, deliberately avoiding an sklearn dependency); sort each line by x; insert a space where horizontal gap > 1.5× the line's median gap; join lines with `\n`.

**Honest status:** the direction and affinity heads are *trained* but **not yet consumed at decode time** — `extract_instances(direction_map=...)` and `recover_text(affinity_map=...)` accept them as reserved arguments. The planned use: direction field to split touching same-class characters ("ll", "oo"), affinity to replace the gap heuristic for word grouping. `apply_language_model` is a stub reserved for an LM-correction ablation.

---

## 7. Metrics and results

### Metrics (`segocr/evaluation/metrics.py`)

Segmentation: `miou`, `fg_miou`, `binary_miou`. Text: CER (Levenshtein, memory-efficient two-row implementation), char accuracy (=1−CER), NED, word accuracy, exact match.

### The paper-metrics notebook (`kaggle/08_test_ensemble.ipynb`)

Generates 1,000 *held-out* samples at indices [80000, 81000) — outside the training range, guaranteed disjoint by the deterministic generator — then runs: segmentation metrics → **full end-to-end decoding with CER/NED/exact-match** (explicitly no language model) → robustness slices by font size and layout mode → per-class IoU bar chart + worst-10 classes → qualitative success/failure gallery → inference speed (proper GPU warmup + `cuda.synchronize`) → machine-readable `results.json` + a paper-ready markdown table. It also ensembles multiple attached checkpoints in-notebook automatically.

### Numbers to quote (with the right caveats)

| Setup | fg_miou | Decoded text match |
|---|---|---|
| Colab pilot: 1× T4, 4 hr, 256² | **~0.36 (measured)** | ~30% |
| 1 Kaggle worker: T4, 9 hr, 512², 30K iters | ~0.45 (projected) | ~60% |
| 5-worker Kaggle ensemble | ~0.55–0.65 (projected) | ~75%+ |

Be precise in the interview about which numbers are measured vs. extrapolated. The measured pilot finding that matters: the concept works end-to-end at 256² on 4 hours of free GPU, and the identified bottlenecks (resolution, rare-class IoU — e.g. lowercase `j` at 0.02 IoU in the pilot — and instability across epochs) each got a concrete mitigation (512², `rare_char_boost` 4.0, EMA + checkpoint averaging).

---

## 8. The free-compute distributed training story (`kaggle/`)

Arguably the best systems-engineering talking point: no budget, so **5 Kaggle accounts × free T4 × 9 hr = a poor man's data-parallel ensemble.**

- **Data:** 80K samples at 512², generated once on free CPU sessions, split into two ~14.6 GB Kaggle Datasets (A: indices 0–39,999, B: 40,000–79,999) because Kaggle caps working dirs at 20 GB. Trainers attach both and **symlink-merge** them into one directory (bytes of overhead, not GB).
- **Workers:** 5 notebooks generated from one template by `_build_train_notebooks.py` (single source of truth — edit the builder, regenerate all 5; they can't drift). Each has a hardcoded `WORKER_ID`; the only differences between workers are the **data slice** (16K samples, disjoint by index math, verified by `tests/test_multi_account.py`) and the **seed** (`WORKER_ID + 1`), so each model explores a different basin of the loss landscape.
- **Ensembling:** each worker produces `averaged_best.pth` (already EMA'd + top-3 averaged); `scripts/average_runs.py` mean-averages the 5 into one `ensemble.pth` with both `model` and `ema` keys set, so it loads through any existing path. So there are **three nested levels of weight averaging**: EMA within a run → top-3 checkpoints within a run → 5 workers across runs.
- **Resilience:** 9-hour sessions can die; checkpoints land in notebook output, the next run attaches the previous output and `--resume-latest` continues. The resume path was hardened twice in the git history (recursive glob for notebook-output mounts; accept both checkpoint and snapshot files).
- **War stories in the git log:** DiceLoss OOM on T4 → per-class loop rewrite; tried `nn.DataParallel` on Kaggle's 2× T4 → abandoned it for two independent single-GPU worker processes (simpler, no sync overhead — and consistent with the ensemble philosophy); dataset resized 80K→50K→split-into-two to escape the 20 GB cap.
- Why averaging works here: linear mode connectivity — models fine-tuned from the same ImageNet init with different seeds/data often average constructively; and it's essentially a compute-free ensemble (one forward pass, not five).

---

## 9. Honest status: implemented vs. planned

Say this proactively — it reads as engineering maturity, not weakness.

**Fully implemented and tested:**
- Entire generator (11 modules), charset/config utils
- UNet + heads + all losses; dataset; full training loop (AMP/EMA/warmup+poly/averaging/resume/manifest); streaming evaluator
- Full decode chain (cleanup → instances → reading order) + all text/seg metrics
- `generate_dataset` / `train_model` / `average_runs` CLIs; Kaggle + Colab workflows; paper-metrics notebook
- 185 tests across 24 files (generator tests run without torch; conftest auto-synthesizes font fixtures from system fonts)

**Designed but stubbed (each raises `NotImplementedError` with its planned week):**
- SegFormer backbone (mmseg dependency; UNet was prioritized as the Windows-friendly baseline)
- Domain adaptation: CycleGAN, FDA, self-training are stubs; DANN is partial — the **Gradient Reversal Layer and λ ramp-up are implemented**, the discriminator/trainer are not
- `scripts/evaluate.py` + real-benchmark runner (ICDAR/Total-Text/COCO-Text comparisons vs Tesseract/PaddleOCR/EasyOCR/TrOCR)
- Language-model correction pass

**Built but not wired (know these if asked "any dead code?"):**
- `generator/placement.py` — collision-mask tracker for *multiple* text instances per image; implemented + tested, but the engine currently renders one instance per image
- Direction + affinity heads — trained, not yet used by the decoder (§6)

---

## 10. Design decisions & tradeoffs (rapid-fire interview answers)

- **Why synthetic-only?** Character-level pixel annotation on real images is prohibitively expensive; no such dataset exists at scale. The oracle makes labels free and perfect; the research bet is that domain randomization + adaptation closes the real-world gap.
- **Why case-sensitive 62 classes instead of 36?** Case is information; collapsing it discards recognition capability. Cost: harder classes (c/C, o/O differ only by size). The direction field and per-class IoU logging exist partly to manage this.
- **Why UNet first, not SegFormer?** smp installs everywhere including Windows; mmseg doesn't. Baseline-first, fancy-backbone-later. The config already supports the swap.
- **Why three heads?** Semantic = the task; affinity = word grouping signal; direction = rotation-symmetry disambiguation (M/W, 6/9). Multi-task supervision also regularizes the shared encoder.
- **Why iteration-based training with eval-by-mIoU checkpointing?** With 100K synthetic samples, "epoch" is arbitrary; and the pilot's instability meant "last checkpoint" ≠ "best checkpoint."
- **Why is only 30% of placement saliency-guided?** Realism helps transfer, but domain randomization needs diversity — placing all text "sensibly" would narrow the training distribution.
- **Why recompute affinity/direction at train time?** ~1 ms CPU per sample vs ~1 MB disk per sample; at 80K samples that's ~80 GB saved and generation/upload time halved.
- **Why NEAREST interpolation on masks everywhere?** Class IDs are categorical; any smooth interpolation invents nonexistent classes. This single rule is enforced at every resize/warp in the repo.
- **Why blur must be mask-aware?** Blur spreads visible strokes beyond the crisp mask; without dilating the mask to match, you'd train the model that blur halos are background — poisoning exactly the degraded-text cases the project targets.

## 11. Known limitations (own them before they're asked)

1. **No real-benchmark numbers yet** — evaluation so far is on held-out *synthetic* data; the synth→real gap is measured qualitatively (internet images) but ICDAR-style comparison is the stubbed Phase 3/5 work.
2. **Rare-class IoU is the weak spot** (pilot: lowercase `j` ≈ 0.02). Mitigations shipped: `rare_char_boost` 4.0, class-weight caps, 512² training; per-class IoU logging tracks it.
3. **Touching same-class characters** merge into one connected component ("ll" → "l"); the direction-field splitter is the designed-but-unbuilt fix.
4. **Decoder is heuristic** — gap thresholds for words/lines will fail on extreme kerning or vertical text; affinity head is the intended replacement.
5. **Resolution bound** — a 63-class softmax at every pixel at 512² is memory-hungry; tiny distant text needs tiling or multi-scale inference (future work).
6. **Train/val split hash caveat** — depends on `PYTHONHASHSEED` (recorded in manifest, not enforced). Trivial fix: `zlib.crc32` or `hashlib` instead of `hash()`.
7. **Multi-account free GPUs** — Kaggle/Colab ToS gray area; documented candidly in `kaggle/README.md`.

## 12. Likely interview questions — suggested angles

- **"Walk me through the project."** → §1 pitch, then generator oracle → model → decoder → free-compute ensemble, in that order. Lead with the reformulation, not the code.
- **"What's novel here?"** → Unifying detection+recognition in one segmentation pass (pixel label = recognition), enabled by an oracle generator producing multi-class character masks — which CRAFT/Hi-SAM/SynthText don't provide.
- **"Hardest bug?"** → Great options: DiceLoss one-hot OOM on T4 (memory math, per-class rewrite); mask/image misalignment under blur (mask-aware dilation, then the follow-up bug of forgetting instance/affinity masks); fractional class IDs from mask interpolation.
- **"How do you know the model isn't just memorizing synthetic quirks?"** → Adversarial tier-4 backgrounds (unlabeled text-like patterns), low-contrast compositing, domain randomization breadth, held-out synthetic test at unseen indices, and qualitative checks on real internet images; real-benchmark eval is the acknowledged next step.
- **"Why not just fine-tune TrOCR / use a VLM?"** → Different regime: SegOCR targets pixel-precise localization + recognition where crops fail (engraved, curved, overlapping text), yields masks (useful for the original text-removal use case), runs in one pass on a small model — and the research question itself is about the segmentation formulation's limits.
- **"How would you scale this?"** → Real data flywheel via the self-training design (pseudo-labels with 0.9-confidence pixel gates + instance/image coverage thresholds — already spec'd in config), SegFormer/Mask2Former backbones, tier-2/3 charsets, tiled high-res inference, wire direction+affinity into the decoder.
- **"Team/process questions"** → config-driven single source of truth; generated-not-copied Kaggle notebooks; run manifests for reproducibility; 185 tests with torch-optional collection; ~10-day build from skeleton to 5-worker distributed runs.

## 13. Where everything lives

| Topic | Location |
|---|---|
| Full paper-style motivation | `SegOCR_Research_Proposal.docx` |
| System design blueprint | `SegOCR_Implementation_Guide.docx` |
| Hands-on usage (install → train → ensemble) | `docs/USAGE.md` |
| Kaggle 5-worker workflow | `kaggle/README.md` |
| All hyperparameters | `segocr/configs/default.yaml` |
| Original idea notes (text-removal origin, M/W problem) | `CharSeg Dataset BrainStorming.txt`, `CharSeg Training Brainstorming.txt` |
| Demo | `notebooks/segocr_colab_quickstart.ipynb` (~15 min on a free T4: generate 500 samples → train 500 iters → visualize) |

**One-command demo for a live interview:**
```bash
python -m scripts.generate_dataset --num-images 100 --output data/demo \
    --override generator.fonts.root_dir=C:/Windows/Fonts generator.background.natural_image_dirs=[]
```
Then show `data/demo/images/` next to `data/demo/semantic/` — the oracle property in one screenshot.
