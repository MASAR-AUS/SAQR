<img src="6_static_dash/web/public/brand/saqr_logo.png" alt="SAQR falcon logo" width="110">

# SAQR

**Edge-AI wearable for visual inspection of aircraft structures**

[![Python 3.13][py-badge]][py] [![PyTorch 2.14][torch-badge]][torch] [![onnxruntime][ort-badge]][deploy] [![TensorRT][trt-badge]][deploy] [![Raspberry Pi 5][pi-badge]][deploy]

[![Live dashboard][demo-badge]][demo] [![Pages deploy][pages-badge]][pages] [![Latest release][release-badge]][release] [![Last commit][commit-badge]][commits] [![Commit activity][activity-badge]][activity] [![Contributors][contrib-badge]][contributors]

[![Accuracy 80.4%][acc-badge]](#results-at-a-glance) [![Macro-F1 0.752][f1-badge]](#results-at-a-glance) [![Conformal coverage 91%][cov-badge]](#how-it-decides-what-to-show) [![AUS Senior Design 26-27][aus-badge]](#team) [![Industry partner GAES][gaes-badge]](#team)

**SAQR** (صقر) is Arabic for *falcon*, a bird known for its eyesight. It also stands for **Standalone Aircraft
Quality Recognition**: a helmet camera looks at a patch of aircraft skin and tells the engineer, on a near-eye
display, whether it is damaged, which of six defects it is, and when it is not sure enough to say.

```bash
cd 1_main_model_resnet18
python predict.py samples/dent_01.jpg samples/crack_02.jpg samples/scratch_03.jpg
```

```text
dent_01.jpg:  DENT 86.3%
crack_02.jpg:  AMBIGUOUS: crack 47.4%   paint-peel-off 14.9%   scratch 11.7%   dent 11.0%   corrosion 8.0%
scratch_03.jpg:  POSSIBLE SCRATCH: check
```

One sure answer, one "a person should look", one "maybe". The model states how sure it is instead of always naming a
class, and when the surface is intact the visor shows nothing at all.

<a href="https://masar-aus.github.io/SAQR/"><img src="docs/readme/dashboard-landing.jpg" alt="The SAQR dashboard's landing page: a sketch of the helmet next to the title S.A.Q.R., Standalone Aircraft Quality Recognition" width="100%"></a>

Everything runs offline: PyTorch on a laptop, TensorRT on NVIDIA GPUs (the target is a Jetson Orin NX class device)
and onnxruntime on any CPU, including the Raspberry Pi 5 inside [Prototype 1](#the-helmet). All training data comes
from public datasets.

---

**Contents**

- [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
- [Try it](#try-it)
- [Installation](#installation)
- [Usage](#usage)
- [Data](#data)
- [The helmet](#the-helmet)
- [Repository map](#repository-map)
- [Research log](#research-log)
- [API keys](#api-keys)
- [Licence and data](#licence-and-data)
- [Team](#team)

## Results at a glance

The main model is **[enhanced_res gc7](1_main_model_resnet18/enhanced_res/README.md)** (7 classes: six defects plus
no-defect) answering through **[architecture B](1_main_model_resnet18/enhanced_res/arch_a/README.md)**, the calibrated
decision layer. All figures are on test photos from photo groups the model never trained on.

| measure | result |
|---|---|
| Accuracy, 7 classes | **80.4%** on 4,868 test crops from 175 photo groups |
| Macro-F1 | **0.752** (95% interval over photo groups: 0.709–0.787); the project's target is 0.75 |
| Intact surface recognised as no-defect | **91.1%** of 615 no-defect crops (the earlier 6-class model: 0%) |
| Defects shown as nothing (silent miss) | **0.3%** of defect crops [^half] |
| Answer holds the true class (conformal coverage) | **91.0%**, target 90% at α = 0.10 [^half] |
| Speed, one crop seen 8 ways | 5.9 ms with TensorRT FP16 on a laptop RTX 2050, 73 ms on a laptop CPU ([details](#deployment)) |

Recall per class: missing head 95.1%, no-defect 91.1%, dent 85.3%, crack 76.1%, paint peel-off 71.7%, corrosion 62.2%,
scratch 53.0%. Scratches and corrosion are the hardest: both are often mistaken for paint peel-off.

<img src="docs/readme/dashboard-per-class.jpg" alt="Model page of the dashboard: recall per class for this model against the earlier 6-class model, and the confusion matrix" width="100%">

[^half]: Measured on the test half: 87 of the 175 test photo families. The other 88 calibrate the decision layer, so
    its figures come only from the half it never saw.

## How it works

```mermaid
flowchart LR
    A["224 px square<br/>seen 8 ways"] --> D["ResNet-18<br/>features"]
    D --> E["MLP ensemble + kNN<br/>then temperature"]
    D --> G{"Unfamiliar<br/>input?"}
    G -- "yes" --> R["CAN'T ASSESS:<br/>re-aim"]
    G -- "no" --> H["Conformal set<br/>α = 0.10"]
    E --> H
    H --> V["Visor<br/>message"]
```

1. **See the crop 8 ways.** The square is flipped and rotated; the model averages what it sees.
2. **Describe it.** A ResNet-18 trained on [d1_gc7](#data) turns each view into features from its last two stages.
3. **Vote.** Five small networks and the 5 nearest training crops vote on the class.
4. **Calibrate.** One temperature, fitted with equal weight per validation photo family, makes the stated % honest:
   calibration error (ECE, 15 bins) drops from 0.049 to 0.040 on the test half.
5. **Refuse the unfamiliar.** A kNN distance check and an aircraft-or-not (AoN) logistic regression, combined with a
   Bonferroni bound (0.025 each), stop people, hands, helmets, hangars and anything unlike the training crops.
6. **Keep every likely class.** Conformal prediction keeps each class whose score passes a cut fitted on the
   calibration half, so the answer holds the true class about 90% of the time.

### How it decides what to show

| the set of likely classes | the visor shows |
|---|---|
| only no-defect | **nothing**: no damage, no message |
| one defect | `DENT 86.3%` |
| a defect and no-defect | `POSSIBLE DENT: check` |
| two or more defects | `AMBIGUOUS: crack or dent` |
| the unfamiliar-input gate fires | `CAN'T ASSESS: re-aim` |

The cost of that caution: the visor speaks on 28.1% of intact crops [^half], mostly with a "POSSIBLE …" prompt.
Every parameter is in [`calibration_gc7.json`](1_main_model_resnet18/enhanced_res/arch_a/calibration_gc7.json) and
[`calibrate.py`](1_main_model_resnet18/enhanced_res/arch_a/) refits it without retraining anything. The full study, with
intervals per class, is in [results/archB](1_main_model_resnet18/enhanced_res/arch_a/results/archB/README.md).

**Architecture A** is the same layer on the earlier 6-class model, with an image-quality gate (`BAD IMAGE: re-take`)
running in parallel with the unfamiliar-input gate. It is kept for comparison (`--model v2`, `calibration.json`); its
story is in the [research log](#research-log).

## Try it

**Online, nothing to install:** **[masar-aus.github.io/SAQR](https://masar-aus.github.io/SAQR/)** is a static copy of
the dashboard ([`6_static_dash`](6_static_dash/README.md)). Every answer on it was saved from the real model, and it
opens on a phone from the presentation's QR code.

| page | what it shows |
|---|---|
| **Model** | test results, how the model works in 7 cards, recall per class, the no-defect class, its worst silent mistakes |
| **Uncertainty** | calibration and conformal prediction: what the percentages mean, five crops followed through architecture B |
| **Data** | how D1 (leaky, 6 classes) became d1_gc7 (leak-free, 7 classes), and every dataset used, with samples |
| **Inspect** | one test photo per class with the model's answer, its 8 views and the unfamiliar-input check |
| **Batch** | 35 random test samples streamed in, with accuracy and a confusion matrix |
| **Helmet** | Prototype 1 in 3D: drag to turn it, click a part to read what it is |

<img src="docs/readme/dashboard-inspect.jpg" alt="Inspect page: a dent crop with the answer Defect detected, Dent 81.3%, the probability of each class and the 8 views" width="100%">

<p align="center"><sub><b>Inspect:</b> one answer, the % behind it, the 8 views and the unfamiliar-input check</sub></p>

**On your computer, with the real model:** [`5_dashboard`](5_dashboard/README.md) runs the same pages against the
live model, so Inspect and Batch take your own photos and folders. After [installation](#installation):

```bash
cd 5_dashboard && ./run.sh        # opens http://127.0.0.1:8765
```

Keys: `1` to `6` switch pages, `P` is presentation mode, `⌘V` / `Ctrl+V` pastes an image.

## Installation

Python 3.13 (the versions in [`requirements.txt`](requirements.txt) are the ones the results were produced with). The
code picks the device as CUDA, then Apple MPS, then CPU.

```bash
git clone https://github.com/MASAR-AUS/SAQR.git
cd SAQR
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Models and data

The datasets are about 23 GB, so they are **not** in git (GitHub rejects files over 100 MB and slows down badly past
a few GB). Small outputs (reports, CSV tables, figures) are in git under each folder's `results/`. Each zip below is
laid out relative to the repo root: unzip it **inside the cloned folder** and every file lands where the code expects
it.

| file | size | where | what it gives you |
|---|---|---|---|
| `enhanced_res_gc7_model.zip` | 133 MB | [Releases, `v3.0-enhanced_res_gc7`][release-gc7] | **the main model, gc7**: `data/work/enhanced_res/gc7/` (backbone + MLP head) |
| `enhanced_res_model.zip` | 136 MB | team repo Releases, `v2.0-enhanced-res` | the 6-class v2: `data/work/enhanced_res/`; still used by the healer's screw-head scorer |
| `d1_gc7_no_defect_crops.zip` | 42 MB | team Google Drive | d1_gc7's 4,858 no-defect crops: `data/work/crops/no_defect/` (to test or retrain gc7, not to run it) |
| `trained_models.zip` | 69 MB | team repo Releases, `v1.0-models` | the legacy ResNet-18 (`model_best.pt`), the MSRD teacher–student and the earlier healing experiment's checkpoints (their code is in git history) |
| `lama_weights.zip` | 206 MB | team Google Drive | the healer's LaMa model: `2_lama_healing/weights/big-lama.pt` |
| `main_model_data_work.zip` | 2.8 GB | team Google Drive (ask a team member) | all crops, the D1 split, hashes, embeddings: enough to evaluate, embed and run KL |
| `D1_raw.zip` | 756 MB | team Google Drive | the original D1 photos + labels: for the Cropper, the healer's `--d1` mode and rebuilding d1_grouped |
| `d1_grouped` folder | ~850 MB | team Google Drive | d1_grouped as a ready YOLO dataset; put its `dataset/` in `1_main_model_resnet18/data/d1_grouped/`. The ResNet doesn't need it: the split itself (`d1_grouped/groups.csv`) is in git |


```bash
# put the downloaded zips in the repo folder, then:
unzip enhanced_res_gc7_model.zip
unzip enhanced_res_model.zip
unzip d1_gc7_no_defect_crops.zip
unzip trained_models.zip
unzip main_model_data_work.zip
unzip D1_raw.zip
shasum -a 256 -c SHA256SUMS.txt   # optional: check the downloads (the file is next to the zips)
```

### Check that it works

```bash
cd 1_main_model_resnet18
python enhanced_res/evaluate.py             # gc7; ends with "OK: results match the original enhanced_res gc7 run ..."
python enhanced_res/evaluate.py --model v2  # 6-class v2; ends with "OK: results match the original enhanced_res v2 run ..."
python predict.py samples/ --compare
```

The legacy model is checked the same way; its small MLP head is built locally (about 40 s):

```bash
python evaluate.py              # ends with "OK: results match the original training run"
python train_mlp.py             # ~40 s: builds the MLP head (data/work/mlp_head.pt), not in the zips yet
python evaluate_mlp.py          # ends with "OK: results match the original MLP training run."
```

The other raw datasets (D2–D10, ~17 GB) are only needed to re-run `prepare.py` from scratch. Download them with
`1_main_model_resnet18/download.py` and your own free Kaggle/Roboflow keys (see [API keys](#api-keys)).

## Usage

All commands run from `1_main_model_resnet18/`.

```bash
python predict.py photo.jpg                          # whole photo (centre square)
python predict.py photo.jpg --box 120 80 260 190     # a defect box in pixels: cut exactly like training
python predict.py data/work/crops/D1/                # every image in a folder
python predict.py samples/ --compare                 # test samples, with the old model's answer next to it
python predict.py photo.jpg --details                # also the gate p-values and the full ranking
python predict.py photo.jpg --raw                    # the model's raw top-2 ranking, no decision layer
python predict.py photo.jpg --model v2               # the 6-class model under architecture A
```

In code, `EnhancedRes()` loads the 6-class v2 (the healer's screw-head scorer uses it).

### Deployment

[`trt_enhanced_res`](trt_enhanced_res/README.md) exports gc7 + architecture B as one ONNX file: **TensorRT** on an
NVIDIA GPU (laptop, Jetson) or **onnxruntime** on any CPU, including the Raspberry Pi 5. The ONNX files and a
ready-to-copy Pi bundle (`enhanced_res_pi_bundle.zip`, with its own `README_PI.md`) are on the team Drive.

| runtime | accuracy / macro-F1 | same class as PyTorch | one crop (8 views), median | all 4,868 crops |
|---|---|---|---|---|
| PyTorch FP32 (GPU) | 0.8036 / 0.7514 | (reference) | 20.4 ms | 77 s |
| onnxruntime FP32 (laptop CPU) | 0.8038 / 0.7517 | 99.98% | 73 ms | 447 s |
| TensorRT FP32 (RTX 2050) | 0.8040 / 0.7522 | 99.96% | 10.3 ms | 45 s |
| **TensorRT FP16 (RTX 2050)** | 0.8032 / 0.7513 | 99.92% | **5.9 ms** | 18 s |

Laptop: RTX 2050, i7-1260P, on AC power. Timings vary from run to run, so read them as rough; they were measured with
an earlier gate setting (OOD α 0.08). The Raspberry Pi 5 has not been timed yet.

## Data

```mermaid
flowchart LR
    D1["D1<br/>14,760 photos<br/>6 defects"] --> G["d1_grouped<br/>leak-free split"]
    G --> H["healer<br/>defects painted out"]
    G --> C["clean cropper<br/>unboxed squares"]
    G -- "defect crops" --> GC7["d1_gc7<br/>7 classes"]
    H -- "no-defect" --> GC7
    C -- "no-defect" --> GC7
```

- **D1** (Kaggle `Aircraft_dataset`) holds an estimated **88.5% near-copies**: 14,760 photos from about 1,691 source
  families. A random split puts copies of the same photo in train and test and inflates every score.
- **[d1_grouped](1_main_model_resnet18/d1_grouped/README.md)** re-splits D1 so each photo family (perceptual hash +
  ResNet-50 + SIFT matching) sits in one split only. Its split file is in git.
- **[d1_gc7](1_main_model_resnet18/d1_gc7/README.md)** adds what D1 lacks, undamaged skin: 1,858 crops from
  [the healer](2_lama_healing/no_defect/README.md) (photos with their defects removed by LaMa) and 3,000 from
  [the clean cropper](3_clean_cropper/README.md) (unboxed parts of photos, screened for background and hidden damage).
  All 4,858 were reviewed by hand. Every crop stays in its photo's d1_grouped split; 4,098 are in d1_gc7 and the 760
  trimmed from val and test are kept aside as a second check.
- **D2–D10** are the other public datasets in the dataset-shift (KL divergence) analysis. Off-target sets (Open Images,
  Places365, textures, plain surfaces) test the unfamiliar-input gate on things that are not aircraft skin.

## The helmet

<img src="docs/readme/helmet-prototype-1.jpg" alt="Prototype 1 in 3D: a construction helmet with a Raspberry Pi 5, a USB webcam, a torch LED, a breadboard with buttons and a near-eye OLED display" width="100%">

Prototype 1 is built from parts anyone can buy: a construction helmet, a Raspberry Pi 5, a Logitech USB webcam, a
torch LED, push buttons and a potentiometer on a breadboard, and an OLED display behind modified 4DX cinema glasses.
The 3D model is [`saqr_prototype_1.glb`](6_static_dash/web/public/helmet/saqr_prototype_1.glb); turn it on the
[Helmet page](https://masar-aus.github.io/SAQR/).

## Repository map

Each folder has its own README with the run order. Run scripts from inside their folder.

| folder | status | what it is |
|---|---|---|
| [`1_main_model_resnet18/`](1_main_model_resnet18/) | **main model** | enhanced_res gc7 ([`enhanced_res/`](1_main_model_resnet18/enhanced_res/)) and its decision layer ([`arch_a/`](1_main_model_resnet18/enhanced_res/arch_a/)); the 6-class v2; the legacy ResNet-18 + MLP head; the dataset-shift analysis across 10 public datasets; the D1 grouping experiments |
| [`2_lama_healing/`](2_lama_healing/) | **in use** | the healer: removes defects with LaMa inpainting and puts a real screw head back where one is missing. GUI + batch command line. [`no_defect/`](2_lama_healing/no_defect/) makes 1,858 of d1_gc7's no-defect crops |
| [`3_clean_cropper/`](3_clean_cropper/) | **in use** | cuts squares from unboxed parts of D1 photos, scores them for background and unboxed damage (CLIP), learns "clean" from a hand-labelled audit: 3,000 of d1_gc7's no-defect crops |
| [`4_early_classifiers_archive/`](4_early_classifiers_archive/) | archived | our first models: a plain CNN and a SupCon ResNet-18 on smaller Roboflow datasets |
| [`5_dashboard/`](5_dashboard/) | **in use** | the local web dashboard on the live model: Model, Uncertainty, Data, Inspect, Batch and Helmet pages |
| [`6_static_dash/`](6_static_dash/) | **live** | the static copy of the dashboard on [GitHub Pages](https://masar-aus.github.io/SAQR/), deployed by [`static-dash.yml`](.github/workflows/static-dash.yml) |
| [`trt_enhanced_res/`](trt_enhanced_res/) | **deployment** | gc7 + architecture B as one ONNX file for TensorRT (laptop GPU, Jetson) and onnxruntime (any CPU, Raspberry Pi 5) |
| [`docs/readme/`](docs/readme/) | | the screenshots in this README |

## Research log

The decisions behind the current model, newest first. The full write-ups are in each folder's README.

<details>
<summary><b>28 October 2026: gc7 and architecture B</b></summary>

gc7 is the same ResNet-18 + MLP head with a 7th class, no-defect, trained and tested on d1_gc7. On the d1_gc7 test set
(4,255 defect crops + 615 no-defect crops) it calls 91% of clean crops no-defect, where the 6-class model called
every one of them a defect. It is as good as before on defects when it names a defect class: accuracy 0.805,
macro-F1 0.742 (v2: 0.804 / 0.738). It calls 3.9% of defects "no-defect"; with a cut on p(no-defect) chosen on val,
that drops to 0.9% ([gc7 test report](1_main_model_resnet18/enhanced_res/results/gc7/README.md)).

Architecture B puts architecture A's calibrated layer on gc7, with the quality gate off. Since then the OOD α moved to
0.05 (0.025 per detector) and the temperature is fitted with equal weight per validation family (T = 1.089562).

</details>

<details>
<summary><b>27 October 2026: architecture A</b></summary>

Architecture A is the same layer on the 6-class v2, with the quality gate on; the gates run in parallel. The model's
output goes through a calibrated decision layer instead of the fixed top-2 list:

- **Quality gate:** "BAD IMAGE: re-take" for blurry, noisy, dark, overexposed or glare-heavy crops.
- **Unfamiliar-input gate:** "CAN'T ASSESS: re-aim" for crops that aren't aircraft skin (people, hands, helmets,
  hangars: about 6% of photos it never trained on get through; runways 16%) or are unlike any training crop.
- **Temperature scaling:** the shown % matches how often the model is right (v2: ECE 0.105 → 0.035 with T = 1.34).
- **Conformal prediction set:** one class when the model is sure, "AMBIGUOUS: crack or dent" when it isn't. The set
  holds the true class 91.5% of the time at α = 0.10.

For v2 on normal grouped-test crops, a single wrong class is shown without warning 6.7% of the time, against 20.9%
before, and 38.5% of crops are flagged for the inspector. A's numbers are in `calibration.json` (legacy OOD α 0.08).

</details>

<details>
<summary><b>24 October 2026: enhanced_res on the leak-free split</b></summary>

enhanced_res (ResNet-18 + MLP head, group- and class-balanced sampling, 8-way test-time augmentation), trained on
d1_grouped, became the main model, replacing the legacy ResNet-18 + MLP head trained on a random split of D1.

</details>

<details>
<summary><b>22 October 2026: measuring the duplicates in D1</b></summary>

<!-- SSCD_RESNET_RUN_START -->
**ResNet-18 training and evaluation completed.** Best epoch 10 of 15. Test accuracy **72.18%**, macro-F1 **0.6739**; equal-source-family accuracy **74.05%**, macro-F1 **0.6929**. [Saved weights and provenance](1_main_model_resnet18/experiments/d1_sscd_grouped/models/resnet18_sscd_grouped/README.md). [Overall and per-class results](1_main_model_resnet18/experiments/d1_sscd_grouped/reports/resnet18_run/README.md), including both ordinary crop metrics and equal-source-family metrics. [Run status](1_main_model_resnet18/experiments/d1_sscd_grouped/reports/resnet18_run/status.json).
<!-- SSCD_RESNET_RUN_END -->

The SSCD/grouped-data experiment is in **[1_main_model_resnet18/experiments/d1_sscd_grouped/](1_main_model_resnet18/experiments/d1_sscd_grouped/README.md)**. It contains the runnable code, local data, frozen split, model integration, audits and progress status.

- [Estimated unique sources and copies, including per class](1_main_model_resnet18/experiments/d1_sscd_grouped/reports/unique_sources/README.md): **1,691 estimated source families; 13,069 excess copies (88.54%)**. This is a matching-based estimate, not verified synthetic-augmentation provenance.
- [Grouped model instructions](1_main_model_resnet18/experiments/d1_sscd_grouped/main_model/README.md): ResNet-18, with an optional MLP/kNN head. SSCD uses a separate ResNet-50. YOLO is the annotation format only.
- [Frozen portable manifests](1_main_model_resnet18/experiments/d1_sscd_grouped/manifests/README.md): 10,330 / 2,216 / 2,214 raw images and 20,046 / 4,295 / 4,296 usable crops in train/val/test.

**Alternative grouping.** A second leak-free split, `d1_grouped` (861 groups; phash + ResNet-50 + SIFT), was compared with the SSCD split ([comparison](1_main_model_resnet18/experiments/d1_sscd_grouped/reports/compare_d1_grouped/README.md)): SSCD strict families nest inside d1_grouped groups (99.6%), but the two splits agree on only 53.9% of images. A candidate **union split** (SSCD blocks + d1_grouped groups) and a Siamese leakage audit are described [here](1_main_model_resnet18/experiments/d1_sscd_grouped/README.md); the union split has the fewest near-duplicate train matches of the three grouped splits. d1_grouped became the project's split on 24 October.

<!-- SSCD_COPY_ESTIMATES_START -->
### D1 SSCD augmentation/copy estimates

Dataset: **`d1_sscd_grouped`**. Counts refer to raw images, before bounding-box cropping. Estimated augmented/copy images means **images minus one representative per matched source family**. This includes crops, re-encodings and near-copies; synthetic augmentation provenance and the true original file are not known. The 720 broader split blocks are used only to prevent split leakage, not to count unique sources.

**Overall: 14,760 images; 1,691 estimated source families; 13,069 excess copies (88.54%).**

#### Per class

| Class | Images | Estimated source families | Estimated augmented/copy images | Estimated copy % |
|---|---:|---:|---:|---:|
| crack | 6,270 | 610 | 5,660 | 90.27% |
| dent | 6,909 | 731 | 6,178 | 89.42% |
| corrosion | 1,267 | 192 | 1,075 | 84.85% |
| scratch | 497 | 255 | 242 | 48.69% |
| missing-head | 908 | 313 | 595 | 65.53% |
| paint-peel-off | 822 | 299 | 523 | 63.63% |

#### Active train/validation/test split

| Split | Images | Estimated source families | Estimated augmented/copy images | Estimated copy % |
|---|---:|---:|---:|---:|
| train | 10,330 | 1,238 | 9,092 | 88.02% |
| val | 2,216 | 241 | 1,975 | 89.12% |
| test | 2,214 | 212 | 2,002 | 90.42% |

These percentages measure redundancy **within each split**, not leakage between splits. All estimated families remain within one split; undetected relatives may still exist. Percentages use each row’s image count as denominator. Multi-class images/families appear in multiple class rows, so class rows do not sum to the total.

**Confidence: not calibrated.** No defensible numerical confidence score or confidence interval is available. SSCD similarity is not a probability. Missed matches overestimate unique families; false merges underestimate them. Treat these as matching-based estimates, not ground truth.

The reproducible report also provides `per_split_class.csv` for each class within each split.

See [full SSCD report](1_main_model_resnet18/experiments/d1_sscd_grouped/reports/unique_sources/README.md) and [class-by-split CSV](1_main_model_resnet18/experiments/d1_sscd_grouped/reports/unique_sources/per_split_class.csv).
<!-- SSCD_COPY_ESTIMATES_END -->

The older accuracy results below are historical and may be inflated by undetected augmentation overlap. They are not results on the new grouped split. Bulk data, weights, caches and environments remain git-ignored; code, documentation, manifests and compact reports are reviewable in git.

</details>

## API keys

No keys are stored in this repository. Scripts that download data read them from environment variables
(`ROBOFLOW_API_KEY`, `KAGGLE_USERNAME`, `KAGGLE_KEY`) or from `~/.kaggle/kaggle.json`, which is outside the repo. `.env`
and `kaggle.json` files are git-ignored. Never paste a key into a script, notebook or README.

## Licence and data

This repository has no licence file yet. D1 (Kaggle `Aircraft_dataset`) has an unknown licence and is assembled from
other sources; some result figures, the dashboards and the Inspect screenshot above show crops from it.

## Team

Senior Design Project (SDP 26-27), [American University of Sharjah](https://www.aus.edu), with
**Gulf Aircraft & Engineering Services (GAES)** as industry partner.

<a href="https://github.com/MASAR-AUS/SAQR/graphs/contributors"><img src="https://contrib.rocks/image?repo=MASAR-AUS/SAQR" alt="Contributors to SAQR"></a>

[py-badge]: https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white
[py]: https://www.python.org/downloads/
[torch-badge]: https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white
[torch]: https://pytorch.org/
[ort-badge]: https://img.shields.io/badge/onnxruntime-CPU-005CED?logo=onnx&logoColor=white
[trt-badge]: https://img.shields.io/badge/TensorRT-FP16-76B900?logo=nvidia&logoColor=white
[pi-badge]: https://img.shields.io/badge/Raspberry%20Pi-5-A22846?logo=raspberrypi&logoColor=white
[deploy]: trt_enhanced_res/README.md
[demo-badge]: https://img.shields.io/badge/live%20demo-masar--aus.github.io%2FSAQR-7A1F1A?logo=githubpages&logoColor=white
[demo]: https://masar-aus.github.io/SAQR/
[pages-badge]: https://img.shields.io/github/actions/workflow/status/MASAR-AUS/SAQR/static-dash.yml?branch=main&label=pages&logo=github&logoColor=white
[pages]: https://github.com/MASAR-AUS/SAQR/actions/workflows/static-dash.yml
[release-badge]: https://img.shields.io/github/v/release/MASAR-AUS/SAQR?label=model&logo=github&logoColor=white
[release]: https://github.com/MASAR-AUS/SAQR/releases
[release-gc7]: https://github.com/MASAR-AUS/SAQR/releases/tag/v3.0-enhanced_res_gc7
[commit-badge]: https://img.shields.io/github/last-commit/MASAR-AUS/SAQR?logo=git&logoColor=white
[commits]: https://github.com/MASAR-AUS/SAQR/commits/main
[activity-badge]: https://img.shields.io/github/commit-activity/y/MASAR-AUS/SAQR?logo=git&logoColor=white
[activity]: https://github.com/MASAR-AUS/SAQR/graphs/commit-activity
[contrib-badge]: https://img.shields.io/github/contributors/MASAR-AUS/SAQR?logo=github&logoColor=white
[contributors]: https://github.com/MASAR-AUS/SAQR/graphs/contributors
[acc-badge]: https://img.shields.io/badge/accuracy-80.4%25-2E7D32
[f1-badge]: https://img.shields.io/badge/macro--F1-0.752-2E7D32
[cov-badge]: https://img.shields.io/badge/conformal%20coverage-91%25-2E7D32
[aus-badge]: https://img.shields.io/badge/AUS-Senior%20Design%2026--27-7A1F1A
[gaes-badge]: https://img.shields.io/badge/industry%20partner-GAES-1F4E79
