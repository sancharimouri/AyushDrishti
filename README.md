<div align="center">

<img src="docs/banner.svg" alt="AyushDrishti: offline diabetic retinopathy screening on a phone" width="100%">

<br><br>

<a href="#results"><img alt="mBRSET test QWK 0.829" src="https://img.shields.io/badge/mBRSET_QWK-0.829-80d3b8?style=for-the-badge&labelColor=0e1714"></a>
<a href="#results"><img alt="Referable DR AUC 0.943" src="https://img.shields.io/badge/referable_AUC-0.943-80d3b8?style=for-the-badge&labelColor=0e1714"></a>
<a href="#on-the-phone"><img alt="Grader size 1.64 MB INT8" src="https://img.shields.io/badge/grader-1.64_MB_INT8-80d3b8?style=for-the-badge&labelColor=0e1714"></a>
<a href="#on-the-phone"><img alt="Android 7 and later, offline" src="https://img.shields.io/badge/android_7+-offline-d6ad5c?style=for-the-badge&labelColor=0e1714&logo=android&logoColor=e8f1ec"></a>
<a href="LICENSE"><img alt="All rights reserved until publication" src="https://img.shields.io/badge/licence-all_rights_reserved-9fb3aa?style=for-the-badge&labelColor=0e1714"></a>

<p>
  <a href="#what-it-is"><b>What it is</b></a> ·
  <a href="#how-it-fits-together"><b>Architecture</b></a> ·
  <a href="#method"><b>Method</b></a> ·
  <a href="#results"><b>Results</b></a> ·
  <a href="#what-did-not-work"><b>Negatives</b></a> ·
  <a href="#on-the-phone"><b>On the phone</b></a> ·
  <a href="#run-it-locally"><b>Run locally</b></a>
</p>

</div>

## What it is

**AyushDrishti grades diabetic retinopathy (DR) from a retina photo taken with a clip-on lens, on the health worker's
own phone, with no internet.** It is built for India's ASHA and ANM workers, who visit patients at home but have no
retinal camera. The only extra hardware is the lens, about ₹5,000.

- 👁️ **Grades 0 to 4 and one decision.** The app gives the ICDR grade and says *refer*, *retake* or *rescreen in a year*.
- 📱 **Trained for handheld cameras.** Built on 92,777 desktop-camera photos plus mBRSET, a public set of retina photos
  from a handheld phone-based camera, and tested on 386 mBRSET patients it had never seen.
- 🪶 **Small.** A MobileNetV3-Small grader of 1.64 MB; all four models together take 23 MB.
- 🧪 **Two photos per eye.** Both photos and their mirror images are graded and averaged before anything is decided.
- 🔒 **Private by construction.** The app has no network permission, so a photo cannot leave the phone.
- 🇮🇳 **Hindi and English** throughout.

> [!IMPORTANT]
> This is a research prototype and a screening aid, **not a diagnosis** and not a certified medical device. No photo from
> our own clip-on lens has been graded in a study yet: every result below comes from public datasets.

## How it fits together

<img src="docs/architecture.png" alt="System diagram. In the lab: desktop and phone photos are sampled half and half, restyled by FDA, used to train MobileNetV3-Small with a CORAL head, then exported as weight-only INT8. On the phone: two photos per eye are cropped, checked by the quality gate, restyled, graded four times and averaged into refer, retake or rescreen. Optional: clinics train federated with clipped, noisy updates." width="100%">

```mermaid
flowchart LR
  subgraph Data["Data (not in this repo)"]
    D1[EyePACS · APTOS · IDRiD]
    D2[mBRSET]
    D3[EyeQ quality labels]
  end
  subgraph Train["ml/train · Kaggle GPU"]
    P[prep_desktop · prep_mbrset] --> T[train.py<br/>FDA + CORAL + INT8]
    P --> F[federated.py<br/>FedAvg · FedBN · DP-SGD]
    P --> Q[quality_gate.py<br/>linear probe]
  end
  subgraph Eval["ml/evaluate"]
    A[analysis.py]
    R[referral_rules.py]
    H[heatmap_audit.py]
  end
  D1 & D2 & D3 --> P
  T --> A & R & H
  T & Q --> X[ml/export<br/>4 ONNX files + app_config.json]
  R -->|thresholds, validation only| X
  X --> M[models/] --> APP[android/<br/>Kotlin · ONNX Runtime]
```

<details>
<summary><b>What's in the repo</b></summary>

```
AyushDrishti/
├── ml/
│   ├── ayush/                  the library
│   │   ├── data.py             retina crop, manifests, domain- and class-balanced sampling
│   │   ├── fda.py              Fourier domain adaptation, in PyTorch and as an ONNX graph
│   │   ├── models.py           MobileNetV3-Small, CORAL and cross-entropy heads
│   │   ├── quant.py            weight-only INT8, full-integer QAT, PTQ baseline
│   │   ├── gate.py             photo quality: brightness and sharpness rules, learned stage
│   │   ├── gradcam.py          Grad-CAM++ for the referable-DR logit
│   │   └── metrics.py          QWK, AUC, thresholds, patient-level bootstrap
│   ├── train/
│   │   ├── prep_mbrset.py      caches mBRSET with its patient-level split
│   │   ├── prep_desktop.py     caches EyePACS, APTOS and IDRiD; fixes the splits
│   │   ├── train.py            FP32 training, validation-only choices, INT8, one test pass
│   │   ├── federated.py        four simulated clinics, with or without differential privacy
│   │   └── quality_gate.py     fits the quality probe on mBRSET labels
│   ├── evaluate/
│   │   ├── analysis.py         every model on mBRSET, paired differences
│   │   ├── desktop_baseline.py the desktop-only model on mBRSET
│   │   ├── int8_model.py       the app's own INT8 file on mBRSET
│   │   ├── referral_rules.py   per-eye rules and the grey zone
│   │   ├── quality_gate.py     desktop thresholds against phone thresholds
│   │   ├── other_cameras.py    cameras no model was trained on
│   │   └── heatmap_audit.py    is the heatmap right, and does it depend on the model?
│   ├── export/                 builds the app's model files
│   └── run_kaggle.py           pushes any training job to a Kaggle GPU
├── android/                    the app: Kotlin, Jetpack Compose, CameraX, ONNX Runtime
├── models/                     where the exported models go (not in git)
└── docs/                       the images on this page
```

</details>

## Method

### 1 · Train on both kinds of camera

mBRSET has only 476 training photos with referable DR (grade 2 or worse), too few to learn the rare grades from. So
the grader is first trained on desktop photos, then continues on desktop **and** mBRSET photos, with mBRSET filling half
of every epoch.

| Domain | Camera | Photos | Role |
|---|---|--:|---|
| **mBRSET** | handheld (Phelcom Eyer), Brazil | 2,708 / 716 / 1,460 graded | train / validation / **main test** |
| EyePACS 2015 | desktop, USA | 92,777 in total<br>with APTOS and IDRiD | train, validation, test |
| APTOS 2019 | desktop, India | | train, validation, test |
| IDRiD | desktop, India | | train, validation, test, 81 lesion masks |
| FD3611 | smartphone-assisted, Bangladesh | DR or normal | external test only |

mBRSET comes from its 448 px datathon release (the originals are 1600 px) with that release's patient-level split.

### 2 · Fourier domain adaptation (FDA)

A camera's colour and lighting sit in the low-frequency amplitude; vessels and lesions sit in the phase. Replacing the
first and keeping the second changes the camera style without touching the anatomy:

$$x^{t}=\mathcal{F}^{-1}\left(\left[M_{\beta}\circ\mathcal{A}(t)+(1-M_{\beta})\circ\mathcal{A}(x)\right]e^{\,j\mathcal{P}(x)}\right)$$

In training, half of the photos borrow the style of a batch-mate from another dataset. On the phone, every photo is
moved to one reference style inside `preprocess.onnx`, using the ONNX `DFT` operator.

### 3 · An ordinal grader

MobileNetV3-Small at 512 × 512 with a CORAL head: four "is it worse than grade *k*?" outputs that share one weight
vector, which keeps the probabilities consistent with the order of the grades. The second one is the referral score.

$$P(y>k\mid x)=\sigma\left(\mathbf{w}^{\top}\mathbf{h}(x)+b_{k}\right),\quad k=0,\dots,3$$

### 4 · Test-time ensemble and referral

For an eye *e* with photos *E*, the grade probabilities are averaged over each photo and its mirror image:

$$\bar{\mathbf{p}}_{e}=\frac{1}{2|E|}\sum_{x\in E}\left[\mathbf{p}(x)+\mathbf{p}(\mathrm{flip}(x))\right]$$

The eye is referred above a threshold set for 90% sensitivity on validation. Scores in a **grey zone** just below it
trigger one retake instead of a guess.

### 5 · The parts around the grader

| Part | How it works | File |
|---|---|---|
| **Weight-only INT8** | per-channel int8 weights, float activations: a few stem channels are about 100 times larger than the rest and break full-integer quantisation | `ml/ayush/quant.py` |
| **Quality gate** | brightness and sharpness rules, then a logistic probe on frozen EfficientNet-B0 features; a photo already graded referable is never refused | `ml/train/quality_gate.py` |
| **Attention map** | Grad-CAM++ in closed form, a 1–2 ms ONNX graph that needs no backpropagation | `ml/export/export_app.py` |
| **Federated learning** | FedAvg or FedBN; DP-SGD per clinic with a public warm start, only the last block trained, batches of 1,024 | `ml/train/federated.py` |

## Results

Thresholds, the choice of model and every setting come from **validation only**. Intervals are 95% CIs from 1,000
patient-level bootstrap resamples.

<img src="docs/mbrset_results.png" alt="mBRSET test QWK with 95% intervals: mixed 0.829, second seed 0.828, FDA off 0.827, with phone-look 0.823, INT8 as in the app 0.818, desktop only 0.791, phone only 0.735. Agreement between two retina specialists is 0.863." width="100%">

<div align="center"><sub>The dashed line is the agreement between two retina specialists reported by the mBRSET authors.</sub></div>

### mBRSET test · 1,460 photos, 386 patients

| Model | QWK [95% CI] | Referable AUC | Sensitivity / specificity |
|---|:--:|:--:|:--:|
| **mixed** (desktop + phone) | **0.829** [0.770, 0.876] | **0.943** | 87.5% / 87.6% |
| mixed, INT8, as in the app | **0.818** [0.754, 0.869] | 0.938 | 80.7% / 93.4% |
| desktop only | 0.791 [0.732, 0.844] | 0.910 | 83.3% / 89.5% |
| phone only | 0.735 [0.657, 0.799] | 0.900 | 81.1% / 82.0% |

- **Mixing helps.** `mixed` beats desktop-only by **+0.038** QWK (paired 95% CI 0.009 to 0.067) and phone-only by
  **+0.094** (0.052 to 0.149). A second seed lands within 0.001.
- **So does the ensemble.** One photo gives 0.807, two photos 0.825, two photos with mirrors **0.829**.

### Per eye · 753 eyes

| Rule | Sensitivity | Specificity | Note |
|---|:--:|:--:|---|
| **Mean of both photos** | 89.9% | 85.4% | what the app does; its INT8 model scores 85.9% / 87.1% |
| Both photos must agree | 87.2% | 60.1% | a lesion is often visible in only one photo |
| Either photo is enough | 89.3% | 86.1% | |
| **Mean + grey zone** | **93.9%** | **90.0%** | on the eyes it decides, with 20.1% sent for a retake; INT8: 93.1% / 88.6%, 23.5% |

### Everything else

| Test | Result | Against |
|---|---|---|
| **Desktop test sets** (INT8, one photo) | EyePACS **0.757** · APTOS **0.897** · IDRiD **0.820** QWK | mean QWK 0.825, FP32 0.811 |
| **FD3611**, unseen camera | AUC **0.953**, DR against normal | 0.955 with FDA off |
| **INT8 size** | **1.64 MB** (1.63 MB as exported for the app) | 6.08 MB in FP32 |
| **Quality gate** (AUC 0.948) | refuses **73.0%** of bad photos, 4.7% of good ones and 0.4% of referable ones | desktop-tuned gate refused 63.6% of good ones |
| **Federated**, four simulated clinics | FedAvg 0.715 · FedBN 0.716 mean QWK | 0.810 trained centrally |
| **Differential privacy**, three clinics | ε = 8: 0.709 · ε = 3: 0.699 · ε = 1: 0.697 mean QWK | 0.766 without noise |

## What did not work

> [!NOTE]
> The negatives are part of the result, so they stay on this page.

- **FDA brought no measurable gain**, neither on mBRSET (0.829 with, 0.827 without) nor on an unseen camera (AUC 0.953
  with, 0.955 without). It stays because it does no harm, and our own lens is still untested.
- **FedBN did not beat FedAvg**, and both are well below central training.
- **Full-integer INT8 collapsed**: QWK 0.233 with quantisation-aware training, 0.009 with post-training quantisation.
- **Grad-CAM++ fails its sanity check.** After the output layer is randomised, the map still correlates 0.888 with the
  original, and its peak hits a lesion in only 27% of photos. The app calls it an attention aid, *not a lesion map*, and
  no decision uses it.
- **The quality gate belongs to one camera.** It refuses 76% of the photos from a Remidio phone camera it was not fitted on,
  so a new lens needs a new fit.

## On the phone

<img src="docs/app.jpg" alt="Three app screens: a new screening with photo tips; a result reading Refer urgently, with the attention map over the retina; a result reading No referable retinopathy, routine follow-up in 12 months" width="100%">

<div align="center"><sub><b>New screening</b> · <b>an eye to refer</b> · <b>a healthy eye</b>. Sample photos from IDRiD, CC BY 4.0.</sub></div>

Measured on a Samsung Galaxy F14 5G (Exynos 1330, Android 15), CPU only: four runs of 20 repeats on one sample photo.
Two full
screenings of two photos each took 2.7 s and 1.7 s, and gave the same grades and scores as the same models on a laptop.

| Stage | Median time | Model |
|---|--:|---|
| Retina crop and resize | 428–448 ms | Kotlin |
| Quality rules | 5 ms | Kotlin |
| FDA and normalisation | 312–326 ms | `preprocess.onnx`, 3.20 MB |
| Grader, photo + mirror | 111–116 ms | `dr_int8.onnx`, 1.63 MB |
| Quality model | 200–212 ms | `gradability.onnx`, 16.04 MB |
| Attention map | 1–2 ms | `explain.onnx`, 2.40 MB |
| **Total per photo** | **1.06–1.11 s** | about 400 MB of memory |

## Built with

<p>
<img alt="Python" src="https://img.shields.io/badge/Python-0e1714?style=flat-square&logo=python&logoColor=d6ad5c">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-0e1714?style=flat-square&logo=pytorch&logoColor=e0a96d">
<img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX_Runtime-0e1714?style=flat-square&logo=onnx&logoColor=e8f1ec">
<img alt="Opacus" src="https://img.shields.io/badge/Opacus-0e1714?style=flat-square">
<img alt="Kaggle" src="https://img.shields.io/badge/Kaggle-0e1714?style=flat-square&logo=kaggle&logoColor=80d3b8">
<img alt="Kotlin" src="https://img.shields.io/badge/Kotlin-0e1714?style=flat-square&logo=kotlin&logoColor=80d3b8">
<img alt="Jetpack Compose" src="https://img.shields.io/badge/Jetpack_Compose-0e1714?style=flat-square&logo=jetpackcompose&logoColor=80d3b8">
<img alt="CameraX" src="https://img.shields.io/badge/CameraX-0e1714?style=flat-square&logo=android&logoColor=80d3b8">
</p>

## Run it locally

The trained models and the data are **not** in this repository ([why](models/README.md)). With your own access to the
datasets, the whole pipeline runs from here.

```bash
pip install -r requirements.txt
pip install --no-deps opacus
export KAGGLE_USERNAME=<you>
```

**1. Prepare and train.** Put the mBRSET release in `data/mbrset/`. The header of
[`ml/run_kaggle.py`](ml/run_kaggle.py) lists the private Kaggle datasets each job reads.

```bash
python ml/train/prep_mbrset.py              # local cache of all 5,164 photos
python ml/run_kaggle.py prep                # then: desktop-base, desktop-eyepacs, mixed, quality-gate
python ml/run_kaggle.py status mixed
python ml/run_kaggle.py output mixed        # -> ml/build/output/mixed/run/
```

<details>
<summary><b>2. Evaluate and export</b>, in this order</summary>
<br>

`ml/build/gradability.onnx` is an EfficientNet-B0 trained on the EyeQ quality labels, exported with the outputs `probs`
and `features`.

```bash
# the desktop-only baseline
python ml/export/export_app.py ml/build/output/desktop-base/run ml/build/assets_desktop \
    --manifest ml/build/output/prep/manifest.csv
python ml/evaluate/desktop_baseline.py

# the quality gate
python ml/evaluate/quality_gate.py
python ml/export/export_gate.py

# the app's models: export, measure the thresholds on the INT8 file itself, export again with them
python ml/export/export_app.py ml/build/output/mixed/run models --gate-dir ml/build/results/gate
python ml/evaluate/int8_model.py
python ml/evaluate/referral_rules.py --int8
python ml/export/export_app.py ml/build/output/mixed/run models \
    --gate-dir ml/build/results/gate --rules ml/build/results/rules_int8.json

# the tables on this page
python ml/evaluate/analysis.py              # needs every mBRSET job finished
python ml/evaluate/referral_rules.py
python ml/evaluate/other_cameras.py         # needs FD3611.zip and Test.zip in data/external/
```

</details>

**3. Build the app** once `models/` holds the five files. You need JDK 21 and the Android SDK.

```bash
cd android && ./gradlew :app:assembleDebug
```

| Kaggle job | What it trains |
|---|---|
| `desktop-base` · `desktop-eyepacs` | the desktop-only baseline · the public warm start for differential privacy |
| `mixed` | the main model |
| `mixed-seed1` · `mixed-nofda` · `mixed-phonelook` | the main model with one thing changed |
| `phone-only` | mBRSET labels only |
| `federated` · `federated-dp` | FedAvg and FedBN · the privacy curve |
| `quality-gate` · `heatmap-audit` | the quality probe · the Grad-CAM++ tests |

## Earlier work

The project began with desktop cameras only: EyePACS, APTOS and IDRiD, with FDA meant to bridge the gap to a phone. That
model is kept as the `desktop-base` job. It is the starting point of the main model and the baseline it has to beat.

## Credits and licences

<details>
<summary><b>Data and methods</b></summary>
<br>

| Dataset | Terms |
|---|---|
| [mBRSET](https://doi.org/10.1038/s41597-025-04627-3) (Wu et al., *Scientific Data* 2025) | PhysioNet data use agreement; no photo is shown or shared here |
| [EyePACS 2015](https://www.kaggle.com/c/diabetic-retinopathy-detection) · [APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection) | Kaggle competition terms |
| IDRiD (Porwal et al., *Data* 2018) | CC BY 4.0; the retina photos in the diagram, the app screens and the app's two samples come from it |
| [FD3611](https://doi.org/10.6084/m9.figshare.32086296) (Ridoy et al., 2026) | CC BY 4.0 |
| EyeQ quality labels (Fu et al., MICCAI 2019) | labels for EyePACS photos |

**Methods:** FDA (Yang and Soatto, CVPR 2020) · CORAL (Cao et al., 2020) · MobileNetV3 (Howard et al., ICCV 2019) ·
FedBN (Li et al., ICLR 2021) · DP-SGD (Abadi et al., CCS 2016) · Grad-CAM++ (Chattopadhay et al., WACV 2018) · sanity
checks for saliency maps (Adebayo et al., NeurIPS 2018).

**Fonts:** Poppins and Noto Sans, SIL Open Font License.

</details>

**Licence:** all rights reserved until the research is published; see [LICENSE](LICENSE).

<div align="center">
<br>
<sub><b>Sanchari Mouri · Debangshi Pramanik · Moumita Saha · Arunavo Chakraborty · Risit Ojha · Esha Choudhury</b><br>
CSE (AI), University of Engineering &amp; Management, Kolkata</sub>
</div>
