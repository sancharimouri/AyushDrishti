<div align="center">

<img src="docs/banner.jpg" alt="AyushDrishti: diabetic retinopathy screening on a phone, without internet" width="100%">

<br><br>

<a href="#results"><img alt="mBRSET test QWK 0.829" src="https://img.shields.io/badge/mBRSET_QWK-0.829-c8703c?style=for-the-badge&labelColor=090a0b"></a>
<a href="#results"><img alt="Referable DR AUC 0.943" src="https://img.shields.io/badge/referable_AUC-0.943-c8703c?style=for-the-badge&labelColor=090a0b"></a>
<img alt="Android 7 and later, offline" src="https://img.shields.io/badge/android_7+-offline-c8703c?style=for-the-badge&labelColor=090a0b&logo=android&logoColor=f4f4f2">
<a href="LICENSE"><img alt="All rights reserved" src="https://img.shields.io/badge/licence-all_rights_reserved-9a9a96?style=for-the-badge&labelColor=090a0b"></a>

<p>
  <a href="#how-it-fits-together"><b>Architecture</b></a> ·
  <a href="#repository-structure"><b>Structure</b></a> ·
  <a href="#results"><b>Results</b></a> ·
  <a href="#run-it-locally"><b>Run locally</b></a> ·
  <a href="#credits"><b>Credits</b></a>
</p>

</div>

**AyushDrishti grades diabetic retinopathy (DR) from a retina photo taken with a clip-on lens, on the health worker's own
phone.** It is built for India's ASHA and ANM workers, who visit patients at home but have no retinal camera.

- **One clear decision:** a grade from 0 to 4, and *refer*, *retake* or *rescreen in a year*.
- **Fully offline:** the app has no network permission, so photos never leave the phone.
- **Small and quick:** a 1.6 MB grader, about 1.1 s per photo on a Galaxy F14 without a GPU.
- **Hindi and English** throughout.

<table>
  <tr>
    <td width="33%"><img src="docs/app-new-screening.webp" alt="New screening: patient details, which eye, and tips for a good photo" width="100%"></td>
    <td width="33%"><img src="docs/app-refer.webp" alt="Result: refer urgently, with the attention map over the retina" width="100%"></td>
    <td width="33%"><img src="docs/app-healthy.webp" alt="Result: no referable retinopathy, routine follow-up in 12 months" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>New screening</b></sub></td>
    <td align="center"><sub><b>An eye to refer</b></sub></td>
    <td align="center"><sub><b>A healthy eye</b></sub></td>
  </tr>
</table>

> [!IMPORTANT]
> A research prototype and screening aid, not a diagnosis. It has been tested on public datasets, not yet on photos from
> our own lens.

## How it fits together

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

The grader is first trained on desktop-camera photos (EyePACS, APTOS, IDRiD), then on those together with
**mBRSET**, a public set of retina photos from a handheld camera. On the phone, each photo is cropped, checked for
quality and matched to one camera style. The grades are averaged over both photos of an eye and their mirror images.

## Repository structure

```
AyushDrishti/
├── ml/                          training and testing, in Python
│   ├── ayush/                   shared library
│   │   ├── data.py              retina crop, datasets, balanced sampling
│   │   ├── models.py            MobileNetV3-Small with the CORAL head
│   │   ├── fda.py               Fourier domain adaptation
│   │   ├── quant.py             INT8 compression
│   │   ├── gate.py              photo quality check
│   │   ├── gradcam.py           attention map
│   │   └── metrics.py           QWK, AUC, thresholds, confidence intervals
│   ├── train/                   1. prepare the data; train the grader, quality gate and federated models
│   ├── evaluate/                2. test on mBRSET and on other cameras
│   ├── export/                  3. build the model files for the app
│   └── run_kaggle.py            runs any training job on a Kaggle GPU
├── models/                      the exported model files go here (not in git)
├── android/                     the app, in Kotlin
│   └── app/src/main/java/org/ayushdrishti/
│       ├── Pipeline.kt          one screening, from photo to decision
│       ├── Preprocess.kt        the same retina crop as in training
│       ├── Store.kt             saved screenings, kept on the phone
│       ├── Texts.kt             all wording, in English and Hindi
│       └── ui/                  screens, in Jetpack Compose
└── docs/                        images for this page
```

## Results

mBRSET test set: 1,460 photos of 386 patients the model never saw. Thresholds were chosen on validation data.

| Trained on | QWK [95% CI] | Referable AUC | Sensitivity / specificity |
|---|:--:|:--:|:--:|
| **Desktop + handheld** | **0.829** [0.770, 0.876] | **0.943** | 87.5% / 87.6% |
| ↳ INT8, as in the app | 0.818 [0.754, 0.869] | 0.938 | 80.7% / 93.4% |
| Desktop only | 0.791 [0.732, 0.844] | 0.910 | 83.3% / 89.5% |
| Handheld only | 0.735 [0.657, 0.799] | 0.900 | 81.1% / 82.0% |

## Run it locally

Models and data are not included; [models/README.md](models/README.md) explains how to produce them.

```bash
pip install -r requirements.txt
python ml/train/prep_mbrset.py          # mBRSET release in data/mbrset/
python ml/run_kaggle.py mixed           # train the main model on a Kaggle GPU

cd android && ./gradlew :app:assembleDebug    # needs JDK 21, the Android SDK and the files in models/
```

## Credits

**Data:** [mBRSET](https://doi.org/10.1038/s41597-025-04627-3) (PhysioNet data use agreement),
[EyePACS](https://www.kaggle.com/c/diabetic-retinopathy-detection) and
[APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection) (competition terms), EyeQ quality labels, and IDRiD
(Porwal et al., 2018, CC BY 4.0), the source of the retina photos on this page (banner cropped and toned).

**Licence:** all rights reserved. The code is here to read; the trained models are not shared. Neither may be reused, trained
or retrained without the authors' written permission; see [LICENSE](LICENSE).

<div align="center">
<br>
<sub><b>Sanchari Mouri · Debangshi Pramanik · Moumita Saha · Arunavo Chakraborty · Risit Ojha · Esha Choudhuri</b><br>
CSE (AI), University of Engineering &amp; Management, Kolkata</sub>
</div>
