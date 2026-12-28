<div align="center">

<img src="docs/banner.jpg" alt="AyushDrishti: diabetic retinopathy screening on a phone, without internet" width="100%">

<br><br>

<a href="#results"><img alt="mBRSET test QWK 0.829" src="https://img.shields.io/badge/mBRSET_QWK-0.829-c8703c?style=for-the-badge&labelColor=090a0b"></a>
<a href="#results"><img alt="Referable DR AUC 0.943" src="https://img.shields.io/badge/referable_AUC-0.943-c8703c?style=for-the-badge&labelColor=090a0b"></a>
<img alt="Android 7 and later, offline" src="https://img.shields.io/badge/android_7+-offline-c8703c?style=for-the-badge&labelColor=090a0b&logo=android&logoColor=f4f4f2">
<a href="LICENSE"><img alt="All rights reserved" src="https://img.shields.io/badge/licence-all_rights_reserved-9a9a96?style=for-the-badge&labelColor=090a0b"></a>

<p>
  <a href="#how-it-fits-together"><b>Architecture</b></a> ·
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

<img src="docs/app.jpg" alt="Three app screens: a new screening, a result reading Refer urgently, and a result reading No referable retinopathy" width="100%">

> [!IMPORTANT]
> A research prototype and screening aid, not a diagnosis. It has been tested on public datasets, not yet on photos from
> our own lens.

## How it fits together

```mermaid
flowchart LR
  A[Two photos<br/>per eye] --> B[Crop and<br/>quality check]
  B -->|unusable| A
  B --> C[Match camera style<br/>Fourier adaptation]
  C --> D[MobileNetV3-Small<br/>CORAL head, INT8]
  D --> E[Average over photos<br/>and mirror images]
  E --> F{Refer, retake<br/>or rescreen}
```

The grader is first trained on desktop-camera photos (EyePACS, APTOS, IDRiD), then on those together with
**mBRSET**, a public set of retina photos from a handheld camera. It is compressed to INT8 and runs in ONNX Runtime.

```
ml/ayush/       models, Fourier adaptation, INT8, quality gate, metrics
ml/train/       data preparation, training, federated learning
ml/evaluate/    tests on mBRSET and other cameras
ml/export/      builds the app's model files
android/        the app: Kotlin, Jetpack Compose, CameraX
models/         exported models go here (not in git)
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

**Licence:** all rights reserved until the research is published; see [LICENSE](LICENSE).

<div align="center">
<br>
<sub><b>Sanchari Mouri · Debangshi Pramanik · Moumita Saha · Arunavo Chakraborty · Risit Ojha · Esha Choudhury</b><br>
CSE (AI), University of Engineering &amp; Management, Kolkata</sub>
</div>
