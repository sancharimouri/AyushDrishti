# Model files

The app needs five files in this folder. They are **not in the repository**: the models are trained on mBRSET, whose
data use agreement restricts sharing, and the work is not published yet. Git ignores everything here except this page.

| File | Size | What it does |
|---|--:|---|
| `preprocess.onnx` | 3.20 MB | inference FDA to the reference style + ImageNet normalisation |
| `dr_int8.onnx` | 1.63 MB | MobileNetV3-Small + CORAL head, weight-only INT8; outputs `logits` and `features` |
| `gradability.onnx` | 16.04 MB | quality gate: EfficientNet-B0 features + a linear probe |
| `explain.onnx` | 2.40 MB | closed-form Grad-CAM++ from `features` |
| `app_config.json` | 2 KB | input size, thresholds, per-eye rule, grade names and actions |

## How to make them

Train first with `ml/run_kaggle.py` (its header lists the jobs, their order and the private datasets they read) and
download each finished job with `python ml/run_kaggle.py output <job>`. `ml/build/gradability.onnx` is an EfficientNet-B0
trained on the EyeQ quality labels, exported with the outputs `probs` and `features`. Then, from the project root:

```bash
# desktop-only baseline
python ml/export/export_app.py ml/build/output/desktop-base/run ml/build/assets_desktop \
    --manifest ml/build/output/prep/manifest.csv
python ml/evaluate/desktop_baseline.py

# quality gate
python ml/evaluate/quality_gate.py
python ml/export/export_gate.py

# app models: export, measure the thresholds on the INT8 file itself, export again with them
python ml/export/export_app.py ml/build/output/mixed/run models --gate-dir ml/build/results/gate
python ml/evaluate/int8_model.py
python ml/evaluate/referral_rules.py --int8
python ml/export/export_app.py ml/build/output/mixed/run models \
    --gate-dir ml/build/results/gate --rules ml/build/results/rules_int8.json
```
