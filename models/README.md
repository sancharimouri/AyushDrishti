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

Make them from a finished `mixed` run and a finished `quality-gate` run (see the main README):

```bash
python ml/export/export_gate.py
python ml/export/export_app.py ml/build/output/mixed/run models \
    --gate-dir ml/build/results/gate --rules ml/build/results/rules_int8.json
```

`rules_int8.json` holds thresholds measured on the INT8 model itself, so the first export runs without `--rules`,
then `int8_model.py` and `referral_rules.py --int8` score it, and the second export adds the thresholds.
