# detectlab

Paste ground-truth boxes and detections and get mAP, per-class AP, precision and recall at your confidence threshold, class confusions, and measurement error.

- Standard all-point average precision at an IoU threshold you choose.
- Precision, recall and F1 at a confidence threshold, with per-class true and false positives and misses.
- Shows which classes get confused with which.
- Optional volume on both sides adds mean error and bias on matched objects. Optional ms adds speed.

## Run it

Open `index.html`. No build step, nothing leaves the browser.

## Tests

```bash
node test.js
```

The tests include hand-computed cases: IoU of 1/3, AP of 0.5 + 0.5 x 2/3 for a TP, FP, TP sequence, half recall, duplicates counted as false positives, and threshold effects.

## Scope

Boxes only. It does not compute mAP across multiple IoU thresholds.
