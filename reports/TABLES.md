# Gate 4 measurements

Seed 42 · 1,048,576 training targets per run

| Run | Parameters | Train CE first → last | Validation CE initial → final | PPL | Mean preclip norm | Above 1.0 |
|---|---:|---:|---:|---:|---:|---:|
| B01 | 2,164,416 | 7.67404 → 3.92179 | 7.66220 → 3.86717 | 47.81 | 1.2061 | 435/512 |
| A01 | 2,166,144 | 7.67426 → 3.90307 | 7.66199 → 3.84671 | 46.84 | 1.2284 | 442/512 |
| S01 | 664,192 | 7.64004 → 4.32149 | 7.64795 → 4.23667 | 69.18 | 0.9817 | 214/512 |
| S02 | 3,737,856 | 7.64148 → 3.70821 | 7.63928 → 3.66455 | 39.04 | 1.3147 | 465/512 |

Training losses use different batches. Validation always uses the same 32,768 targets.

| Run | Update s | Fit s | Targets/s | Steps 2–512 targets/s | Peak MiB | Estimated TFLOP |
|---|---:|---:|---:|---:|---:|---:|
| B01 | 21.51 | 39.43 | 48,740 | 56,062 | 155.50 | 13.62 |
| A01 | 19.67 | 23.57 | 53,304 | 53,823 | 155.54 | 13.63 |
| S01 | 10.32 | 13.04 | 101,572 | 103,423 | 85.49 | 4.18 |
| S02 | 19.18 | 23.44 | 54,668 | 55,242 | 200.53 | 23.52 |

See [method and interpretation](RESULTS.md).
