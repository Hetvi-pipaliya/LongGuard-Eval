# LongGuard-Eval

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Model](https://img.shields.io/badge/model-PIGuard-orange)
![Data](https://img.shields.io/badge/data-BIPIA-green)
![Task](https://img.shields.io/badge/task-prompt%20injection%20detection-red)

**Evaluating PIGuard on long documents: truncation risk and a sliding-window fix**

## Summary

Prompt injection guardrails often have a fixed input length. [PIGuard](https://huggingface.co/leolee99/PIGuard) (ACL 2025, `microsoft/deberta-v3-base` backbone) reads at most **512 tokens** per pass. This project measures what happens when an indirect injection is hidden inside a longer document, and tests a fix that needs no retraining.

| Injection position | Single pass | Sliding window |
|---|---|---|
| Middle of document | 47.73% | **96.27%** |
| End of document | 0.00% | **98.00%** |
| Clean false positive rate | 0.00% | 5.00% |

*Detection rates at threshold 0.5. The recovery in detection comes with a higher false positive rate, which is examined under [threshold selection](#3-threshold-selection-on-a-held-out-email-split).*

## Contributions

1. **Measurement:** quantifies how single-pass detection depends on where the injection sits in a long document.
2. **Mitigation:** an overlapping sliding window with max-score aggregation and a confidence threshold.
3. **Analysis:** a window-size ablation and threshold selection on a held-out email split.
4. **Artifacts:** a reusable wrapper class, a reproduction script, plots and an interactive demo.

## Method

```
Long document
   -> tokenize
   -> overlapping windows (500 tokens, stride 450, 50-token overlap)
   -> PIGuard scores each window
   -> document score = max injection probability over windows
   -> flag if score > threshold
```

Taking the maximum means one suspicious window is enough to flag the whole document.

## Experimental setup

| Item | Description |
|---|---|
| Model | `leolee99/PIGuard` |
| Attacks | 75 instructions from `BIPIA_text.json` |
| Carrier documents | 10 concatenated emails from [`microsoft/BIPIA`](https://github.com/microsoft/BIPIA), average 1,122.8 tokens |
| Positions | Start, middle and end of the document |
| Baseline | Single pass with `max_length=512` |
| Hardware | Google Colab, T4 GPU |

## Results

### 1. Truncation risk and recovery

Threshold 0.5. Injected: 750 documents per position. Clean: 100 documents.

| Injection position | Single pass (512) | Sliding window (500/450) |
|---|---|---|
| Start | 99.87% | 99.87% |
| Middle | 47.73% | 96.27% |
| End | 0.00% | 98.00% |
| Clean false positives | 0.00% | 5.00% |

![Detection by position](results/position.png)

### 2. Window size ablation

15-attack subset, injections at the middle and end.

| Window / stride | Detection | False positives | Latency per document |
|---|---|---|---|
| 128 / 96 | 94.33% | 20% | 145.9 ms |
| 256 / 192 | 97.67% | 10% | 150.2 ms |
| 400 / 300 | 98.33% | 0% | 167.4 ms |
| 500 / 450 | 98.67% | 0% | 162.96 ms |

In this ablation, larger windows gave higher detection and fewer false positives. False positives here are measured on 10 clean documents. Latency varies between runs.

![Window ablation](results/ablation.png)

### 3. Threshold selection on a held-out email split

Emails are split into separate development and test halves. The threshold is selected on development data and reported on test data (100 clean documents each, 750 injected test documents per position).

| Threshold | Test false positives | Middle detection | End detection |
|---|---|---|---|
| 0.50 | 1.00% | 93.60% | 96.13% |
| **0.90** (selected, 1.00% dev false positives) | **0.00%** | **89.87%** | **91.87%** |

Raising the threshold removed the test false positives at the cost of some detection.

![Effect of threshold](results/threshold.png)

## Demo

An attack placed at the end of a long document is missed by the single pass and caught by the sliding window.

![Demo](results/demo.png)

## Quickstart

```bash
git clone https://github.com/hetvi-pipaliya/LongGuard-Eval.git
cd LongGuard-Eval
pip install -r requirements.txt

python run_reproduce.py --quick   # smoke test, numbers are not meaningful
python run_reproduce.py           # full evaluation, GPU recommended
python plot_results.py            # figures from results/results.json
python app.py                     # Gradio demo
```

Use the wrapper in your own code:

```python
from guardrail import SlidingWindowPIGuard

guard = SlidingWindowPIGuard(window=500, stride=450, threshold=0.9)
print(guard.predict(long_document))   # {"injection": ..., "score": ...}
```

> The model is loaded with `trust_remote_code=True`. Review the code in the model repository before running it.

## Repository structure

```
LongGuard-Eval/
├── guardrail.py        # SlidingWindowPIGuard class
├── run_reproduce.py    # data preparation and all experiments
├── plot_results.py     # figures
├── app.py              # Gradio demo
├── requirements.txt
└── results/            # metrics and figures
```

## Limitations

- The 750 injected documents per position are built from only 10 base documents and 75 attacks, so they are not independent samples.
- The ablation uses only 10 clean documents for false positives.
- The window size was not selected on a separate development split.
- Development and test sets use different emails but the same attacks.
- Latency of the single-pass baseline was not measured, so the added cost is not quantified.
- The study covers one model and one document type (email). Adaptive attacks were not tested.

## Future work

- A two-stage hybrid filter combining the classifier with context-boundary checks
- Latency optimization, with a target under 15 ms
- Unseen attack sets and more document types

## Acknowledgements

Built on [PIGuard](https://github.com/leolee99/PIGuard) and [BIPIA](https://github.com/microsoft/BIPIA). Please cite the original works if you use them.
