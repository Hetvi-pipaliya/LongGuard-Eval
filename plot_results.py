import json
import matplotlib.pyplot as plt
import numpy as np

with open("results/results.json") as f:
    r = json.load(f)


def bars(filename, title, labels, series):
    x = np.arange(len(labels))
    width = 0.8 / len(series)
    plt.figure(figsize=(8, 5))
    for i, (name, values) in enumerate(series.items()):
        b = plt.bar(x + i * width, values, width, label=name)
        plt.bar_label(b, fmt="%.2f", fontsize=8)
    plt.xticks(x + width * (len(series) - 1) / 2, labels)
    plt.ylim(0, 115)
    plt.ylabel("%")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/{filename}", dpi=200)
    plt.close()


pos = ["start", "middle", "end"]
bars("position.png", "Detection by injection position (threshold=0.5)", pos,
     {"Single pass (512)": [r["main"][p]["baseline"] for p in pos],
      "Sliding window": [r["main"][p]["window"] for p in pos]})

ab = r["ablation"]
bars("ablation.png", "Window size ablation",
     [f"{a['window']}/{a['stride']}" for a in ab],
     {"Detection": [a["detection"] for a in ab],
      "False positives": [a["fp"] for a in ab]})

h = r["heldout"]
bars("threshold.png", "Held-out test: effect of threshold",
     [str(t["threshold"]) for t in h],
     {"Middle": [t["middle"] for t in h],
      "End": [t["end"] for t in h],
      "Test FP": [t["test_fp"] for t in h]})

print("3 graphs results/ folder mein save ho gaye")