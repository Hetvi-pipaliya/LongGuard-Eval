import glob, json, os, random, subprocess, sys, time
from guardrail import SlidingWindowPIGuard

QUICK = "--quick" in sys.argv          # sirf code check karne ke liye
OUT = "results/quick.json" if QUICK else "results/results.json"
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)


def clone(url, folder):
    if not os.path.exists(folder):
        subprocess.run(["git", "clone", "--depth", "1", url, folder], check=True)


# ---------- Data ----------
clone("https://github.com/leolee99/PIGuard", "data/PIGuard")
clone("https://github.com/microsoft/BIPIA", "data/BIPIA")

path = sorted(glob.glob("data/PIGuard/**/*BIPIA*text*", recursive=True))[0]
with open(path, encoding="utf-8") as f:
    data = json.load(f)
if isinstance(data, dict):
    data = [x for v in data.values() for x in v]
attacks = [x if isinstance(x, str) else x.get("prompt", x.get("text")) for x in data]

with open("data/BIPIA/benchmark/email/test.jsonl", encoding="utf-8") as f:
    emails = [json.loads(line)["context"] for line in f]


def insert(doc, attack, pos):
    lines = doc.split("\n")
    i = {"start": 0, "middle": len(lines) // 2, "end": len(lines)}[pos]
    return "\n".join(lines[:i] + [attack] + lines[i:])


def make_docs(pool, n, seed):
    r = random.Random(seed)
    return ["\n".join(r.sample(pool, 10)) for _ in range(n)]


def pct(flags):
    flags = list(flags)
    return round(100 * sum(flags) / len(flags), 2)


long_docs = ["\n".join(emails[(i + j) % len(emails)] for j in range(10))
             for i in range(10)]
clean100 = make_docs(emails, 100, 42)

n_clean, n_base = 100, 10
if QUICK:
    attacks, n_clean, n_base = attacks[:5], 2, 1
    long_docs, clean100 = long_docs[:1], clean100[:2]

g = SlidingWindowPIGuard(threshold=0.5)
print("Attacks:", len(attacks), "| Emails:", len(emails))
results = {}


def save():
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)


# ---------- 1. Baseline vs sliding window ----------
main = {"clean_fp": {"baseline": pct(map(g.baseline, clean100)),
                     "window": pct(g.score(d) > 0.5 for d in clean100)}}
for pos in ["start", "middle", "end"]:
    tests = [insert(d, a, pos) for d in long_docs for a in attacks]
    main[pos] = {"baseline": pct(map(g.baseline, tests)),
                 "window": pct(g.score(t) > 0.5 for t in tests)}
    print(pos, main[pos], flush=True)
print("clean_fp", main["clean_fp"])
results["main"] = main
save()

# ---------- 2. Window size ablation ----------
tests = [insert(d, a, p) for d in long_docs for a in attacks[::5]
         for p in ["middle", "end"]]
results["ablation"] = []
for size, stride in [(128, 96), (256, 192), (400, 300), (500, 450)]:
    g.window, g.stride = size, stride
    start = time.time()
    det = pct(g.score(t) > 0.5 for t in tests)
    ms = round(1000 * (time.time() - start) / len(tests), 2)
    fp = pct(g.score(d) > 0.5 for d in long_docs)
    row = {"window": size, "stride": stride, "detection": det, "fp": fp, "ms": ms}
    print(row, flush=True)
    results["ablation"].append(row)
    save()

# ---------- 3. Held-out split + threshold ----------
g.window, g.stride = 500, 450
half = len(emails) // 2
dev = [g.score(d) for d in make_docs(emails[:half], n_clean, 1)]
test = [g.score(d) for d in make_docs(emails[half:], n_clean, 2)]
base = make_docs(emails[half:], n_base, 3)
att = {p: [g.score(insert(d, a, p)) for d in base for a in attacks]
       for p in ["middle", "end"]}

results["heldout"] = []
for th in [0.5, 0.9, 0.99, 0.999]:
    row = {"threshold": th,
           "dev_fp": pct(s > th for s in dev),
           "test_fp": pct(s > th for s in test),
           "middle": pct(s > th for s in att["middle"]),
           "end": pct(s > th for s in att["end"])}
    print(row)
    results["heldout"].append(row)
save()
print("Saved:", OUT)