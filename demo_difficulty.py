import torch
import pickle
import numpy as np
import re, json

# Load analysis data
with open("/home/user/hard-calb/jee_deep_analysis.json") as f:
    analysis = json.load(f)

with open("/home/user/hard-calb/difficulty_pipeline.pkl", "rb") as f:
    pipeline = pickle.load(f)

vectorizer = pipeline["vectorizer"]
scaler = pipeline["scaler"]
feature_names = pipeline["feature_names"]

# Build model
class DifficultyNet(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 128), torch.nn.ReLU(), torch.nn.BatchNorm1d(128), torch.nn.Dropout(0.25),
            torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.BatchNorm1d(64), torch.nn.Dropout(0.2),
            torch.nn.Linear(64, 32), torch.nn.ReLU(),
            torch.nn.Linear(32, 16), torch.nn.ReLU(),
            torch.nn.Linear(16, 1), torch.nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x).squeeze()

model_data = torch.load("/home/user/hard-calb/difficulty_model.pt", map_location="cpu", weights_only=False)
model = DifficultyNet(model_data["input_dim"])
model.load_state_dict(model_data["model_state_dict"])
model.eval()

SUBJ_ENC = {"Mathematics": 0, "Physics": 1, "Chemistry": 2}


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def predict(text, subject, topics=None, is_numerical=False):
    if topics is None:
        topics = []
    text_clean = clean_text(text)
    tfidf = vectorizer.transform([text_clean]).toarray()
    wc, cc = len(text.split()), len(text)
    nt = len(topics)
    unc = any("Unclassified" in t for t in topics)
    eng = np.zeros((1, 12))
    eng[0, int(SUBJ_ENC.get(subject, 0))] = 1
    eng[0, 3] = float(is_numerical)
    eng[0, 4] = min(nt / 5.0, 1.0)
    eng[0, 6] = min(np.log1p(wc) / 6.0, 1.0)
    eng[0, 7] = min(cc / 1000.0, 1.0)
    eng[0, 9] = float(unc)
    eng[0, 10] = float(subject == "Mathematics")
    eng[0, 11] = float(subject == "Physics")

    X = np.concatenate([tfidf, eng], axis=1)
    Xs = scaler.transform(X)
    with torch.no_grad():
        return model(torch.FloatTensor(Xs)).item()


def label(d):
    return "Easy" if d < 0.40 else ("Medium" if d < 0.55 else ("Hard" if d < 0.70 else "Very Hard"))


# ─── CALIBRATION TABLE ────────────────────────────────────────────────────────

print("=" * 75)
print("  JEE MAIN DIFFICULTY CALIBRATION ENGINE")
print("=" * 75)

# Compute stats from analysis data
import glob, os, fitz
from collections import defaultdict

all_diffs = []
d_by_subj = defaultdict(list)
d_by_topic = defaultdict(list)
d_by_type = defaultdict(list)

for paper_label, paper_data in analysis.items():
    for subj in ["Mathematics", "Physics", "Chemistry"]:
        for q in paper_data["subjects"][subj]["questions"]:
            # Rough diff proxy (mirrors heuristic in engine)
            is_num = (1 <= q["qnum"] <= 25 and 21 <= q["qnum"] <= 25) or \
                     (26 <= q["qnum"] <= 50 and 46 <= q["qnum"] <= 50) or \
                     (51 <= q["qnum"] <= 75 and 71 <= q["qnum"] <= 75)
            if isinstance(q["qnum"], int):
                is_num = (21 <= q["qnum"] <= 25) or (46 <= q["qnum"] <= 50) or (71 <= q["qnum"] <= 75)
            nt = len(q.get("topics", []))
            inter = len(q.get("interdisciplinary", [])) > 0
            unc = any("Unclassified" in t for t in q.get("topics", []))
            diff = 0.3 + (0.35 if is_num else 0) + (0.20 if nt >= 3 else 0.10 if nt == 2 else 0) + \
                   (0.10 if inter else 0) + (0.05 if subj == "Mathematics" else 0) + (0.05 if unc else 0)
            diff = min(diff, 1.0)
            all_diffs.append(diff)
            d_by_subj[subj].append(diff)
            d_by_type["Numerical" if is_num else "MCQ"].append(diff)
            for t in q.get("topics", []):
                if "Unclassified" not in t:
                    d_by_topic[t].append(diff)

all_diffs = np.array(all_diffs)

print(f"\n  📊 CALIBRATION SCALE (percentile-based)")
p10, p25, p50, p75, p90 = np.percentile(all_diffs, [10, 25, 50, 75, 90])
print(f"  {'▁ Easy':>8s}   {'▂':>8s}   {'▃ Medium':>10s}   {'▄':>8s}   {'▅ Hard':>8s}")
print(f"  {p10:.3f}       {p25:.3f}       {p50:.3f}       {p75:.3f}       {p90:.3f}")
print(f"  ─────────────────────────────────────────────────────────")

print(f"\n  📊 BY QUESTION TYPE:")
for qt in ["MCQ", "Numerical"]:
    v = np.array(d_by_type[qt])
    print(f"    {qt:12s}: μ={v.mean():.3f} σ={v.std():.3f} range=[{v.min():.3f}, {v.max():.3f}]  (n={len(v)})")

print(f"\n  📊 BY SUBJECT:")
for subj in ["Mathematics", "Physics", "Chemistry"]:
    v = np.array(d_by_subj[subj])
    print(f"    {subj:12s}: μ={v.mean():.3f} σ={v.std():.3f} range=[{v.min():.3f}, {v.max():.3f}]")

print(f"\n  📊 TOPIC DIFFICULTY RANKING:")
topic_rank = sorted([(t, np.mean(v), len(v)) for t, v in d_by_topic.items() if len(v) >= 5], key=lambda x: -x[1])
for rank, (t, m, n) in enumerate(topic_rank, 1):
    bar = "█" * int(m * 20)
    print(f"    {rank:2d}. {t:30s} {m:.3f} {bar} ({n})")

# ─── DEMO ────────────────────────────────────────────────────────────────────

print(f"\n{'='*75}")
print("  🧪 DEMO PREDICTIONS")
print(f"{'='*75}")

demo_qs = [
    ("If the sum of first 10 terms of an AP is 120 and the sum of first 20 terms is 440, find sum of first 30 terms.", "Mathematics"),
    ("A particle is projected at 60° with 20 m/s. Find radius of curvature at the highest point.", "Physics"),
    ("A coil of 100 turns, area 0.05 m², in B = 0.2 T reduced to zero in 0.1 s. Find induced emf.", "Physics"),
    ("pH of mixture of 50 mL 0.1 M HCl + 50 mL 0.2 M NaOH.", "Chemistry"),
    ("First order reaction, k = 2.0e-3 s⁻¹. Time for 90% completion?", "Chemistry"),
    ("Solve: dy/dx + y tan x = sin 2x, y(0) = 1", "Mathematics"),
    ("Sphere mass M radius R rolls without slipping down incline θ. Find min μ for pure rolling.", "Physics"),
    ("Compound C₆H₁₂O₆ gives positive Fehling's test. On HIO₄ gives HCHO + HCOOH. Identify.", "Chemistry"),
    ("Ways to arrange MATHEMATICS with no two vowels together.", "Mathematics"),
    ("Capacitor A, d with K(x) = 1 + x/d, connected to V volts. Find charge.", "Physics"),
]

for i, (txt, subj) in enumerate(demo_qs, 1):
    d = predict(txt, subj)
    l = label(d)
    print(f"\n  #{i} [{l:10s}] ({d:.3f}) | {subj}")
    print(f"     {txt[:110]}...")

print(f"\n{'='*75}")
print("  Files:")
print("    difficulty_engine.py  — Full training pipeline")
print("    difficulty_model.pt   — Trained ANN weights")
print("    difficulty_pipeline.pkl — Vectorizer + scaler")
print("    demo_difficulty.py    — This demo script")
print(f"{'='*75}")
