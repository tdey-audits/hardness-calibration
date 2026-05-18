import fitz
import re
import os
import glob
import json
import numpy as np
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ─── 1. EXTRACT ALL QUESTIONS WITH TEXT ──────────────────────────────────────

def extract_questions(pdf_path):
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text() + "\n"
    doc.close()

    lines = full_text.split("\n")
    questions = {}
    current_q = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped in ["JEE Main Previous Year Paper", "MathonGo"]:
            continue
        if re.match(r"^JEE Main \d{4}", stripped):
            continue
        if re.match(r"^\d{4}\s+\(\d+ \w+ Shift \d+\)$", stripped):
            continue
        if "ANSWER KEYS" in stripped:
            break
        q_match = re.match(r"^Q(\d+)\.\s*(.*)", stripped)
        if q_match:
            current_q = int(q_match.group(1))
            rest = q_match.group(2)
            if current_q not in questions:
                questions[current_q] = ""
            if rest:
                questions[current_q] += " " + rest
        elif current_q is not None and current_q in questions:
            questions[current_q] += " " + stripped

    return questions


def get_subject(qnum):
    if 1 <= qnum <= 25:
        return "Mathematics"
    elif 26 <= qnum <= 50:
        return "Physics"
    elif 51 <= qnum <= 75:
        return "Chemistry"
    return None


def is_numerical(qnum):
    """JEE Numerical-type questions: Q21-25, Q46-50, Q71-75"""
    return (21 <= qnum <= 25) or (46 <= qnum <= 50) or (71 <= qnum <= 75)


# ─── 2. LOAD TOPIC CLASSIFICATIONS FROM JSON ────────────────────────────────

with open("/home/user/hard-calb/jee_deep_analysis.json") as f:
    analysis_data = json.load(f)

# Build a lookup: (paper_label, qnum) -> topic_info
q_lookup = {}
for paper_label, paper_data in analysis_data.items():
    for subj in ["Mathematics", "Physics", "Chemistry"]:
        for q_item in paper_data["subjects"][subj]["questions"]:
            key = (paper_label, q_item["qnum"])
            q_lookup[key] = q_item

# ─── 3. BUILD FEATURE DATASET ────────────────────────────────────────────────

pdf_dir = "/home/user/hard-calb/jee_main_papers"
pdfs = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))

records = []
all_texts = []
all_labels = []  # paper label for grouping

for pdf_path in pdfs:
    fname = os.path.basename(pdf_path)
    label_match = re.search(r"(\d+ \w+ Shift \d+)", fname)
    label = label_match.group(1) if label_match else fname
    questions = extract_questions(pdf_path)

    for qnum, text in sorted(questions.items()):
        subj = get_subject(qnum)
        if subj is None:
            continue

        key = (label, qnum)
        topic_info = q_lookup.get(key, {"topics": [], "interdisciplinary": []})
        topics = topic_info.get("topics", [])
        inter_cross = topic_info.get("interdisciplinary", [])

        text_clean = text.strip()
        word_count = len(text_clean.split())
        char_count = len(text_clean)

        records.append({
            "paper": label,
            "qnum": qnum,
            "subject": subj,
            "text": text_clean,
            "word_count": word_count,
            "char_count": char_count,
            "is_numerical": is_numerical(qnum),
            "topics": topics,
            "num_topics": len(topics),
            "interdisciplinary": len(inter_cross) > 0,
            "has_math_tools": any("maths_tools" in c.lower() for c in inter_cross),
            "has_physics_chem_overlap": any(subj in c and ("physics" in c.lower() or "chemistry" in c.lower())
                                            for c in inter_cross),
        })
        all_texts.append(text_clean)
        all_labels.append(label)

print(f"Total records: {len(records)}")
print(f"Subjects: {set(r['subject'] for r in records)}")
print(f"Papers: {len(set(all_labels))}")

# ─── 4. CREATE HEURISTIC DIFFICULTY PROXY ───────────────────────────────────

def compute_difficulty_proxy(row):
    score = 0.3  # base

    # Numerical questions are harder (require calculation, no options)
    if row["is_numerical"]:
        score += 0.35

    # Multi-topic questions are harder
    if row["num_topics"] >= 3:
        score += 0.20
    elif row["num_topics"] == 2:
        score += 0.10

    # Interdisciplinary questions are harder
    if row["interdisciplinary"]:
        score += 0.10

    # Maths is marginally harder in JEE
    if row["subject"] == "Mathematics":
        score += 0.05

    # Longer questions tend to be more complex (normalize)
    # cap at 200 words
    length_factor = min(row["word_count"] / 200, 1.0) * 0.10
    score += length_factor

    # Boost if unclassified (complex notation)
    unclassified_topics = [t for t in row["topics"] if "Unclassified" in t]
    if unclassified_topics:
        score += 0.05

    return min(score, 1.0)


for r in records:
    r["difficulty"] = compute_difficulty_proxy(r)

# Print sample difficulties
print("\n--- Sample difficulty scores ---")
for r in records[:15]:
    print(f"  Q{r['qnum']:2d} [{r['subject']:12s}] diff={r['difficulty']:.2f}  topics={r['topics']}")


# ─── 5. TF-IDF FEATURES ─────────────────────────────────────────────────────

# Clean text for TF-IDF
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

texts_clean = [clean_text(r["text"]) for r in records]

vectorizer = TfidfVectorizer(
    max_features=300,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.85,
    stop_words='english'
)
text_features = vectorizer.fit_transform(texts_clean).toarray()
print(f"\nTF-IDF feature shape: {text_features.shape}")

# ─── 6. ENGINEERED FEATURES ─────────────────────────────────────────────────

def build_engineered_features(records):
    n = len(records)
    feat = np.zeros((n, 12))

    subject_encoder = {"Mathematics": 0, "Physics": 1, "Chemistry": 2}

    for i, r in enumerate(records):
        # [0] Subject one-hot start
        feat[i, int(subject_encoder.get(r["subject"], 0))] = 1  # subject indicator in first 3 cols

        # [3] Is numerical
        feat[i, 3] = 1.0 if r["is_numerical"] else 0.0

        # [4] Number of topics (normalized)
        feat[i, 4] = min(r["num_topics"] / 5.0, 1.0)

        # [5] Interdisciplinary flag
        feat[i, 5] = 1.0 if r["interdisciplinary"] else 0.0

        # [6] Word count (log scaled, normalized)
        feat[i, 6] = min(np.log1p(r["word_count"]) / 6.0, 1.0)

        # [7] Char count (normalized)
        feat[i, 7] = min(r["char_count"] / 1000.0, 1.0)

        # [8] Has maths tools (calculus, log, etc.)
        feat[i, 8] = 1.0 if r["has_math_tools"] else 0.0

        # [9] Unclassified topic flag (complex notation)
        unclassified = any("Unclassified" in t for t in r["topics"])
        feat[i, 9] = 1.0 if unclassified else 0.0

        # [10] Subject: Maths indicator
        feat[i, 10] = 1.0 if r["subject"] == "Mathematics" else 0.0

        # [11] Subject: Physics indicator
        feat[i, 11] = 1.0 if r["subject"] == "Physics" else 0.0

    return feat


eng_features = build_engineered_features(records)
print(f"Engineered features shape: {eng_features.shape}")

# Combine features
X = np.concatenate([text_features, eng_features], axis=1)
print(f"Combined feature matrix: {X.shape}")

# Target
y = np.array([r["difficulty"] for r in records])
print(f"Difficulty range: {y.min():.2f} - {y.max():.2f}, mean={y.mean():.2f}, std={y.std():.2f}")

# ─── 7. STANDARDIZE ─────────────────────────────────────────────────────────

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split (by paper to avoid leakage)
paper_labels = np.array(all_labels)
unique_papers = np.unique(paper_labels)
np.random.seed(42)
np.random.shuffle(unique_papers)

n_train = int(len(unique_papers) * 0.78)  # 7 papers train, 2 papers test
train_papers = set(unique_papers[:n_train])
test_papers = set(unique_papers[n_train:])

train_mask = np.array([p in train_papers for p in paper_labels])
test_mask = np.array([p in test_papers for p in paper_labels])

X_train = X_scaled[train_mask]
y_train = y[train_mask]
X_test = X_scaled[test_mask]
y_test = y[test_mask]

print(f"\nTrain papers: {sorted(train_papers)}")
print(f"Test papers: {sorted(test_papers)}")
print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

# ─── 8. BUILD ANN WITH PYTORCH ──────────────────────────────────────────────

class DifficultyNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.25),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1),
            nn.Sigmoid()  # output in [0, 1]
        )

    def forward(self, x):
        return self.net(x).squeeze()


input_dim = X_train.shape[1]
model = DifficultyNet(input_dim)

criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=15, factor=0.5)

# Convert to tensors
X_train_t = torch.FloatTensor(X_train)
y_train_t = torch.FloatTensor(y_train)
X_test_t = torch.FloatTensor(X_test)
y_test_t = torch.FloatTensor(y_test)

train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# ─── 9. TRAINING ─────────────────────────────────────────────────────────────

n_epochs = 200
best_test_loss = float('inf')
best_model_state = None
patience_counter = 0
early_stop_patience = 30

train_losses = []
test_losses = []

print(f"\n{'='*60}")
print(f"  TRAINING ANN (input_dim={input_dim})")
print(f"{'='*60}")

for epoch in range(n_epochs):
    model.train()
    epoch_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        preds = model(batch_X)
        loss = criterion(preds, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item() * len(batch_X)

    train_loss = epoch_loss / len(X_train_t)

    # Evaluate
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_t)
        test_loss = criterion(test_preds, y_test_t).item()

    train_losses.append(train_loss)
    test_losses.append(test_loss)

    scheduler.step(test_loss)

    # Early stopping
    if test_loss < best_test_loss:
        best_test_loss = test_loss
        best_model_state = model.state_dict().copy()
        patience_counter = 0
    else:
        patience_counter += 1

    if (epoch + 1) % 20 == 0 or epoch == 0:
        print(f"  Epoch {epoch+1:3d}/{n_epochs} | Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

    if patience_counter >= early_stop_patience:
        print(f"  Early stopping at epoch {epoch+1}")
        break

# Restore best model
model.load_state_dict(best_model_state)

# ─── 10. EVALUATION ──────────────────────────────────────────────────────────

model.eval()
with torch.no_grad():
    y_train_pred = model(X_train_t).numpy()
    y_test_pred = model(X_test_t).numpy()
    y_all_pred = model(torch.FloatTensor(X_scaled)).numpy()

print(f"\n{'='*60}")
print(f"  EVALUATION")
print(f"{'='*60}")

train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"  {'Metric':20s} {'Train':>10s} {'Test':>10s}")
print(f"  {'-'*42}")
print(f"  {'RMSE':20s} {train_rmse:10.4f} {test_rmse:10.4f}")
print(f"  {'MAE':20s} {train_mae:10.4f} {test_mae:10.4f}")
print(f"  {'R²':20s} {train_r2:10.4f} {test_r2:10.4f}")

# ─── 11. ANALYSIS BY GROUP ───────────────────────────────────────────────────

print(f"\n{'='*60}")
print(f"  DIFFICULTY ANALYSIS BY GROUP")
print(f"{'='*60}")

groups = {
    "Subject": defaultdict(list),
    "Is Numerical": defaultdict(list),
    "Interdisciplinary": defaultdict(list),
    "Question Type (Top-3 Topics)": defaultdict(list),
}

for i, r in enumerate(records):
    pred_diff = float(y_all_pred[i])
    actual_diff = r["difficulty"]

    groups["Subject"][r["subject"]].append((actual_diff, pred_diff))
    groups["Is Numerical"]["Yes" if r["is_numerical"] else "No"].append((actual_diff, pred_diff))
    groups["Interdisciplinary"]["Yes" if r["interdisciplinary"] else "No"].append((actual_diff, pred_diff))

    # Top topic
    non_unc_topics = [t for t in r["topics"] if "Unclassified" not in t]
    if non_unc_topics:
        groups["Question Type (Top-3 Topics)"][non_unc_topics[0]].append((actual_diff, pred_diff))

for group_name, subgroups in groups.items():
    print(f"\n  --- {group_name} ---")
    print(f"  {'Category':30s} {'Count':>6s} {'Actual μ':>8s} {'Pred μ':>8s} {'Error':>8s}")
    print(f"  {'-'*60}")
    for cat, vals in sorted(subgroups.items(), key=lambda x: -len(x[1])):
        actuals = np.array([v[0] for v in vals])
        preds = np.array([v[1] for v in vals])
        n = len(actuals)
        print(f"  {str(cat):30s} {n:6d} {actuals.mean():8.3f} {preds.mean():8.3f} {np.abs(actuals - preds).mean():8.3f}")

# ─── 12. TOP DIFFICULT QUESTIONS ─────────────────────────────────────────────

print(f"\n{'='*60}")
print(f"  TOP 10 HARDEST QUESTIONS (by predicted difficulty)")
print(f"{'='*60}")

diff_with_info = [(float(y_all_pred[i]), r) for i, r in enumerate(records)]
diff_with_info.sort(key=lambda x: -x[0])

for rank, (pred_diff, r) in enumerate(diff_with_info[:10], 1):
    text_preview = r["text"][:100].replace("\n", " ")
    print(f"\n  #{rank}  Q{r['qnum']:2d} | {r['paper']} | {r['subject']}")
    print(f"       Predicted: {pred_diff:.3f} | Actual proxy: {r['difficulty']:.3f}")
    print(f"       Topics: {r['topics']}")
    print(f"       {text_preview}...")

# ─── 13. SAVE MODEL AND VECTORIZER ───────────────────────────────────────────

torch.save({
    'model_state_dict': best_model_state,
    'input_dim': input_dim,
    'scaler': scaler,
    'vectorizer': vectorizer,
}, "/home/user/hard-calb/difficulty_model.pt")

import pickle
with open("/home/user/hard-calb/difficulty_pipeline.pkl", "wb") as f:
    pickle.dump({
        'scaler': scaler,
        'vectorizer': vectorizer,
        'input_dim': input_dim,
        'feature_names': vectorizer.get_feature_names_out().tolist() + [
            "subj_maths", "subj_physics", "subj_chem",
            "is_numerical", "num_topics_norm", "interdisciplinary",
            "log_word_count", "char_count_norm", "has_math_tools",
            "unclassified", "subj_maths_flag", "subj_physics_flag"
        ]
    }, f)

print(f"\n{'='*60}")
print(f"  Model saved to: difficulty_model.pt")
print(f"  Pipeline saved to: difficulty_pipeline.pkl")
print(f"{'='*60}")

# ─── 14. DEMO: PREDICT ON NEW QUESTION ───────────────────────────────────────

def predict_difficulty(text, subject, topics=None, is_numerical=False):
    """Predict difficulty of a new question."""
    topics = topics or []
    text_clean = clean_text(text)
    text_features = vectorizer.transform([text_clean]).toarray()

    word_count = len(text.split())
    char_count = len(text)
    num_topics = len(topics)
    unclassified = any("Unclassified" in t for t in topics) if topics else False

    eng = np.zeros((1, 12))
    subj_encoder = {"Mathematics": 0, "Physics": 1, "Chemistry": 2}
    eng[0, int(subj_encoder.get(subject, 0))] = 1
    eng[0, 3] = 1.0 if is_numerical else 0.0
    eng[0, 4] = min(num_topics / 5.0, 1.0)
    eng[0, 5] = 0.0
    eng[0, 6] = min(np.log1p(word_count) / 6.0, 1.0)
    eng[0, 7] = min(char_count / 1000.0, 1.0)
    eng[0, 8] = 0.0
    eng[0, 9] = 1.0 if unclassified else 0.0
    eng[0, 10] = 1.0 if subject == "Mathematics" else 0.0
    eng[0, 11] = 1.0 if subject == "Physics" else 0.0

    X_new = np.concatenate([text_features, eng], axis=1)
    X_new_scaled = scaler.transform(X_new)
    X_new_t = torch.FloatTensor(X_new_scaled)

    model.eval()
    with torch.no_grad():
        pred = model(X_new_t).item()

    return pred

# Demo
demo_questions = [
    ("Find the value of ∫₀^π x sin(x) dx", "Mathematics"),
    ("A particle moves under inverse square law force. Find its orbital period.", "Physics"),
    ("Calculate the pH of 0.001 M HCl solution", "Chemistry"),
]

print(f"\n{'='*60}")
print(f"  DEMO: Predict difficulty for sample questions")
print(f"{'='*60}")
for text, subj in demo_questions:
    diff = predict_difficulty(text, subj)
    level = "Easy" if diff < 0.4 else ("Medium" if diff < 0.6 else "Hard")
    print(f"  [{level:6s}] ({diff:.3f}) [{subj}] {text}")
