import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

with open("/home/user/hard-calb/jee_deep_analysis.json") as f:
    data = json.load(f)

# ─── Aggregate data ───────────────────────────────────────────────────────

topic_counts = {"Mathematics": {}, "Physics": {}, "Chemistry": {}}
inter_counts = {"Mathematics": {}, "Physics": {}, "Chemistry": {}}
total_q = {"Mathematics": 0, "Physics": 0, "Chemistry": 0}

for label, paper in data.items():
    for subj in ["Mathematics", "Physics", "Chemistry"]:
        s = paper["subjects"][subj]
        total_q[subj] += s["count"]
        for topic, count in s["topic_breakdown"].items():
            topic_counts[subj][topic] = topic_counts[subj].get(topic, 0) + count
        for cross, count in s["interdisciplinary"].items():
            inter_counts[subj][cross] = inter_counts[subj].get(cross, 0) + count

# ─── Colors ───────────────────────────────────────────────────────────────

COLORS = {
    "Mathematics": "#4C72B0",
    "Physics": "#DD8452",
    "Chemistry": "#55A868"
}

# ─── 1. Topic distribution bar chart ──────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for idx, subj in enumerate(["Mathematics", "Physics", "Chemistry"]):
    ax = axes[idx]
    topics = sorted(topic_counts[subj].items(), key=lambda x: -x[1])
    labels = [t[0].replace('Unclassified', '?') for t in topics]
    values = [t[1] for t in topics]
    total = total_q[subj]

    bars = ax.barh(range(len(labels)), values, color=COLORS[subj], alpha=0.8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Questions (out of {})".format(total), fontsize=10)
    ax.set_title(f"{subj}", fontsize=14, fontweight='bold', color=COLORS[subj])

    for i, (v, bar) in enumerate(zip(values, bars)):
        pct = v / total * 100
        ax.text(v + 0.5, bar.get_y() + bar.get_height()/2,
                f"{v} ({pct:.0f}%)", va='center', fontsize=8)

    ax.set_xlim(0, max(values) * 1.25)

paper_labels_sorted = sorted(data.keys())
plt.suptitle(f"JEE Main ({', '.join(sorted(set(l.split()[0] for l in paper_labels_sorted)))}) — Topic Distribution Across {len(data)} Papers",
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("/home/user/hard-calb/topic_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: topic_distribution.png")

# ─── 2. Per-paper topic breakdown heatmap ───────────────────────────────

for subj in ["Mathematics", "Physics", "Chemistry"]:
    papers = sorted(data.keys())
    all_topics = sorted(topic_counts[subj].keys())

    matrix = np.zeros((len(papers), len(all_topics)))
    for i, label in enumerate(papers):
        tb = data[label]["subjects"][subj]["topic_breakdown"]
        for j, topic in enumerate(all_topics):
            matrix[i, j] = tb.get(topic, 0)

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')

    ax.set_xticks(range(len(all_topics)))
    ax.set_xticklabels([t[:12] + '..' if len(t) > 12 else t for t in all_topics],
                       rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(papers)))
    ax.set_yticklabels(papers, fontsize=7)
    ax.set_title(f"{subj} — Topics per Paper", fontsize=14, fontweight='bold')

    for i in range(len(papers)):
        for j in range(len(all_topics)):
            val = int(matrix[i, j])
            if val > 0:
                color = 'white' if matrix[i, j] > matrix.max() / 2 else 'black'
                ax.text(j, i, str(val), ha='center', va='center',
                        fontsize=7, color=color, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f"/home/user/hard-calb/{subj.lower()}_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {subj.lower()}_heatmap.png")

# ─── 3. Interdisciplinary pie charts ─────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for idx, subj in enumerate(["Mathematics", "Physics", "Chemistry"]):
    ax = axes[idx]
    items = sorted(inter_counts[subj].items(), key=lambda x: -x[1])
    if not items:
        ax.set_title(f"{subj}\n(No interdisciplinary)", fontsize=12)
        continue

    labels = [it[0].replace('_', '\n') for it in items]
    values = [it[1] for it in items]
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))

    wedges, texts, autotexts = ax.pie(
        values, labels=None, autopct='%1.0f%%',
        colors=colors, startangle=90, pctdistance=0.75
    )
    for at in autotexts:
        at.set_fontsize(7)

    ax.set_title(f"{subj}", fontsize=14, fontweight='bold', color=COLORS[subj])
    ax.legend(wedges, [f"{l} ({v})" for l, v in zip(
        [it[0].replace('_', ' ') for it in items], values
    )], loc='center left', bbox_to_anchor=(1, 0.5), fontsize=7)

plt.suptitle("Interdisciplinary Patterns by Subject",
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("/home/user/hard-calb/interdisciplinary_pie.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: interdisciplinary_pie.png")

# ─── 4. Paper composition (subject balance) ──────────────────────────────

labels = sorted(data.keys())
maths_counts = [data[l]["subjects"]["Mathematics"]["count"] for l in labels]
physics_counts = [data[l]["subjects"]["Physics"]["count"] for l in labels]
chem_counts = [data[l]["subjects"]["Chemistry"]["count"] for l in labels]

fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(labels))
width = 0.25

ax.bar(x - width, maths_counts, width, label='Mathematics', color=COLORS["Mathematics"])
ax.bar(x, physics_counts, width, label='Physics', color=COLORS["Physics"])
ax.bar(x + width, chem_counts, width, label='Chemistry', color=COLORS["Chemistry"])

ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
ax.set_ylabel("Questions")
ax.set_title("Per-Paper Subject Composition", fontsize=14, fontweight='bold')
ax.legend()
ax.set_ylim(0, 30)

for i in range(len(labels)):
    ax.text(i - width, maths_counts[i] + 0.3, str(maths_counts[i]), ha='center', fontsize=7)
    ax.text(i, physics_counts[i] + 0.3, str(physics_counts[i]), ha='center', fontsize=7)
    ax.text(i + width, chem_counts[i] + 0.3, str(chem_counts[i]), ha='center', fontsize=7)

plt.tight_layout()
plt.savefig("/home/user/hard-calb/paper_composition.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: paper_composition.png")

print("\nAll visualizations generated!")
