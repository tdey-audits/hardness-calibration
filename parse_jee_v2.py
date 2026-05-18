import fitz
import re
import json

doc = fitz.open("/home/user/hard-calb/JEE Main 2025 (22 Jan Shift 1) Previous Year Paper with Answer Keys - MathonGo.pdf")
full_text = ""
for page in doc:
    full_text += page.get_text() + "\n"
doc.close()

lines = full_text.split("\n")

# Classify each question into subject based on question number
sections = {"Mathematics": [], "Physics": [], "Chemistry": []}

current_subject = None

# Define question ranges for each subject
def get_subject(qnum):
    if 1 <= qnum <= 25:
        return "Mathematics"
    elif 26 <= qnum <= 50:
        return "Physics"
    elif 51 <= qnum <= 75:
        return "Chemistry"
    return None

for line in lines:
    stripped = line.strip()
    if not stripped:
        continue

    # Detect question numbers
    q_match = re.match(r"^Q(\d+)\.", stripped)
    if q_match:
        subj = get_subject(int(q_match.group(1)))
        if subj:
            current_subject = subj

    # Skip headers/footers
    if stripped in ["2025 (22 Jan Shift 1)", "JEE Main 2025 January",
                    "JEE Main Previous Year Paper", "MathonGo"]:
        continue
    if "ANSWER KEYS" in stripped:
        break

    if current_subject:
        sections[current_subject].append(stripped)

# Parse answer keys
answer_keys = {}
for line in lines:
    stripped = line.strip()
    q_match = re.match(r"^(\d+)\.\s*\((\d+)\)", stripped)
    if q_match:
        qnum = int(q_match.group(1))
        answer = int(q_match.group(2))
        answer_keys[qnum] = answer

# Group each subject into question blocks
def group_questions(lines):
    questions = []
    current_q = None
    current_lines = []

    for line in lines:
        q_match = re.match(r"^(Q\d+\.)", line)
        if q_match:
            if current_q:
                questions.append({"id": current_q, "text": "\n".join(current_lines)})
            current_q = q_match.group(1)
            current_lines = [line]
        elif current_q:
            current_lines.append(line)

    if current_q:
        questions.append({"id": current_q, "text": "\n".join(current_lines)})

    return questions

def extract_qnum(q_id):
    m = re.search(r"(\d+)", q_id)
    return int(m.group(1)) if m else 0

result = {}
for subject, lines in sections.items():
    result[subject] = group_questions(lines)

# Print summary
print(f"{'='*70}")
print(f"  JEE Main 2025 (22 Jan Shift 1) - Subject-wise Question Paper")
print(f"{'='*70}")

for subject, questions in result.items():
    print(f"\n{'─'*70}")
    print(f"  {subject.upper()} ({len(questions)} questions)")
    print(f"{'─'*70}")
    for q in questions[:3]:
        qnum = extract_qnum(q["id"])
        ans = answer_keys.get(qnum, "?")
        preview = q["text"][:120].replace("\n", " ")
        print(f"  {q['id']} [Ans: {ans}] {preview}...")
    if len(questions) > 3:
        print(f"  ... and {len(questions) - 3} more questions")

print(f"\n{'─'*70}")
print(f"  ANSWER KEYS (all 75 questions)")
print(f"{'─'*70}")
for qnum in sorted(answer_keys):
    print(f"  Q{qnum:2d}: ({answer_keys[qnum]})", end="")
    if qnum % 10 == 0:
        print()

# Print question count per subject
print(f"\n\n{'='*70}")
print(f"  SUMMARY")
print(f"{'='*70}")
print(f"  Mathematics: {len(result['Mathematics'])} questions (Q1-Q25)")
print(f"  Physics:     {len(result['Physics'])} questions (Q26-Q50)")
print(f"  Chemistry:   {len(result['Chemistry'])} questions (Q51-Q75)")
print(f"  Total:       {sum(len(v) for v in result.values())} questions")

# Also write JSON output
json_output = {"subject_wise": {}}
for subject, questions in result.items():
    json_output["subject_wise"][subject] = []
    for q in questions:
        qnum = extract_qnum(q["id"])
        json_output["subject_wise"][subject].append({
            "question_number": qnum,
            "text": q["text"],
            "answer": answer_keys.get(qnum)
        })
json_output["answer_keys"] = {str(k): v for k, v in answer_keys.items()}

with open("/home/user/hard-calb/jee_parsed.json", "w") as f:
    json.dump(json_output, f, indent=2)

print(f"\n  JSON output saved to: jee_parsed.json")
