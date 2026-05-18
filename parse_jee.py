import fitz

doc = fitz.open("/home/user/hard-calb/JEE Main 2025 (22 Jan Shift 1) Previous Year Paper with Answer Keys - MathonGo.pdf")
full_text = ""
for page in doc:
    full_text += page.get_text() + "\n"

doc.close()

lines = full_text.split("\n")

# Identify subject boundaries from content markers
# Known structure: Q1-Q20 = Mathematics MCQs, Q21-Q25 = Mathematics Numericals
# Q26-Q50 = Physics, Q51-Q75 = Chemistry

sections = {
    "Mathematics": [],
    "Physics": [],
    "Chemistry": [],
    "Answer Keys": [],
    "Header/Footer": []
}

current_section = "Header/Footer"
answer_keys_started = False

for line in lines:
    stripped = line.strip()

    # Skip empty lines and header/footer noise
    if not stripped:
        continue

    # Detect answer keys page
    if "ANSWER KEYS" in stripped:
        answer_keys_started = True
        current_section = "Answer Keys"
        continue

    if answer_keys_started:
        sections["Answer Keys"].append(stripped)
        continue

    # Detect subject transitions by question number patterns and content
    # Q51+ is Chemistry, Q26-Q50 is Physics, Q1-Q25 is Mathematics
    import re
    q_match = re.match(r"^Q(\d+)\.", stripped)

    if q_match:
        qnum = int(q_match.group(1))
        if 51 <= qnum <= 75:
            current_section = "Chemistry"
        elif 26 <= qnum <= 50:
            current_section = "Physics"
        elif 1 <= qnum <= 25:
            current_section = "Mathematics"

    sections[current_section].append(stripped)

# Remove header/footer noise from each section
for subject in ["Mathematics", "Physics", "Chemistry"]:
    cleaned = []
    for line in sections[subject]:
        # Remove page headers like "2025 (22 Jan Shift 1)", "JEE Main 2025 January", "JEE Main Previous Year Paper", "MathonGo"
        if line in ["2025 (22 Jan Shift 1)", "JEE Main 2025 January", "JEE Main Previous Year Paper", "MathonGo"]:
            continue
        if re.match(r"^\d+/\d+$", line):
            continue
        cleaned.append(line)
    sections[subject] = cleaned

# Print results
for subject in ["Mathematics", "Physics", "Chemistry"]:
    print(f"\n{'='*80}")
    print(f"  {subject.upper()} ({len(sections[subject])} lines)")
    print(f"{'='*80}\n")
    for line in sections[subject]:
        print(line)

print(f"\n{'='*80}")
print(f"  ANSWER KEYS")
print(f"{'='*80}\n")
for line in sections["Answer Keys"]:
    print(line)
