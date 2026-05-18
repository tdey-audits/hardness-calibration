import fitz
import re
import os
import glob
import json
from collections import defaultdict, Counter

# ─── TOPIC KEYWORD MAPS ─────────────────────────────────────────────────────

MATHS_TOPICS = {
    "Algebra": [
        "sequence", "series", "progression", "A.P.", "G.P.", "H.P.", "arithmetic progression",
        "geometric progression", "permutation", "combination", "binomial", "binomial theorem",
        "complex number", "complex", "matrix", "determinant", "set", "relation", "function",
        "one-one", "onto", "bijective", "inverse", "composite", "polynomial", "quadratic",
        "roots", "sum of roots", "product of roots", "inequality", "linear inequality",
        "mathematical induction", "principle of induction", "binomial expansion",
        "imaginary", "modulus", "argument", "conjugate", "De Moivre", "cubic equation",
        "descarte", "remainder theorem", "factor theorem", "partial fraction", "logarithm",
        "exponential", "A.P", "G.P", "H.P"
    ],
    "Calculus": [
        "limit", "derivative", "differentiate", "differentiation", "differential",
        "integration", "integral", "integrate", "area bounded", "area enclosed",
        "volume generated", "definite integral", "indefinite integral",
        "tangent", "normal", "maxima", "minima", "increasing", "decreasing",
        "monotonic", "concave", "convex", "point of inflection", "rolle",
        "mean value theorem", "lagrange", "cauchy", "l'hopital", "l'hospital",
        "improper integral", "beta", "gamma", "reduction formula",
        "differential equation", "order", "degree", "homogeneous", "exact",
        "linear differential", "bernoulli", "integrating factor",
        "rate of change", "approximation", "error", "differentials",
        "curve sketching", "asymptote", "curvature"
    ],
    "Trigonometry": [
        "sin", "cos", "tan", "cosec", "sec", "cot", "sine", "cosine", "tangent",
        "trigonometric", "trigonometry", "angle", "radian", "degree measure",
        "inverse trigonometric", "arcsin", "arccos", "arctan", "sin-1", "cos-1", "tan-1",
        "heights and distances", "bearing", "elevation", "depression",
        "solution of triangle", "sine rule", "cosine rule", "projection formula",
        "half-angle", " Napier", "triangle properties",
        "general solution", "principal value", "trigonometric equation",
        "compound angle", "multiple angle", "transformation", "sum to product"
    ],
    "Coordinate Geometry": [
        "circle", "parabola", "ellipse", "hyperbola", "conic", "conic section",
        "straight line", "pair of lines", "angle between lines", "distance between",
        "perpendicular distance", "foot of perpendicular", "image of point",
        "locus", "shift of origin", "rotation of axes",
        "focus", "directrix", "eccentricity", "latus rectum", "focal chord",
        "centre", "radius", "diameter", "chord", "tangent", "normal", "polar",
        "auxiliary circle", "director circle", "asymptotes", "rectangular hyperbola",
        "parametric", "slope", "intercept", "section formula", "centroid",
        "incentre", "orthocentre", "circumcentre"
    ],
    "Vectors & 3D": [
        "vector", "scalar", "dot product", "cross product", "scalar triple product",
        "vector triple product", "position vector", "unit vector", "direction",
        "direction cosines", "direction ratios", "angle between vectors",
        "projection", "area of parallelogram", "area of triangle",
        "line in space", "plane", "distance from plane", "angle between planes",
        "angle between line and plane", "skew lines", "shortest distance",
        "coplanar", "collinear", "section formula", "ratio in which",
        "three-dimensional", "3D", "3 d"
    ],
    "Statistics & Probability": [
        "probability", "mean", "variance", "standard deviation", "median", "mode",
        "quartile", "percentile", "range", "mean deviation",
        "correlation", "regression", "random variable", "expectation",
        "binomial distribution", "normal distribution", "poisson",
        "conditional probability", "bayes", "total probability",
        "independent event", "mutually exclusive", "exhaustive",
        "permutation", "arrangement", "selection", "combination",
        "die", "dice", "card", "coin", "ball", "bag",
        "frequency", "cumulative", "ogive", "histogram", "bar graph",
        "statistics", "data"
    ],
    "Number Theory": [
        "prime", "composite", "integer", "natural number", "whole number",
        "divisible", "divisor", "factor", "multiple", "gcd", "hcf", "lcm",
        "modular arithmetic", "congruence", "modulo", "remainder",
        "digit", "unit digit", "last digit", "sum of digits",
        "rational", "irrational", "real number", "fraction",
        "base", "binary", "octal", "hexadecimal"
    ]
}

PHYSICS_TOPICS = {
    "Mechanics": [
        "force", "newton", "friction", "incline", "pulley", "tension",
        "work", "energy", "power", "conservation of energy", "conservation of momentum",
        "collision", "elastic collision", "inelastic collision", "coefficient of restitution",
        "linear momentum", "impulse", "centre of mass", "center of mass", "COM",
        "circular motion", "centripetal", "centrifugal", "banking", "bending",
        "torque", "moment of force", "moment of inertia", "rotational",
        "angular momentum", "angular velocity", "angular acceleration",
        "rigid body", "rolling", "gyroscope",
        "SHM", "simple harmonic", "oscillation", "pendulum", "spring",
        "time period", "amplitude", "phase", "simple pendulum", "spring constant",
        "projectile", "trajectory", "range", "time of flight", "maximum height",
        "relative velocity", "river", "boat",
        "kinematics", "equation of motion",
        "ball", "block", "bob", "mass suspended", "velocity v", "initial speed",
        "displacement", "inelastic collision", "coefficient of restitution",
        "conservation of momentum", "conservation of energy",
        "centre of mass", "center of mass", "moment of inertia",
        "rolling", "torque", "angular momentum", "angular velocity"
    ],
    "Thermodynamics": [
        "thermodynamic", "heat", "temperature", "internal energy", "enthalpy",
        "entropy", "gibbs", "helmholtz", "carnot", "heat engine", "refrigerator",
        "coefficient of performance", "efficiency",
        "isothermal", "adiabatic", "isobaric", "isochoric", "cyclic process",
        "first law", "second law", "third law", "zeroth law",
        "specific heat", "latent heat", "calorimetry", "thermal expansion",
        "kinetic theory", "ideal gas", "van der waals", "rms speed",
        "mean free path", "degree of freedom", "maxwell", "boltzmann",
        "gas law", "boyle", "charles", "avogadro", "gay lussac",
        "work done", "p-v diagram", "pv diagram"
    ],
    "Electrostatics": [
        "charge", "coulomb", "electric field", "electric potential", "potential difference",
        "capacitor", "capacitance", "dielectric", "capacitance",
        "dipole", "electric dipole", "gauss law", "gauss theorem",
        "equipotential", "conducting sphere", "charged shell",
        "energy stored", "charge distribution",
        "point charge", "ring of charge", "infinite sheet",
        "electric flux", "electrostatic force", "charged plate",
        "charged particle in electric", "electric force"
    ],
    "Current Electricity": [
        "current", "resistance", "resistivity", "conductivity", "conductance",
        "emf", "terminal voltage", "potential difference", "ohms law",
        "kirchhoff", "loop", "junction", "wheatstone", "meter bridge",
        "potentiometer", "galvanometer", "ammeter", "voltmeter", "shunt",
        "series", "parallel", "equivalent resistance", "cells",
        "electric power", "heating effect", "joule", "drift velocity",
        "colour code", "temperature coefficient", "superconductivity",
        "battery", "cell", "internal resistance"
    ],
    "Magnetism": [
        "magnetic field", "magnetic flux", "magnetic force", "lorentz force",
        "cyclotron", "synchrotron", "mass spectrometer", "velocity selector",
        "magnetic moment", "magnet", "solenoid", "toroid", "electromagnet",
        "biot-savart", "ampere", "ampere's law", "ampere circuital",
        "moving charge", "charged particle", "helical path",
        "magnetic material", "ferromagnetic", "paramagnetic", "diamagnetic",
        "permeability", "susceptibility", "curie", "hysteresis"
    ],
    "EMI & AC": [
        "electromagnetic induction", "induced emf", "induced current",
        "faraday", "lenz", "self inductance", "mutual inductance",
        "inductor", "inductive", "eddy current", "ac generator", "dynamo",
        "AC", "alternating current", "rms", "peak value", "reactance",
        "impedance", "resonance", "quality factor", "bandwidth",
        "transformer", "step up", "step down", "efficiency",
        "lc circuit", "lr circuit", "cr circuit", "lcr circuit",
        "power factor", "wattless current", "phasor"
    ],
    "Optics": [
        "lens", "mirror", "refraction", "reflection", "diffraction",
        "interference", "young's double slit", "ydse", "fringe",
        "polarisation", "polarization", "brewster", "malus",
        "prism", "dispersion", "rainbow", "spectrum",
        "critical angle", "total internal reflection", "tir",
        "focal length", "power of lens", "magnification",
        "optical instrument", "microscope", "telescope", "eye",
        "snell", "refractive index", "optical path",
        "coherent", "monochromatic", "wavefront", "huygens",
        "resolving power", "chromatic aberration"
    ],
    "Modern Physics": [
        "photoelectric", "photoelectric effect", "work function", "threshold frequency",
        "stopping potential", "einstein", "photon", "photon energy",
        "bohr", "hydrogen atom", "atomic model", "energy level",
        "excitation", "ionization", "emission", "absorption", "spectral line",
        "balmer", "lyman", "paschen", "pfund", "brackett",
        "de broglie", "wavelength", "matter wave", "heisenberg",
        "quantum", "planck", "black body",
        "nuclear", "radioactivity", "half life", "decay constant",
        "alpha decay", "beta decay", "gamma decay",
        "fission", "fusion", "mass defect", "binding energy",
        "x-ray", "bragg", "crystal structure", "compton",
        " p-n junction", "diode", "transistor", "logic gate",
        "rectifier", "amplifier", "oscillator",
        "semiconductor", "conductor", "insulator", "band gap",
        "LED", "solar cell", "photodiode", "zener",
        "communication", "modulation", "amplitude modulation"
    ],
    "Waves": [
        "wave", "wavelength", "wave number", "wave speed",
        "standing wave", "stationary wave", "node", "antinode",
        "organ pipe", "closed organ", "open organ", "string",
        "fundamental frequency", "harmonic", "overtone", "resonance column",
        "doppler", "doppler effect", "beat", "beat frequency",
        "longitudinal", "transverse", "progressive wave",
        "intensity", "loudness", "pitch", "quality", "timbre",
        "sonometer", "echo", "reverberation",
        "sound", "speed of sound", "shock wave",
        "superposition", "interference of waves"
    ],
    "Gravitation": [
        "gravitation", "gravitational", "kepler", "planetary motion",
        "satellite", "orbital velocity", "escape velocity", "geostationary",
        "acceleration due to gravity", "variation with height",
        "variation with depth", "gravitational potential", "gravitational field",
        "gravitational potential energy", "binding energy",
        "newton's law of gravitation", "universal gravitational constant"
    ],
    "Properties of Matter": [
        "elasticity", "stress", "strain", "young's modulus", "bulk modulus",
        "shear modulus", "modulus of rigidity", "poisson", "hooke",
        "surface tension", "surface energy", "capillary", "angle of contact",
        "viscosity", "stokes", "terminal velocity", "reynolds",
        "bernoulli", "venturi", "pitot",
        "fluid", "pressure", "buoyancy", "archimedes",
        "hydraulic", " pascal"
    ]
}

CHEMISTRY_TOPICS = {
    "Physical Chemistry": [
        "thermodynamics", "enthalpy", "entropy", "gibbs free energy", "spontaneous",
        "heat of reaction", "bond energy", "hess", "born haber",
        "equilibrium", "equilibrium constant", "Kc", "Kp", "Ksp",
        "le chatelier", "degree of dissociation", "ionization",
        "rate of reaction", "rate constant", "rate law", "order", "molecularity",
        "activation energy", "arrhenius", "half life", "first order",
        "electrochemistry", "electrode potential", "standard electrode",
        "cell potential", "emf of cell", "nerst", "electrolysis",
        "faraday", "conductance", "conductivity", "molar conductivity",
        "solution", "concentration", "molarity", "molality", "mole fraction",
        "colligative", "osmotic pressure", "elevation", "depression",
        "raoult", "henry", "vapour pressure", "ideal solution",
        "solid state", "crystal lattice", "unit cell", "packing fraction",
        "bragg", "schottky", "frenkel", "band theory",
        "surface chemistry", "adsorption", "absorption", "catalyst",
        "colloid", "lyophilic", "lyophobic", "emulsion",
        "pH", "buffer", "hydrolysis", "indicator", "titration",
        "atomic structure", "quantum number", "orbital", "aufbau",
        "hund", "pauli", "electronic configuration",
        "periodicity", "ionization enthalpy", "electron gain enthalpy",
        "electronegativity", "atomic radius", "ionic radius"
    ],
    "Inorganic Chemistry": [
        "chemical bonding", "ionic bond", "covalent bond", "coordinate bond",
        "hybridization", "VSEPR", "molecular orbital", " MOT",
        "resonance", "dipole moment", "hydrogen bonding",
        "s-block", "alkali metal", "alkaline earth", "group 1", "group 2",
        "p-block", "boron", "carbon", "nitrogen", "oxygen", "halogen", "noble gas",
        "group 13", "group 14", "group 15", "group 16", "group 17", "group 18",
        "d-block", "transition metal", "group 3", "group 4", "group 5",
        "group 6", "group 7", "group 8", "group 9", "group 10", "group 11", "group 12",
        "f-block", "lanthanoid", "lanthanide", "actinoid", "actinide",
        "coordination compound", "ligand", "chelate", "coordination number",
        "crystal field theory", "CFSE", "spectrochemical series",
        "magnetic moment", "spin only", "coloured", "colour",
        "isomerism in coordination", "linkage", "coordination isomer",
        "metallurgy", "ore", "roasting", "calcination", "smelting",
        "extraction", "refining", "zone refining",
        "hydrogen", "water", "hydride",
        "environmental", "pollution", "greenhouse", "ozone",
        "analytical chemistry", "qualitative analysis", "group reagent",
        "carius", "estimation", "percentage composition"
    ],
    "Organic Chemistry": [
        "hydrocarbon", "alkane", "alkene", "alkyne", "alkadiene",
        "benzene", "aromatic", "Huckel", "electrophilic", "nucleophilic",
        "halogenation", "nitration", "sulphonation", "friedel craft",
        "alkyl halide", "aryl halide", "SN1", "SN2", "E1", "E2",
        "alcohol", "phenol", "ether", "epoxide",
        "aldehyde", "ketone", "carbonyl", "aldol", "cannizzaro",
        "carboxylic acid", "ester", "amide", "acid chloride", "acid anhydride",
        "amine", "diazonium", "nitro", "nitrile", "cyanide",
        "isocyanide", "isocyanate", "carbylamine",
        "biomolecule", "carbohydrate", "glucose", "fructose", "sucrose",
        "amino acid", "protein", "enzyme", "vitamin",
        "nucleic acid", "DNA", "RNA", "nucleotide",
        "polymer", "addition polymer", "condensation polymer",
        "plastic", "rubber", "fibre", "nylon", "polyester", "teflon",
        "IUPAC", "nomenclature", "functional group",
        "isomerism", "structural isomer", "stereoisomer", "geometrical isomer",
        "optical isomer", "chiral", "enantiomer", "diastereomer", "meso",
        "Markovnikov", "peroxide effect", "anti-markovnikov",
        "ozonolysis", "oxidation", "reduction", "clemmensen", "wolff kishner",
        "hydration", "dehydration", "hydrogenation",
        "Fehling", "Tollen", "Fehling's", "Tollen's", "iodoform",
        "carbocation", "carbanion", "free radical", "rearrangement",
        "grignard", "wurtz", "kolbe", "sandmeyer", "gattermann",
        "distinction", "test", "positive test", "gives"
    ],
    "Reaction Mechanisms & Named Rxns": [
        "rearrangement", "beckmann", "cope", "claisen", "pinacol",
        "wagner", "hofmann", "cannizzaro", "aldol", "benzoin",
        "perkin", "knoevenagel", "diels alder", "mannich",
        "reduction", "oxidation", "hydrolysis", "dehydration",
        "hydration", "elimination", "addition", "substitution"
    ]
}

# Flattened search terms for interdisciplinary detection
INTERDISCIPLINARY_PATTERNS = {
    "Physics_concepts_in_Maths": [
        "velocity", "speed", "acceleration", "force", "projectile", "physical", "work"
    ],
    "Chemistry_concepts_in_Maths": [
        "concentration", "reaction", "chemical", "compound", "element", "molecule", "alloy"
    ],
    "Maths_tools_in_Physics": [
        "differential equation", "integral", "integration", "differentiate",
        "logarithm", "maxima", "minima", "determinant", "matrix",
        "square root", "equation", "ratio"
    ],
    "Maths_tools_in_Chemistry": [
        "logarithm", "log10", "integrate", "differential", "equation",
        "square root", "maximum", "minimum", "limit"
    ],
    "Physics_concepts_in_Chemistry": [
        "potential", "voltage", "current", "electrical", "electrode",
        "radiation", "spectrum", "wavelength", "frequency",
        "electron volt", "Joule", "calorie", "heat", "light"
    ],
    "Chemistry_concepts_in_Physics": [
        "atom", "molecule", "element", "compound", "nucleus", "proton", "neutron", "electron"
    ]
}


# ─── EXTRACTION ─────────────────────────────────────────────────────────────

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

        # Skip headers / footers that are not part of questions
        if stripped in ["JEE Main Previous Year Paper", "MathonGo"]:
            continue
        if re.match(r"^JEE Main \d{4}", stripped):
            continue
        # Skip date shift lines (they contain "Shift")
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


# ─── TOPIC CLASSIFICATION ────────────────────────────────────────────────────

def word_boundary_pattern(kw):
    kw_escaped = re.escape(kw)
    if len(kw) <= 3:
        return rf'(?<![a-zA-Z]){kw_escaped}(?![a-zA-Z])'
    return kw_escaped


def classify_maths(text):
    text_lower = text.lower()
    matched = []
    for topic, keywords in MATHS_TOPICS.items():
        for kw in keywords:
            pat = word_boundary_pattern(kw.lower())
            if re.search(pat, text_lower):
                matched.append(topic)
                break
    return matched if matched else ["Unclassified Maths"]


def classify_physics(text):
    text_lower = text.lower()
    matched = []
    for topic, keywords in PHYSICS_TOPICS.items():
        for kw in keywords:
            pat = word_boundary_pattern(kw.lower())
            if re.search(pat, text_lower):
                matched.append(topic)
                break
    return matched if matched else ["Unclassified Physics"]


def classify_chemistry(text):
    text_lower = text.lower()
    matched = []
    for topic, keywords in CHEMISTRY_TOPICS.items():
        for kw in keywords:
            pat = word_boundary_pattern(kw.lower())
            if re.search(pat, text_lower):
                matched.append(topic)
                break
    return matched if matched else ["Unclassified Chemistry"]


def get_subject(qnum):
    if 1 <= qnum <= 25:
        return "Mathematics", classify_maths
    elif 26 <= qnum <= 50:
        return "Physics", classify_physics
    elif 51 <= qnum <= 75:
        return "Chemistry", classify_chemistry
    return None, None


def detect_interdisciplinary(qnum, text):
    text_lower = text.lower()
    flags = []
    for cross_type, keywords in INTERDISCIPLINARY_PATTERNS.items():
        for kw in keywords:
            if kw.lower() in text_lower:
                flags.append(cross_type)
                break
    return flags


def extract_answer_key(pdf_path):
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text() + "\n"
    doc.close()

    answer_keys = {}
    for line in full_text.split("\n"):
        stripped = line.strip()
        m = re.match(r"^(\d+)\.\s*\((\d+)\)", stripped)
        if m:
            answer_keys[int(m.group(1))] = int(m.group(2))
        # Also match numerical answers like "21. (34)"
        m2 = re.match(r"^(\d+)\.\s*\(([^)]+)\)", stripped)
        if m2:
            try:
                answer_keys[int(m2.group(1))] = int(m2.group(2))
            except ValueError:
                pass
    return answer_keys


# ─── MAIN ANALYSIS ──────────────────────────────────────────────────────────

def analyze_paper(pdf_path):
    fname = os.path.basename(pdf_path)
    label_match = re.search(r"(\d+ \w+ Shift \d+)", fname)
    label = label_match.group(1) if label_match else fname

    questions = extract_questions(pdf_path)
    answer_keys = extract_answer_key(pdf_path)

    results = {
        "label": label,
        "total_questions": len(questions),
        "subjects": {
            "Mathematics": {"count": 0, "questions": {}},
            "Physics": {"count": 0, "questions": {}},
            "Chemistry": {"count": 0, "questions": {}}
        },
        "topics": defaultdict(lambda: defaultdict(int)),
        "interdisciplinary": defaultdict(lambda: defaultdict(int)),
        "topic_detail": defaultdict(list)  # qnum -> [(subject, topic, is_interdisciplinary)]
    }

    for qnum, text in sorted(questions.items()):
        subj_name, classifier = get_subject(qnum)
        if subj_name is None:
            continue

        results["subjects"][subj_name]["count"] += 1
        results["subjects"][subj_name]["questions"][qnum] = text.strip()

        # Classify into topics
        topics = classifier(text)
        for t in topics:
            results["topics"][subj_name][t] += 1

        # Interdisciplinary
        cross = detect_interdisciplinary(qnum, text)
        for c in cross:
            results["interdisciplinary"][subj_name][c] += 1

        results["topic_detail"][subj_name].append({
            "qnum": qnum,
            "topics": topics,
            "interdisciplinary": cross,
            "answer": answer_keys.get(qnum)
        })

    return results


# ─── RUN ────────────────────────────────────────────────────────────────────

pdf_dir = "/home/user/hard-calb/jee_main_papers"
pdfs = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))

all_results = {}

for pdf_path in pdfs:
    print(f"Analyzing: {os.path.basename(pdf_path)}...")
    all_results[pdf_path] = analyze_paper(pdf_path)

# ─── AGGREGATE STATISTICS ───────────────────────────────────────────────────

topic_aggregate = defaultdict(lambda: defaultdict(int))
inter_aggregate = defaultdict(lambda: defaultdict(int))
per_paper_topic = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
subject_question_count = {"Mathematics": 0, "Physics": 0, "Chemistry": 0}

for pdf_path, result in all_results.items():
    for subj in ["Mathematics", "Physics", "Chemistry"]:
        subject_question_count[subj] += result["subjects"][subj]["count"]
        for topic, count in result["topics"][subj].items():
            topic_aggregate[subj][topic] += count
            per_paper_topic[result["label"]][subj][topic] = count
        for cross_type, count in result["interdisciplinary"][subj].items():
            inter_aggregate[subj][cross_type] += count

# ─── OUTPUT ─────────────────────────────────────────────────────────────────

print("\n" + "=" * 100)
years = sorted(set(re.search(r'(\d{4})', os.path.basename(p)).group(1) for p in pdfs))
year_str = f"{years[0]}-{years[-1]}" if len(years) > 1 else years[0]
print(f"  JEE MAIN {year_str} — COMPREHENSIVE PAPER ANALYSIS")
print("=" * 100)

# 1. Per-paper summary
print(f"\n{'─'*100}")
print("  1. PER-PAPER SUMMARY")
print(f"{'─'*100}")
print(f"{'Paper':35s} {'Maths':>6s} {'Physics':>8s} {'Chem':>5s} {'Total':>6s}")
print(f"{'─'*100}")
for pdf_path in pdfs:
    r = all_results[pdf_path]
    c = r["subjects"]
    print(f"{r['label']:35s} {c['Mathematics']['count']:6d} {c['Physics']['count']:8d} {c['Chemistry']['count']:5d} {r['total_questions']:6d}")
print(f"{'─'*100}")
total_all = sum(subject_question_count.values())
print(f"{'TOTAL':35s} {subject_question_count['Mathematics']:6d} {subject_question_count['Physics']:8d} {subject_question_count['Chemistry']:5d} {total_all:6d}")

# 2. Topic distribution across all papers
for subj in ["Mathematics", "Physics", "Chemistry"]:
    print(f"\n{'─'*100}")
    print(f"  2. TOPIC DISTRIBUTION — {subj.upper()}")
    print(f"{'─'*100}")
    sorted_topics = sorted(topic_aggregate[subj].items(), key=lambda x: -x[1])
    total_q = sum(subject_question_count[subj] for _ in range(1))
    total_for_subj = subject_question_count[subj]
    print(f"{'Topic':40s} {'Count':>6s} {'%':>7s}")
    print(f"{'─'*55}")
    for topic, count in sorted_topics:
        pct = count / total_for_subj * 100
        bar = "█" * int(pct / 3)
        print(f"{topic:40s} {count:6d} {pct:6.1f}%  {bar}")
    print(f"{'─'*55}")
    print(f"{'TOTAL':40s} {total_for_subj:6d}")

# 3. Interdisciplinary analysis
print(f"\n{'─'*100}")
print("  3. INTERDISCIPLINARY QUESTION ANALYSIS")
print(f"{'─'*100}")
inter_totals = defaultdict(int)
for subj, crosses in inter_aggregate.items():
    for cross_type, count in crosses.items():
        inter_totals[f"{subj} → {cross_type.replace('_', ' ')}"] = count

sorted_inter = sorted(inter_totals.items(), key=lambda x: -x[1])
print(f"{'Cross-type':45s} {'Count':>6s} {'% of total':>10s}")
print(f"{'─'*63}")
for label, count in sorted_inter:
    pct = count / total_all * 100
    print(f"{label:45s} {count:6d} {pct:9.1f}%")

# 4. Per-paper topic variation (show top topics per paper)
print(f"\n{'─'*100}")
print("  4. TOP TOPICS PER PAPER")
print(f"{'─'*100}")
for subj in ["Mathematics", "Physics", "Chemistry"]:
    print(f"\n  {subj}:")
    for pdf_path in pdfs:
        r = all_results[pdf_path]
        topics = per_paper_topic[r["label"]][subj]
        sorted_t = sorted(topics.items(), key=lambda x: -x[1])[:3]
        top_str = ", ".join(f"{t}({c})" for t, c in sorted_t)
        print(f"    {r['label']:30s} → {top_str}")

# 5. Question-level detail per paper (write to JSON)
output_json = {}
for pdf_path in pdfs:
    r = all_results[pdf_path]
    output_json[r["label"]] = {
        "subjects": {
            subj: {
                "count": r["subjects"][subj]["count"],
                "topic_breakdown": dict(r["topics"][subj]),
                "interdisciplinary": dict(r["interdisciplinary"][subj]),
                "questions": [
                    {
                        "qnum": item["qnum"],
                        "topics": item["topics"],
                        "interdisciplinary": item["interdisciplinary"],
                        "answer": item["answer"]
                    }
                    for item in r["topic_detail"][subj]
                ]
            }
            for subj in ["Mathematics", "Physics", "Chemistry"]
        }
    }

with open("/home/user/hard-calb/jee_deep_analysis.json", "w") as f:
    json.dump(output_json, f, indent=2)

print(f"\n{'='*100}")
print("  Full analysis saved to: jee_deep_analysis.json")
print(f"{'='*100}")
