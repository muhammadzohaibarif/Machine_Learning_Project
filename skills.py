"""Skill extraction and skill-gap logic."""
import re

# "excel" and "word" are also ordinary English words, so they only count
# when written like product names.
STRICT = {
    "Microsoft Excel": [
        r"(?i:\b(?:ms|microsoft)[ -]excel\b)",
        r"\bExcel\b(?!\s+(?:at|in|as)\b)",
    ],
    "Microsoft Word": [
        r"(?i:\b(?:ms|microsoft)[ -]word\b)",
        r"\bWord\b(?=\s*(?:,|;|/|\)|&|and Excel))",
        r"(?:Excel|Office),?\s+(?:and\s+)?Word\b",
    ],
}

# Suggested study order: foundations first, advanced topics last.
LEARNING_ORDER = [
    "Python", "HTML", "CSS", "JavaScript", "Git", "SQL", "MySQL", "NumPy",
    "Pandas", "Flask", "Django", "REST APIs", "Docker", "Data Science",
    "Machine Learning", "Scikit-learn", "Deep Learning", "TensorFlow",
    "PyTorch", "Generative AI", "Large Language Models (LLMs)",
    "Prompt Engineering", "Retrieval-Augmented Generation (RAG)", "AI Agents",
]


def extract_skills(text, dictionary):
    lowered = text.lower()
    found = []
    for skill, variations in dictionary.items():
        if skill in STRICT:
            hit = any(re.search(p, text) for p in STRICT[skill])
        else:
            hit = False
            for v in variations:
                before = r"(?<![a-z0-9.])" if v == "js" else r"(?<![a-z0-9])"
                after = r"(?![a-z0-9+#])" if v == "c" else r"(?![a-z0-9])"
                if re.search(before + re.escape(v.lower()) + after, lowered):
                    hit = True
                    break
        if hit:
            found.append(skill)
    return found


def analyze_skill_gap(resume_skills, required):
    matched = [s for s in required if s in resume_skills]
    missing = [s for s in required if s not in resume_skills]
    missing.sort(key=lambda s: LEARNING_ORDER.index(s)
                 if s in LEARNING_ORDER else len(LEARNING_ORDER))
    percent = round(100 * len(matched) / len(required)) if required else 0
    return {"matched": matched, "missing": missing, "percent": percent}
