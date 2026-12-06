"""AI-Based Job Matching System: AI-based job matching system."""
import base64
import math
from html import escape
from pathlib import Path

import joblib
import pymupdf
import streamlit as st

from skills import analyze_skill_gap, extract_skills

BASE = Path(__file__).parent

# Invented people, written for the demo.
SAMPLES = {
    "AI student (sample)": (
        "Computer science student. Skills: Python, SQL, Git, Machine Learning, "
        "Deep Learning, NumPy, Pandas, Scikit-learn, TensorFlow, Prompt Engineering, "
        "Generative AI. Built a chatbot with Streamlit and trained classification models "
        "as university projects. Education: BS Computer Science."
    ),
    "Web developer (sample)": (
        "Web developer with two years of experience building websites using HTML, CSS, "
        "JavaScript, Python and Flask. Designed REST APIs, used Git and SQL databases, "
        "and maintained client web applications."
    ),
    "Nurse (sample)": (
        "Registered nurse with five years of hospital experience in patient care, "
        "medication administration, clinical documentation and emergency response. "
        "Trained new healthcare staff. Skilled in MS Word and MS Excel."
    ),
}

CSS = """
<style>
.stApp {background:
  radial-gradient(900px 480px at 85% -10%, #2a1f6b 0%, transparent 65%),
  radial-gradient(700px 420px at -10% 15%, #0c3a5c 0%, transparent 65%), #0B1030;}
html, body, .stApp, .stApp p, .stApp label {font-family: Bahnschrift, "DIN Alternate", "Segoe UI", sans-serif;}
.block-container {max-width: 1120px; padding-top: 2.5rem;}
header[data-testid="stHeader"] {background: transparent;}
.hero h1 {font-size: clamp(2.6rem, 7vw, 4.8rem); line-height: 1; margin: 0; padding: 0;
  letter-spacing: -.02em; color: #fff; text-shadow: 0 0 32px rgba(92,225,230,.45);
  font-family: Bahnschrift, "DIN Alternate", "Segoe UI", sans-serif;}
.hero p {color: #B8C0EE; font-size: 1.2rem; max-width: 38rem; margin: .8rem 0 .4rem;}
.beam {height: 2px; background: linear-gradient(90deg,#5CE1E6,#9B7CFF,transparent); margin: .6rem 0 1rem;}
.h {font-size: 1.45rem; color: #fff; margin: 1.6rem 0 .7rem;}
.panel {background: rgba(21,28,69,.78); border: 1px solid #2C3777; border-radius: 16px; padding: 1.1rem 1.3rem;}
.row {margin: .85rem 0;}
.row .top {display: flex; justify-content: space-between; gap: 1rem; color: #E8ECFF;}
.track {height: 9px; background: #232C63; border-radius: 9px; margin-top: .35rem;}
.fill {height: 9px; border-radius: 9px; background: linear-gradient(90deg,#9B7CFF,#5CE1E6);}
.best {box-shadow: 0 0 28px rgba(92,225,230,.18); border-color: #5CE1E6;}
.tag {display: inline-block; padding: .3rem .75rem; margin: .22rem; border-radius: 999px;
  border: 1px solid #5CE1E6; color: #CFFBFD; background: rgba(92,225,230,.10);}
.tag.miss {border: 1px dashed #FFB547; color: #FFE2B0; background: rgba(255,181,71,.08);}
.step {display: flex; gap: .8rem; padding: .55rem 0; border-bottom: 1px solid #2C3777; color: #E8ECFF;}
.step b {color: #FFB547; min-width: 1.6rem;}
.note {color: #A4ADDF; font-size: .95rem;}
.orbit img {width: 100%; height: auto; display: block;}
</style>
"""


@st.cache_resource
def load_artifacts():
    return tuple(joblib.load(BASE / name) for name in (
        "job_category_model.pkl", "tfidf_vectorizer.pkl",
        "skill_dictionary.pkl", "job_requirements.pkl"))


def read_pdf(data):
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return "".join(page.get_text() for page in doc)


def pretty(category):
    if category in ("HR", "BPO"):
        return category
    return category.replace("-", " ").title()


def top_categories(text, model, vectorizer, n=3):
    vector = vectorizer.transform([text])
    scores = model.decision_function(vector)[0]
    order = scores.argsort()[::-1][:n]
    low, high = scores.min(), scores.max()
    span = (high - low) or 1
    return [(pretty(model.classes_[i]), (scores[i] - low) / span) for i in order], vector.nnz


def bar(label, value, shown, best=False):
    return (f'<div class="row"><div class="top"><span>{escape(label)}</span><span>{shown}</span></div>'
            f'<div class="track"><div class="fill" style="width:{value * 100:.0f}%"></div></div></div>')


def orbit(role, required, matched, percent):
    """Required skills circle the role; the ones in the resume light up."""
    cx, cy, r = 380, 280, 195
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="-30 20 820 530" '
             'font-family="Bahnschrift, Segoe UI, sans-serif">'
             '<style>@media (prefers-reduced-motion: no-preference){.sweep{transform-origin:380px 280px;'
             'animation:spin 9s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}}</style>']
    for ring in (r, 135, 82):
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="{ring}" fill="none" stroke="#2C3777"/>')
    parts.append(f'<path class="sweep" d="M{cx} {cy}L{cx} {cy-r}A{r} {r} 0 0 1 {cx+r*.64:.0f} {cy-r*.77:.0f}Z" '
                 'fill="#5CE1E6" opacity=".07"/>')
    for i, skill in enumerate(required):
        a = 2 * math.pi * i / len(required) - math.pi / 2
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        has = skill in matched
        label = {"Large Language Models (LLMs)": "LLMs",
                 "Retrieval-Augmented Generation (RAG)": "RAG"}.get(skill, skill)
        if has:
            parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.0f}" y2="{y:.0f}" stroke="#5CE1E6" opacity=".35"/>'
                         f'<circle cx="{x:.0f}" cy="{y:.0f}" r="15" fill="#5CE1E6" opacity=".22"/>'
                         f'<circle cx="{x:.0f}" cy="{y:.0f}" r="8" fill="#5CE1E6"/>')
        else:
            parts.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="7" fill="#0B1030" stroke="#FFB547" '
                         'stroke-width="2" stroke-dasharray="3 2"/>')
        c = math.cos(a)
        anchor = "middle" if abs(c) < .25 else ("start" if c > 0 else "end")
        lx, ly = cx + (r + 24) * c, cy + (r + 28) * math.sin(a) + 5
        parts.append(f'<text x="{lx:.0f}" y="{ly:.0f}" text-anchor="{anchor}" font-size="20" '
                     f'fill="{"#E8ECFF" if has else "#FFD08A"}">{escape(label)}</text>')
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="74" fill="#151C45" stroke="#9B7CFF" stroke-width="2"/>'
                 f'<text x="{cx}" y="{cy+6}" text-anchor="middle" font-size="46" fill="#fff">{percent}%</text>'
                 f'<text x="{cx}" y="{cy+33}" text-anchor="middle" font-size="15" fill="#B8C0EE">'
                 f'{len(matched)} of {len(required)} skills</text></svg>')
    # st.html strips inline SVG, so the map is embedded as an image.
    data = base64.b64encode("".join(parts).encode()).decode()
    return (f'<div class="panel orbit"><img src="data:image/svg+xml;base64,{data}" '
            f'alt="{percent}% of {escape(role)} skills found: {escape(", ".join(matched) or "none")}"></div>')


def show_results(text, model, vectorizer, dictionary, requirements):
    categories, known_terms = top_categories(text, model, vectorizer)
    if known_terms < 5:
        st.warning("There is too little recognisable text to analyze. Try a fuller English resume.")
        return
    found = extract_skills(text, dictionary)

    left, right = st.columns(2, gap="large")
    with left:
        st.html('<div class="h">Closest job categories</div><div class="panel best">'
                + "".join(bar(name, score, f"{score * 100:.0f}", i == 0)
                          for i, (name, score) in enumerate(categories))
                + '<div class="note">Predicted by the machine learning model. Scores are relative '
                  '(100 = top match), not probabilities.</div></div>')
    with right:
        tags = "".join(f'<span class="tag">{escape(s)}</span>' for s in found)
        st.html(f'<div class="h">Skills found: {len(found)}</div><div class="panel">'
                + (tags or '<span class="note">None of the listed technical skills were found.</span>')
                + "</div>")

    st.html('<div class="h">Your skill map</div>')
    ranked = sorted(requirements, key=lambda r: analyze_skill_gap(found, requirements[r])["percent"],
                    reverse=True)
    role = st.selectbox("Role you want", ranked,
                        help="Roles are listed from best to weakest skill match.")
    gap = analyze_skill_gap(found, requirements[role])

    left, right = st.columns([2, 1], gap="medium")
    with left:
        st.html(orbit(role, requirements[role], gap["matched"], gap["percent"]))
        st.html('<div class="note">Cyan dots are in the resume. Dashed amber dots are missing.</div>')
    with right:
        if gap["missing"]:
            steps = "".join(f'<div class="step"><b>{i}</b><span>{escape(s)}</span></div>'
                            for i, s in enumerate(gap["missing"], 1))
            st.html(f'<div class="panel"><div style="color:#fff;font-size:1.15rem">Learn next, in this order</div>{steps}</div>')
        else:
            st.html('<div class="panel">This resume lists every skill on the checklist for this role.</div>')

    st.html('<div class="h">All roles compared</div><div class="panel">'
            + "".join(bar(r, p / 100, f"{p}%") for r, p in
                      ((r, analyze_skill_gap(found, requirements[r])["percent"]) for r in ranked))
            + '<div class="note">Share of each role\'s skill checklist found in the resume. '
              'This is separate from the model\'s category prediction.</div></div>')


def show_how(model, vectorizer, dictionary, requirements):
    st.html('<div class="h">From PDF to recommendation</div><div class="panel">'
            + "".join(f'<div class="step"><b>{i}</b><span>{s}</span></div>' for i, s in enumerate((
                "The text is read from the PDF.",
                f"TF-IDF turns it into numbers using {len(vectorizer.vocabulary_):,} words and word pairs.",
                f"A Linear SVM compares it against {len(model.classes_)} job categories.",
                f"A dictionary of {len(dictionary)} skills picks out what the resume mentions.",
                f"Those skills are checked against checklists for {len(requirements)} roles.",
            ), 1)) + "</div>")
    st.html('<div class="h">Models we compared</div><div class="panel">'
            + "".join(bar(n, v / 100, f"{v:.2f}%") for n, v in (
                ("Linear SVM (used in this app)", 71.40), ("Tuned Linear SVM, C=2", 70.73),
                ("Logistic Regression with word pairs", 65.19), ("Logistic Regression", 64.97)))
            + '<div class="note">Accuracy on a development test split of 451 resumes, which was also used '
              'to choose the model. Macro F1 0.66, weighted F1 0.70. Trained on 1,804 resumes.</div></div>')
    st.html('<div class="h">Limits</div><div class="panel note">The model can be wrong, especially between '
            'similar fields. Skill matching looks for listed words and does not judge ability. '
            'Use the results as guidance, not a hiring decision.</div>')


def main():
    st.set_page_config(page_title="AI-Based Job Matching System", page_icon="🔭", layout="wide")
    st.html(CSS)
    st.html('<div class="hero"><h1>AI-Based Job Matching System</h1><p>Drop in a resume. See which careers it points to, '
            'which skills it shows, and what to learn next.</p><div class="beam"></div></div>')
    try:
        artifacts = load_artifacts()
    except Exception as error:
        st.error(f"The model files could not be loaded. Keep all .pkl files beside app.py. Details: {error}")
        return

    analyze, how = st.tabs(["Analyze a resume", "How it works"])
    with analyze:
        source = st.radio("Start with", ["Upload a PDF", "Try a sample"], horizontal=True)
        text = ""
        if source == "Upload a PDF":
            upload = st.file_uploader("Resume (PDF). It is analyzed in memory and not saved by this app.",
                                      type=["pdf"])
            if upload:
                try:
                    text = read_pdf(upload.getvalue())
                    if not text.strip():
                        st.error("This PDF has no readable text. It may be a scan. Upload a text-based PDF.")
                except Exception:
                    st.error("This file could not be opened. Upload an unlocked, valid PDF.")
        else:
            name = st.selectbox("Sample resume (invented for the demo)", list(SAMPLES))
            text = SAMPLES[name]
            st.html(f'<div class="panel note">{escape(text)}</div>')
        if text.strip():
            show_results(text, *artifacts)
    with how:
        show_how(*artifacts)


main()
