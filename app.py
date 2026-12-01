
import streamlit as st
import joblib
import pymupdf
import re
import pandas as pd

# --------------------------------
# 1. Load saved project files
# --------------------------------

model = joblib.load("job_category_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
skill_dictionary = joblib.load("skill_dictionary.pkl")
job_requirements = joblib.load("job_requirements.pkl")


# --------------------------------
# 2. Extract text from PDF
# --------------------------------

def extract_resume_text(pdf_bytes):

    doc = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    resume_text = ""

    for page in doc:
        resume_text += page.get_text()

    doc.close()

    return resume_text


# --------------------------------
# 3. Extract skills
# --------------------------------

def extract_skills(text, dictionary):

    extracted_skills = []
    text = text.lower()

    for skill, variations in dictionary.items():

        for variation in variations:

            pattern = (
                r'(?<![a-z0-9])'
                + re.escape(variation.lower())
                + r'(?![a-z0-9])'
            )

            if re.search(pattern, text):
                extracted_skills.append(skill)
                break

    return extracted_skills


# --------------------------------
# 4. Analyze skill gap
# --------------------------------

def analyze_skill_gap(resume_skills, job_role):

    required = job_requirements[job_role]

    matched = [
        skill for skill in required
        if skill in resume_skills
    ]

    missing = [
        skill for skill in required
        if skill not in resume_skills
    ]

    percentage = (len(matched) / len(required)) * 100

    return {
        "job_role": job_role,
        "matched_skills": matched,
        "missing_skills": missing,
        "total_required": len(required),
        "total_matched": len(matched),
        "total_missing": len(missing),
        "match_percentage": round(percentage, 2)
    }


# --------------------------------
# 5. Streamlit interface
# --------------------------------

st.set_page_config(
    page_title="AI-Based Job Matching System",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 AI-Based Job Matching System")

st.write(
    "Upload your resume and discover your job category, "
    "existing skills, and skills you need to acquire."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload your Resume (PDF)",
    type=["pdf"]
)

desired_role = st.selectbox(
    "Select Your Desired Job Role",
    list(job_requirements.keys())
)

if st.button("Analyze Resume", type="primary"):

    if uploaded_file is None:
        st.warning("Please upload your resume first.")

    else:

        with st.spinner("Analyzing your resume..."):

            try:
                # Extract resume text
                resume_text = extract_resume_text(
                    uploaded_file.getvalue()
                )

                if not resume_text.strip():
                    st.error("No readable text found in this PDF.")
                    st.stop()

                # Predict job category
                resume_vector = vectorizer.transform(
                    [resume_text]
                )

                predicted_category = model.predict(
                    resume_vector
                )[0]

                # Extract skills
                extracted_skills = extract_skills(
                    resume_text,
                    skill_dictionary
                )

                # Analyze selected role
                result = analyze_skill_gap(
                    extracted_skills,
                    desired_role
                )

                # Display results
                st.divider()
                st.header("Resume Analysis Report")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Predicted Category",
                    predicted_category
                )

                col2.metric(
                    "Extracted Skills",
                    len(extracted_skills)
                )

                col3.metric(
                    "Skill Match",
                    f"{result['match_percentage']}%"
                )

                st.subheader("Extracted Skills")
                st.write(", ".join(extracted_skills))

                st.subheader(
                    f"Skill Gap Analysis: {desired_role}"
                )

                st.progress(
                    result["match_percentage"] / 100
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.success(
                        f"Matched Skills ({result['total_matched']})"
                    )

                    for skill in result["matched_skills"]:
                        st.write("✅", skill)

                with col2:
                    st.warning(
                        f"Skills to Acquire ({result['total_missing']})"
                    )

                    for skill in result["missing_skills"]:
                        st.write("📌", skill)

                # Compare all available job roles
                st.divider()
                st.subheader("Job Role Recommendations")

                role_results = []

                for role in job_requirements:

                    role_result = analyze_skill_gap(
                        extracted_skills,
                        role
                    )

                    role_results.append({
                        "Job Role": role,
                        "Matched Skills": role_result["total_matched"],
                        "Missing Skills": role_result["total_missing"],
                        "Match Percentage": role_result["match_percentage"]
                    })

                role_results.sort(
                    key=lambda x: x["Match Percentage"],
                    reverse=True
                )

                st.dataframe(
                    pd.DataFrame(role_results),
                    hide_index=True,
                    use_container_width=True
                )

                st.success("Resume analysis completed successfully!")

            except Exception as error:
                st.error(f"An error occurred: {error}")
