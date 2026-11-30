<div align="center">

# 🎯 AI-Based Job Matching System

**Understand how your resume fits the jobs you want.**

A machine learning application that analyzes PDF resumes, predicts suitable job categories, and supports skill-gap analysis against target job roles.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-71.40%25-brightgreen)

[Overview](#-overview) · [Results](#-model-results) · [ML Pipeline](#-ml-pipeline) · [Quick Start](#-quick-start) · [Roadmap](#-roadmap)

</div>

---

## 📌 Overview

Job seekers often struggle to see how their resume lines up with different career paths. This project combines **Machine Learning**, **Natural Language Processing (NLP)**, and **resume analysis** to close that gap.

| Capability | Description |
|---|---|
| 📄 **Resume analysis** | Reads uploaded PDF resumes and extracts the text |
| 🏷️ **Category prediction** | Predicts the most suitable job category |
| 🧠 **Skill identification** | Detects skills present in the resume |
| 🔍 **Skill-gap analysis** | Compares candidate skills with target role requirements |
| 📈 **Improvement hints** | Highlights missing skills worth developing |

---

## 🏆 Model Results

| Metric | Value |
|---|---:|
| **Selected model** | Linear SVM |
| **Test accuracy** | **71.40%** |
| Macro F1-score | 0.66 |
| Weighted F1-score | 0.70 |
| Job categories | 23 |
| Resumes (after cleaning) | 2,255 |

> ⚠️ **Note:** The 71.40% figure comes from the development test split, which was also used to compare experiments. It is **not** an untouched final benchmark.

---

## 🧪 ML Pipeline

Developed with **Python, Anaconda, and Jupyter Notebook**.

### 1️⃣ Dataset Preparation

The training data contains the following columns:

| Column | Meaning |
|---|---|
| `id` | Resume record identifier |
| `category` | Job category label |
| `skills` | Skills associated with the resume |
| `education` | Educational background |
| `experience` | Professional experience |
| `text` | Resume text used for training |
| `html` | HTML-formatted resume content |

**Preparation steps:** checked missing values, found and removed duplicate IDs, explored resume text length, and analyzed the category distribution.

**Result after cleaning:** 2,255 records · 23 categories · 0 missing values.

### 2️⃣ Train–Test Split

| Set | Records | Share |
|---|---:|---:|
| Training | 1,804 | 80% |
| Testing | 451 | 20% |
| **Total** | **2,255** | **100%** |

Split with Scikit-learn using stratified sampling (`random_state=42`) so category proportions are preserved.

### 3️⃣ Feature Extraction (TF-IDF)

Resume text is converted to numerical features with **TF-IDF**:

| Setting | Value |
|---|---|
| Max features | 10,000 |
| Stop words | English |
| N-gram range | (1, 2) |

The vectorizer is fitted on the training set only, then applied to the test set.

### 4️⃣ Model Comparison

| Model | Accuracy |
|---|---:|
| Logistic Regression | 64.97% |
| Logistic Regression + Bigrams | 65.19% |
| **Linear SVM** ✅ | **71.40%** |
| Tuned Linear SVM (C=2) | 70.73% |

### 5️⃣ Hyperparameter Tuning

`GridSearchCV` searched `C ∈ [0.1, 0.5, 1, 2, 5, 10]`.

- **Best parameter:** `C = 2`
- **Best cross-validation Macro F1:** 0.6572

The default Linear SVM scored slightly higher on the test split, so it was kept as the selected model.

### 6️⃣ Saving and Testing

Artifacts were saved with Joblib and verified by reloading them:

| File | Contents |
|---|---|
| `job_category_model.pkl` | Trained Linear SVM classifier |
| `tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer |

A sample Python Developer resume passed through the pipeline was predicted as **ENGINEERING**, confirming the end-to-end flow works.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| 🐍 Python | Core language |
| 📦 Anaconda | Environment management |
| 📓 Jupyter Notebook | Analysis and model development |
| 🔢 NumPy | Numerical operations |
| 🐼 Pandas | Data manipulation |
| 🤖 Scikit-learn | Training and evaluation |
| 📊 Matplotlib · Seaborn | Visualization |
| 💾 Joblib | Model serialization |
| 📑 PyMuPDF | PDF text extraction |
| 🌐 Streamlit | Web interface |

---

## 📁 Project Structure

```text
AI_Recommendation_System/
├── 01.Data_Understanding.ipynb   # EDA, training, evaluation
├── app.py                        # Streamlit application
├── job_category_model.pkl        # Trained Linear SVM
├── tfidf_vectorizer.pkl          # Fitted TF-IDF vectorizer
├── job_requirements.pkl          # Role skill requirements
├── skill_dictionary.pkl          # Skill vocabulary
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

```bash
# Launch the app
streamlit run app.py
```

Make sure the required Python packages (see Tech Stack) and all `.pkl` artifacts are available in your active environment.

---

## 🗺️ Roadmap

### ✅ Completed
- [x] Dataset understanding and cleaning
- [x] Exploratory data analysis
- [x] Train–test splitting
- [x] TF-IDF feature extraction
- [x] Logistic Regression baseline
- [x] Linear SVM implementation
- [x] Hyperparameter tuning
- [x] Model comparison and evaluation
- [x] Saving and loading trained models
- [x] Sample resume prediction test

### 🔜 In Progress / Planned
- [ ] Evaluation on a separate holdout dataset
- [ ] Resume skill extraction
- [ ] Job-role skill-gap analysis
- [ ] Further application improvements

### 💡 Future Improvements
- Improve classification performance across all job categories
- Strengthen resume skill extraction
- Refine job-role matching
- Expand the skill dictionary and job requirements
- Add more comprehensive evaluation and testing

---

## 🔒 Privacy and Repository Notes

- Dataset CSV files are excluded via `.gitignore`.
- Personal resume PDFs are excluded to protect privacy.

---

## 👤 Author

**Muhammad Zohaib Arif**
BS Computer Science · Machine Learning Project

<div align="center">

*An academic project focused on Machine Learning, NLP, and intelligent resume analysis.*

</div>
