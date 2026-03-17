import streamlit as st
import pandas as pd
import plotly.express as px
from PyPDF2 import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# --- Text Extraction Function ---
def extract_text(file):
    try:
        if file.name.endswith('.pdf'):
            pdf = PdfReader(file)
            return "".join([page.extract_text() or "" for page in pdf.pages])
        elif file.name.endswith('.docx'):
            doc = Document(file)
            full_text = [para.text for para in doc.paragraphs]
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        full_text.append(cell.text)
            return "\n".join(full_text)
        return file.read().decode("utf-8", errors="ignore")
    except:
        return ""

# --- UI Setup ---
st.set_page_config(page_title="AI Resume Ranker", layout="wide")
st.title("🎯 Smart AI Resume Ranker & Graphics")

# Inputs
jd = st.text_area("🎯 Paste Job Description (JD):", height=150)
uploaded_files = st.file_uploader("📂 Upload ALL Resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True)

if st.button("🚀 Run Analysis"):
    if uploaded_files and jd.strip():
        results = []
        jd_clean = re.sub(r'[^\w\s]', '', jd.lower())
        jd_keywords = set([w for w in jd_clean.split() if len(w) > 3])

        for file in uploaded_files:
            text = extract_text(file)
            if text.strip():
                # Matching Logic
                cv = TfidfVectorizer(stop_words='english')
                matrix = cv.fit_transform([text, jd])
                score = round(cosine_similarity(matrix)[0][1] * 100, 2)
                
                # Gap Analysis
                res_clean = re.sub(r'[^\w\s]', '', text.lower())
                res_keywords = set(res_clean.split())
                missing = list(jd_keywords - res_keywords)[:5]
                
                results.append({
                    "Candidate": file.name,
                    "Match Score": score,
                    "Missing Skills": ", ".join(missing).upper() if missing else "None"
                })

        if results:
            df = pd.DataFrame(results).sort_values(by="Match Score", ascending=False)
            
            # 1. Ranking Table
            st.subheader("📊 Candidate Ranking Table")
            st.table(df) # Table hamesha dikhega
            
            # 2. Graphical Representation (Isse check karein)
            st.divider()
            st.subheader("📈 Visual Comparison Score")
            # Bar Chart
            fig = px.bar(df, x="Candidate", y="Match Score", 
                         color="Match Score", 
                         text="Match Score",
                         title="Resume Match Comparison (%)",
                         color_continuous_scale='Turbo')
            
            st.plotly_chart(fig, use_container_width=True) # Yeh graph dikhayega
        else:
            st.error("Could not extract text from files. Please check formats.")
    else:
        st.warning("Please upload files and enter JD.")