import streamlit as st
from utils import calculate_match_details

st.title("📄 Resume Keyword Matcher")

st.write("Paste a resume and a job description to calculate similarity score.")

resume = st.text_area("Resume Text")
job_description = st.text_area("Job Description")

if st.button("Calculate Match Score"):
    if resume and job_description:
        result = calculate_match_details(resume, job_description)

        st.success(f"Match Score: {result.similarity_score:.2f}%")

        st.subheader("Matching Keywords")
        if result.matching_keywords:
            st.write(", ".join(result.matching_keywords))
        else:
            st.write("No matching keywords found.")

        st.subheader("Missing Keywords")
        if result.missing_keywords:
            st.write(", ".join(result.missing_keywords))
        else:
            st.write("No missing keywords from top job terms.")
    else:
        st.warning("Please fill both fields.")