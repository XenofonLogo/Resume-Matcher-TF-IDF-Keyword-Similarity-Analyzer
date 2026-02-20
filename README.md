# Resume Matcher (TF-IDF)

A lightweight portfolio project that compares a resume against a job description using TF-IDF and cosine similarity.

## Features

- Clean text preprocessing pipeline
- Similarity score (`0-100`)
- Matching keywords (present in both resume and job description)
- Missing keywords (important job terms absent from resume)
- Modular Python code with type hints and docstrings

## Project Structure

- `app.py` – Streamlit UI
- `utils.py` – preprocessing, TF-IDF logic, scoring, and keyword extraction

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

If your system Python does not expose `pip`, use:

```bash
./venv/bin/python -m pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Alternative (without activating the venv):

```bash
./venv/bin/python -m streamlit run app.py
```

## Test

```bash
pytest -q
```

Alternative (without activating the venv):

```bash
./venv/bin/python -m pytest -q
```

## How It Works

1. Preprocess both texts (lowercase, remove punctuation/symbols, normalize whitespace).
2. Build TF-IDF vectors for resume and job description.
3. Compute cosine similarity.
4. Extract top weighted job keywords.
5. Split them into:
   - **Matching keywords**: also found in resume
   - **Missing keywords**: not found in resume

## Example Output

- Similarity score: `78.42%`
- Matching keywords: `python, sql, analytics, tableau`
- Missing keywords: `airflow, kubernetes, terraform`

## Python API Usage

```python
from utils import calculate_match_details

resume = "Python SQL dashboards and analytics"
job = "Python SQL Tableau analytics stakeholder communication"

result = calculate_match_details(resume, job, top_n_keywords=10)
print(result.similarity_score)
print(result.matching_keywords)
print(result.missing_keywords)
```

## Limitations

- TF-IDF is lexical matching, so it does not fully capture semantic similarity.
- Results depend on text quality and keyword phrasing in both inputs.
- This project is intentionally lightweight and does not include model serving or persistence.

## Portfolio Notes

This project is intentionally minimal and production-minded:

- Simple, testable utility functions
- Typed result object (`MatchResult`) for clear API contracts
- Backward-compatible helper (`calculate_similarity`) for incremental migration
