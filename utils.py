"""Utility functions for resume-to-job matching using TF-IDF similarity."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
_MULTISPACE_PATTERN = re.compile(r"\s+")
_MIN_TOKENS = 2


@dataclass(frozen=True)
class MatchResult:
    """Structured response for a resume-to-job matching request."""

    similarity_score: float
    matching_keywords: list[str]
    missing_keywords: list[str]


def _ordered_unique_tokens(text: str, limit: int) -> list[str]:
    """Extract ordered unique tokens with an upper bound."""
    if limit <= 0:
        return []

    seen: set[str] = set()
    tokens: list[str] = []
    for token in text.split():
        if token not in seen:
            seen.add(token)
            tokens.append(token)
        if len(tokens) >= limit:
            break
    return tokens


def _default_match_result(cleaned_job_text: str, top_n_keywords: int) -> MatchResult:
    """Return a safe default result when meaningful vectorization is not possible."""
    return MatchResult(
        similarity_score=0.0,
        matching_keywords=[],
        missing_keywords=_ordered_unique_tokens(cleaned_job_text, top_n_keywords),
    )


def preprocess_text(text: str) -> str:
    """Clean and normalize text for vectorization.

    Steps:
    - lowercasing
    - punctuation/symbol cleanup
    - whitespace normalization
    """
    lowered = text.lower().strip()
    alnum_only = _NON_ALNUM_PATTERN.sub(" ", lowered)
    normalized = _MULTISPACE_PATTERN.sub(" ", alnum_only)
    return normalized.strip()


def _ranked_keywords(vectorizer: TfidfVectorizer, tfidf_row, top_n: int) -> list[str]:
    """Return top-ranked keywords from one TF-IDF row vector."""
    feature_names = vectorizer.get_feature_names_out()
    weights = tfidf_row.toarray().ravel()

    ranked_indices = weights.argsort()[::-1]
    ranked_terms = [
        feature_names[idx] for idx in ranked_indices if weights[idx] > 0
    ]
    return ranked_terms[:top_n]


def calculate_match_details(
    resume_text: str,
    job_text: str,
    top_n_keywords: int = 15,
) -> MatchResult:
    """Compute similarity and keyword overlap between resume and job description.

    Args:
        resume_text: Raw resume content.
        job_text: Raw job description content.
        top_n_keywords: Maximum number of top job keywords to compare.

    Returns:
        MatchResult with similarity score (0-100), matching keywords, and missing keywords.
    """
    cleaned_resume = preprocess_text(resume_text)
    cleaned_job = preprocess_text(job_text)

    top_n = max(0, int(top_n_keywords))
    resume_token_count = len(cleaned_resume.split())
    job_token_count = len(cleaned_job.split())

    if resume_token_count < _MIN_TOKENS or job_token_count < _MIN_TOKENS:
        return _default_match_result(cleaned_job, top_n)

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 1))
    try:
        tfidf_matrix = vectorizer.fit_transform([cleaned_resume, cleaned_job])
    except ValueError:
        return _default_match_result(cleaned_job, top_n)

    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0] * 100

    resume_keywords = _ranked_keywords(vectorizer, tfidf_matrix[0], top_n)
    job_keywords = _ranked_keywords(vectorizer, tfidf_matrix[1], top_n)

    resume_keyword_set = set(resume_keywords)
    matching_keywords = [keyword for keyword in job_keywords if keyword in resume_keyword_set]
    missing_keywords = [keyword for keyword in job_keywords if keyword not in resume_keyword_set]

    return MatchResult(
        similarity_score=round(float(similarity), 2),
        matching_keywords=matching_keywords,
        missing_keywords=missing_keywords,
    )


def calculate_similarity(resume_text: str, job_text: str) -> float:
    """Backward-compatible helper returning only similarity score."""
    return calculate_match_details(resume_text, job_text).similarity_score