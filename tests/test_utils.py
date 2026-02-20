"""Unit tests for text preprocessing and resume matching utilities."""

from utils import calculate_match_details, preprocess_text


def test_preprocess_text_normalizes_case_symbols_and_spaces() -> None:
    raw_text = "  Python, SQL!!!   Data-Analysis\n"
    assert preprocess_text(raw_text) == "python sql data analysis"


def test_calculate_match_details_returns_default_for_empty_resume() -> None:
    result = calculate_match_details("", "Python SQL analytics", top_n_keywords=3)

    assert result.similarity_score == 0.0
    assert result.matching_keywords == []
    assert result.missing_keywords == ["python", "sql", "analytics"]


def test_calculate_match_details_finds_matching_and_missing_keywords() -> None:
    resume = "Python SQL dashboards and analytics experience"
    job = "Python SQL Tableau analytics stakeholder communication"

    result = calculate_match_details(resume, job, top_n_keywords=10)

    assert result.similarity_score > 0
    assert "python" in result.matching_keywords
    assert "sql" in result.matching_keywords
    assert "analytics" in result.matching_keywords
    assert "tableau" in result.missing_keywords
