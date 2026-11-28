from src.preprocessing import clean_text

def test_html_and_url_removal():
    result = clean_text("<b>GREAT</b> film! https://example.com")
    assert "great" in result
    assert "example" not in result

def test_negation_is_not_deleted_by_clean_text():
    result = clean_text("This was not a good movie.")
    assert "not" in result
