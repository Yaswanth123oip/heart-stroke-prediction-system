"""Tests for LLM API integration and error handling."""
import sys
import pytest
from unittest.mock import patch, MagicMock
from PIL import Image

sys.path.insert(0, '.')
from app.llm_utils import parse_health_report, get_neurologist_advice

@patch('app.llm_utils._get_api_key', return_value="fake_api_key")
@patch('app.llm_utils._get_model')
def test_parse_health_report_empty_response(mock_get_model, mock_get_key):
    """Ensure an empty response from the vision model returns a graceful error."""
    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.text = ""  # Simulate Empty API text chunk
    mock_model.generate_content.return_value = mock_response
    mock_get_model.return_value = mock_model
    
    img = Image.new('RGB', (10, 10))
    res = parse_health_report(img)
    
    assert "error" in res, "Expected an error dict but got valid result"
    assert "empty" in res["error"].lower(), f"Expected empty response error, got: {res['error']}"

@patch('app.llm_utils._get_api_key', return_value="fake_api_key")
@patch('app.llm_utils._get_model')
def test_parse_health_report_timeout(mock_get_model, mock_get_key):
    """Ensure timeout/deadline exceptions are caught and replaced with a user-friendly message."""
    mock_model = MagicMock()
    # Simulate google.api_core timeout Exception
    mock_model.generate_content.side_effect = Exception("Deadline exceeded fetching content")
    mock_get_model.return_value = mock_model
    
    img = Image.new('RGB', (10, 10))
    res = parse_health_report(img)
    
    assert "error" in res
    assert "timed out" in res["error"].lower()

@patch('app.llm_utils._get_api_key', return_value="fake_api_key")
@patch('app.llm_utils._get_model')
def test_neurologist_advice_rate_limit(mock_get_model, mock_get_key):
    """Ensure quota/Rate Limit exceptions are properly forwarded via the text stream."""
    mock_model = MagicMock()
    mock_model.generate_content.side_effect = Exception("429 Too Many Requests: quota exceeded")
    mock_get_model.return_value = mock_model
    
    generator = get_neurologist_advice({"age": 50}, {"probability": 0.5, "label": "Low", "shap_values": [0.1], "feature_names": ["age"]})
    results = list(generator)
    
    assert len(results) > 0
    full_text = "".join(results).lower()
    assert "too many requests" in full_text or "quota" in full_text

def test_missing_api_key():
    """Ensure missing API key elegantly blocks execution without crashing."""
    with patch('app.llm_utils._get_api_key', return_value=""):
        img = Image.new('RGB', (10, 10))
        res = parse_health_report(img)
        assert "error" in res
        assert "api key is required" in res["error"].lower()
        
        gen = get_neurologist_advice({}, {"probability": 0.5, "label": "Low", "shap_values": [], "feature_names": []})
        results = list(gen)
        assert "not set" in "".join(results).lower()
