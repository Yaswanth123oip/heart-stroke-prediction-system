import sys
import pytest
sys.path.insert(0, '.')
from app.hospital_finder import get_hospitals_for_city, get_hospitals_for_coords

def test_hospital_search_chennai():
    result = get_hospitals_for_city("Chennai")
    assert result.get("error") is None, f"Expected no error, got {result.get('error')}"
    hospitals = result.get("hospitals", [])
    assert len(hospitals) > 0, "Expected to find at least one hospital in Chennai"
    # Basic check for hospital structure
    assert "name" in hospitals[0]
    assert "distance_km" in hospitals[0]
