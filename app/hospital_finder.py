"""
Hospital Finder — Overpass API (OpenStreetMap) for hospital/clinic search.

  geocode_city()              → Nominatim  (city name → lat/lon)
  find_hospitals()            → Overpass API (lat/lon → nearby facilities)
  get_hospitals_for_city()    → public wrapper (city name)
  get_hospitals_for_coords()  → public wrapper (GPS coordinates)
  get_google_maps_url()       → build a Google Maps search URL for a facility

Return format for each hospital dict:
  {name, distance_km, address, phone, type, lat, lon}
"""

from __future__ import annotations
import math
import time
import requests
import streamlit as st
from app.logger import logger


# ── Google Maps URL helper ────────────────────────────────────────────────────
def get_google_maps_url(lat: float, lon: float, name: str = "") -> str:
    """Return a Google Maps search URL for the given coordinates/name."""
    from urllib.parse import quote
    if name:
        return f"https://www.google.com/maps/search/{quote(name)}/@{lat},{lon},15z"
    return f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"

# ── Constants ────────────────────────────────────────────────────────────────
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL  = "https://overpass-api.de/api/interpreter"

HEADERS = {
    "User-Agent": "StrokeGuard-AI/1.0 (academic research; contact: strokeguard@example.com)"
}

_OVERPASS_QUERY_TEMPLATE = """
[out:json][timeout:{timeout}];
(
  node["amenity"="hospital"](around:{radius},{lat},{lon});
  way ["amenity"="hospital"](around:{radius},{lat},{lon});
  node["amenity"="clinic"](around:{radius},{lat},{lon});
  way ["amenity"="clinic"](around:{radius},{lat},{lon});
  node["amenity"="doctors"](around:{radius},{lat},{lon});
  way ["amenity"="doctors"](around:{radius},{lat},{lon});
  node["healthcare"](around:{radius},{lat},{lon});
  way ["healthcare"](around:{radius},{lat},{lon});
);
out center tags;
"""


# ── Haversine distance ────────────────────────────────────────────────────────
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.asin(math.sqrt(min(a, 1.0)))


# ── Hardcoded fallback for common Indian cities (used if Nominatim is blocked) ─
_CITY_FALLBACK: dict[str, tuple[float, float]] = {
    "chennai": (13.0827, 80.2707), "mumbai": (19.0760, 72.8777),
    "bangalore": (12.9716, 77.5946), "bengaluru": (12.9716, 77.5946),
    "delhi": (28.6139, 77.2090), "new delhi": (28.6139, 77.2090),
    "hyderabad": (17.3850, 78.4867), "kolkata": (22.5726, 88.3639),
    "pune": (18.5204, 73.8567), "ahmedabad": (23.0225, 72.5714),
    "jaipur": (26.9124, 75.7873), "lucknow": (26.8467, 80.9462),
    "surat": (21.1702, 72.8311), "kanpur": (26.4499, 80.3319),
    "nagpur": (21.1458, 79.0882), "indore": (22.7196, 75.8577),
    "bhopal": (23.2599, 77.4126), "coimbatore": (11.0168, 76.9558),
    "kochi": (9.9312, 76.2673), "trivandrum": (8.5241, 76.9366),
    "thiruvananthapuram": (8.5241, 76.9366), "visakhapatnam": (17.6868, 83.2185),
    "patna": (25.5941, 85.1376), "chandigarh": (30.7333, 76.7794),
    "guwahati": (26.1445, 91.7362), "bhubaneswar": (20.2961, 85.8245),
    "vadodara": (22.3072, 73.1812), "madurai": (9.9252, 78.1198),
    "nashik": (20.0112, 73.7903), "agra": (27.1767, 78.0081),
}

# ── Nominatim geocoder (city → lat/lon) ──────────────────────────────────────
def geocode_city(city: str) -> 'tuple[float, float] | None':
    """Returns (lat, lon) for a city name using Nominatim, or None on failure."""
    # 1. Try hardcoded fallback first (instant, reliable)
    city_key = city.strip().lower()
    if city_key in _CITY_FALLBACK:
        logger.info(f"Hospital Finder: Using hardcoded coords for '{city}'.")
        return _CITY_FALLBACK[city_key]

    logger.info(f"Hospital Finder: Geocoding city '{city}' via Nominatim...")
    # 2. Try Nominatim
    try:
        resp = requests.get(
            NOMINATIM_URL,
            params={"q": city, "format": "json", "limit": 1},
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        if data:
            return float(data[0]["lat"]), float(data[0]["lon"])
    except Exception as e:
        logger.warning(f"Hospital Finder: Nominatim failed for '{city}': {e}. Trying Photon...")

    # 3. Fallback to Photon (komoot) — also free, no key needed
    try:
        resp2 = requests.get(
            "https://photon.komoot.io/api/",
            params={"q": city, "limit": 1},
            headers=HEADERS,
            timeout=10,
        )
        resp2.raise_for_status()
        features = resp2.json().get("features", [])
        if features:
            coords = features[0]["geometry"]["coordinates"]  # [lon, lat]
            return float(coords[1]), float(coords[0])
    except Exception as e2:
        logger.error(f"Hospital Finder: Photon also failed for '{city}': {e2}", exc_info=True)

    return None


# ── Overpass hospital search ──────────────────────────────────────────────────
def _overpass_request(lat: float, lon: float, radius_m: int,
                      timeout: int = 25, retries: int = 3) -> 'list[dict]':
    """
    Query Overpass API for medical facilities within radius_m metres.
    Returns the list of raw 'elements' from the JSON response.
    Retries up to `retries` times with exponential back-off on failure.
    """
    query = _OVERPASS_QUERY_TEMPLATE.format(
        lat=lat, lon=lon, radius=radius_m, timeout=timeout
    )
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(
                OVERPASS_URL,
                data={"data": query},
                headers=HEADERS,
                timeout=timeout + 5,        # HTTP timeout > query timeout
            )
            resp.raise_for_status()
            elements = resp.json().get("elements", [])
            logger.info(f"Hospital Finder: Overpass returned {len(elements)} raw elements for attempt {attempt}.")
            return elements
        except requests.exceptions.Timeout:
            logger.warning(f"Hospital Finder: Overpass request timed out (attempt {attempt}/{retries}). Retrying...")
            if attempt == retries:
                return []
            time.sleep(2 ** attempt)        # 2s, 4s back-off
        except Exception as e:
            logger.warning(f"Hospital Finder: Overpass request failed (attempt {attempt}/{retries}): {e}. Retrying...")
            if attempt == retries:
                return []
            time.sleep(2 ** attempt)
    return []


def _parse_element(el: dict, ref_lat: float, ref_lon: float) -> 'dict | None':
    """
    Convert a single Overpass element to our hospital dict.
    Returns None if the element lacks a usable name or coordinates.
    """
    tags = el.get("tags", {})

    # Resolve coordinates — nodes have lat/lon directly; ways have a 'center'
    if el.get("type") == "node":
        elat = el.get("lat")
        elon = el.get("lon")
    else:
        center = el.get("center", {})
        elat = center.get("lat")
        elon = center.get("lon")

    if elat is None or elon is None:
        return None

    try:
        elat, elon = float(elat), float(elon)
    except (TypeError, ValueError):
        return None

    # Name — skip unnamed facilities
    name = (tags.get("name")
            or tags.get("name:en")
            or tags.get("official_name")
            or "").strip()
    if not name:
        return None

    # Distance
    dist_km = haversine_km(ref_lat, ref_lon, elat, elon)

    # Address — compose from OSM addr:* tags if present
    addr_parts = [
        tags.get("addr:housenumber", ""),
        tags.get("addr:street", ""),
        tags.get("addr:suburb", ""),
        tags.get("addr:city", ""),
    ]
    address = ", ".join(p for p in addr_parts if p).strip(", ") or "Address not available"

    # Phone
    phone = (tags.get("phone")
             or tags.get("contact:phone")
             or tags.get("mobile")
             or "N/A")

    # Facility type
    amenity    = tags.get("amenity", "")
    healthcare = tags.get("healthcare", "")
    if amenity == "hospital" or healthcare == "hospital":
        fac_type = "Hospital"
    elif amenity == "clinic" or healthcare == "clinic":
        fac_type = "Clinic"
    elif amenity == "doctors" or healthcare == "doctor":
        fac_type = "Doctor"
    elif healthcare:
        fac_type = healthcare.replace("_", " ").title()
    else:
        fac_type = amenity.replace("_", " ").title() or "Healthcare"

    return {
        "name":         name,
        "distance_km":  round(dist_km, 2),
        "address":      address,
        "phone":        phone,
        "type":         fac_type,
        "lat":          elat,
        "lon":          elon,
    }


def find_hospitals(lat: float, lon: float, radius_km: float = 8.0,
                   max_results: int = 8) -> 'list[dict]':
    """
    Search for medical facilities near (lat, lon) using the Overpass API.

    Args:
        lat, lon     : Centre coordinates.
        radius_km    : Search radius in kilometres (converted to metres internally).
        max_results  : Maximum number of results to return.

    Returns:
        List of hospital dicts sorted by distance, deduplicated by name.
        Return format: {name, distance_km, address, phone, type, lat, lon}
    """
    radius_m = int(radius_km * 1000)
    logger.info(f"Hospital Finder: Searching Overpass API for hospitals within {radius_km}km of ({lat:.4f}, {lon:.4f}).")
    elements = _overpass_request(lat, lon, radius_m)

    facilities: list[dict] = []
    seen_names: set[str] = set()

    for el in elements:
        parsed = _parse_element(el, lat, lon)
        if parsed is None:
            continue
        key = parsed["name"].lower().strip()
        if key in seen_names:
            continue
        seen_names.add(key)
        facilities.append(parsed)

    # Sort by distance and return top N
    facilities.sort(key=lambda h: h["distance_km"])
    results = facilities[:max_results]
    logger.info(f"Hospital Finder: Found and parsed {len(results)} unique facilities within {radius_km}km.")
    return results


# ── Public wrappers (signatures unchanged — app.py calls these) ──────────────
@st.cache_data(ttl=3600, show_spinner=False)
def get_hospitals_for_city(city: str) -> dict:
    """Geocode city with Nominatim, then find hospitals via Overpass."""
    coords = geocode_city(city)
    if coords is None:
        return {
            "error": f"Could not find '{city}'. Try a more specific city name.",
            "hospitals": [],
        }
    lat, lon = coords
    time.sleep(1)   # Nominatim fair-use: 1 sec between requests

    hospitals = find_hospitals(lat, lon, radius_km=8.0)
    if not hospitals:
        hospitals = find_hospitals(lat, lon, radius_km=15.0)

    if not hospitals:
        return {
            "error": (f"No hospitals found near '{city}'. "
                      "The area may have limited OpenStreetMap data."),
            "hospitals": [],
            "lat": lat,
            "lon": lon,
        }
    return {"hospitals": hospitals, "lat": lat, "lon": lon, "error": None}


@st.cache_data(ttl=3600, show_spinner=False)
def get_hospitals_for_coords(lat: float, lon: float) -> dict:
    """Find hospitals near GPS coordinates using Overpass."""
    hospitals = find_hospitals(lat, lon, radius_km=8.0)
    if not hospitals:
        hospitals = find_hospitals(lat, lon, radius_km=15.0)

    if not hospitals:
        return {
            "error": ("No hospitals found within 15 km of your location. "
                      "Try searching by city name instead."),
            "hospitals": [],
        }
    return {"hospitals": hospitals, "lat": lat, "lon": lon, "error": None}
