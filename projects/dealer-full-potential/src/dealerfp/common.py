"""Shared paths, config loading and geographic helpers."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "settings.yaml"
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REFERENCE = ROOT / "data" / "reference"
OUTPUTS = ROOT / "outputs"

CLIENT = "Altamira Building Products"  # fictional manufacturer using the tool
CLIENT_BRAND = "Altamira"


@lru_cache
def load_config() -> dict:
    with open(CONFIG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache
def load_geojson() -> dict:
    with open(REFERENCE / "provinces.geojson", encoding="utf-8") as fh:
        return json.load(fh)


def polygons(feature: dict) -> list[list[tuple[float, float]]]:
    """Outer rings of a (Multi)Polygon feature as lists of (lon, lat)."""
    geom = feature["geometry"]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    return [[tuple(pt) for pt in poly[0]] for poly in polys]


def ring_area_centroid(ring):
    a = cx = cy = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        cross = x1 * y2 - x2 * y1
        a += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    a *= 0.5
    if abs(a) < 1e-12:
        return 0.0, ring[0]
    return abs(a), (cx / (6 * a), cy / (6 * a))


def centroid(feature: dict) -> tuple[float, float]:
    """Area-weighted centroid (lon, lat) of the largest polygons."""
    parts = [ring_area_centroid(r) for r in polygons(feature)]
    tot = sum(a for a, _ in parts)
    lon = sum(a * c[0] for a, c in parts) / tot
    lat = sum(a * c[1] for a, c in parts) / tot
    return lon, lat


def point_in_ring(lon: float, lat: float, ring) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > lat) != (y2 > lat):
            xin = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < xin:
                inside = not inside
    return inside


def point_in_feature(lon: float, lat: float, feature: dict) -> bool:
    return any(point_in_ring(lon, lat, r) for r in polygons(feature))


def haversine_km(lon1, lat1, lon2, lat2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def distance_to_feature_km(lon: float, lat: float, feature: dict) -> float:
    """0 if the point is inside the region, else distance to the nearest
    boundary segment (approximated on a local equirectangular plane)."""
    if point_in_feature(lon, lat, feature):
        return 0.0
    kx = 111.32 * math.cos(math.radians(lat))
    ky = 110.57
    best = float("inf")
    for ring in polygons(feature):
        for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
            ax, ay = (x1 - lon) * kx, (y1 - lat) * ky
            bx, by = (x2 - lon) * kx, (y2 - lat) * ky
            dx, dy = bx - ax, by - ay
            seg = dx * dx + dy * dy
            t = 0.0 if seg == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / seg))
            px, py = ax + t * dx, ay + t * dy
            best = min(best, math.hypot(px, py))
    return best
