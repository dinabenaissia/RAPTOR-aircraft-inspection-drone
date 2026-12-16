"""Simplified top view of an Airbus A320 parked on the apron.
Units: metres. x = along the fuselage (nose at x=0), y = sideways (left wing y>0).
"""
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

LENGTH, WINGSPAN, HEIGHT = 37.6, 35.8, 11.8   # real A320 dimensions (m)

def build_aircraft():
    fuselage = Polygon([(0, 0), (1.5, 1.6), (3.5, 2.0), (33, 2.0), (37.6, 0.6),
                        (37.6, -0.6), (33, -2.0), (3.5, -2.0), (1.5, -1.6)])
    left_wing = Polygon([(13, 2), (20.5, 17.9), (22, 17.9), (19.5, 2)])
    right_wing = Polygon([(13, -2), (20.5, -17.9), (22, -17.9), (19.5, -2)])
    left_tail = Polygon([(31, 1.5), (34.5, 6.2), (35.8, 6.2), (35.5, 1.5)])
    right_tail = Polygon([(31, -1.5), (34.5, -6.2), (35.8, -6.2), (35.5, -1.5)])
    engines = {"engine_left": box(10, 4.7, 14.5, 6.8), "engine_right": box(10, -6.8, 14.5, -4.7)}
    body = unary_union([fuselage, left_wing, right_wing, left_tail, right_tail, *engines.values()])
    return body, engines

# Zones and their inspection priority (high-risk areas first)
PRIORITY = {"nose": "high", "wing_root": "high", "engine": "high",
            "fuselage": "medium", "wing": "medium", "tail": "medium"}

def zone_of(x, y, engines):
    """Name the aircraft zone closest to a point, e.g. 'wing_root_left'."""
    side = "left" if y >= 0 else "right"
    for name, eng in engines.items():
        if eng.buffer(3.5).contains(Polygon([(x, y), (x + 0.01, y), (x, y + 0.01)])):
            return name, PRIORITY["engine"]
    if x < 6:
        return "nose", PRIORITY["nose"]
    if x > 30:
        return f"tail_{side}", PRIORITY["tail"]
    if 12 < x < 23 and abs(y) < 7:
        return f"wing_root_{side}", PRIORITY["wing_root"]
    if 12 < x < 25 and abs(y) >= 7:
        return f"wing_{side}", PRIORITY["wing"]
    return f"fuselage_{side}", PRIORITY["fuselage"]
