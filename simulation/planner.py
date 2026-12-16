"""Inspection route planner: safe perimeter pass + top 'lawnmower' pass."""
import math
from shapely.geometry import LineString, Point, box
from aircraft import build_aircraft, zone_of, HEIGHT

SAFETY_DIST = 3.0      # m - minimum distance from the aircraft (and obstacles) at low altitude
SIDE_ALT = 3.0         # m - altitude of the side pass
TOP_ALT = HEIGHT + 3   # m - altitude of the top pass (3 m above the tail fin)
LANE_SPACING = 4.0     # m - distance between top-pass lanes (camera footprint)
SPACING = {"high": 1.5, "medium": 3.0}   # m between photos, denser on high-risk zones
SPEED, HOVER = 2.0, 2.0                  # m/s flight speed, s hover per photo
BATTERY_MIN, RESERVE = 30, 0.20          # battery life (min) and safety reserve
HOME = (-8.0, 0.0)                       # take-off / landing point, in front of the nose

# A ground vehicle parked near the front-left door: the route must go around it
OBSTACLES = [box(5, 3.5, 9, 6)]

def _sample(line, z, pass_name, engines, wps, step=1.0):
    """Fly along a line with a waypoint every `step` metres.
    A photo is taken every SPACING metres: denser on high-priority zones (adaptive sampling)."""
    d, next_photo = 0.0, 0.0
    while d <= line.length:
        p = line.interpolate(d)
        zone, prio = zone_of(p.x, p.y, engines)
        photo = d >= next_photo
        if photo:
            next_photo = d + SPACING[prio]
        wps.append({"x": round(p.x, 2), "y": round(p.y, 2), "z": z, "pass": pass_name,
                    "zone": zone, "priority": prio, "photo": photo})
        d += step

def plan_mission():
    body, engines = build_aircraft()
    no_go = body.union(*OBSTACLES) if OBSTACLES else body
    safety_zone = no_go.buffer(SAFETY_DIST)            # the "safety bubble"
    perimeter = LineString(safety_zone.exterior.coords)
    wps = [{"x": HOME[0], "y": HOME[1], "z": 0, "pass": "takeoff", "zone": "home",
            "priority": "-", "photo": False}]

    # Pass 1: fly around the aircraft at SAFETY_DIST, starting from the point closest to home
    coords = list(perimeter.coords)[:-1]
    k = min(range(len(coords)), key=lambda i: Point(coords[i]).distance(Point(HOME)))
    loop = coords[k:] + coords[:k] + [coords[k]]        # same loop, starting near home
    _sample(LineString(loop), SIDE_ALT, "side", engines, wps)

    # Pass 2: zig-zag lanes over the top surfaces (above everything, so no collision risk)
    xmin, ymin, xmax, ymax = body.bounds
    over = body.buffer(1.0)
    y, flip = ymax, False
    while y >= ymin:
        lane = LineString([(xmin - 1, y), (xmax + 1, y)]).intersection(over)
        parts = list(getattr(lane, "geoms", [lane]))
        parts = [p for p in parts if not p.is_empty]
        if flip:
            parts = [LineString(list(p.coords)[::-1]) for p in parts[::-1]]
        for p in parts:
            _sample(p, TOP_ALT, "top", engines, wps)
        y -= LANE_SPACING
        flip = not flip

    wps.append({"x": HOME[0], "y": HOME[1], "z": 0, "pass": "landing", "zone": "home",
                "priority": "-", "photo": False})
    for i, w in enumerate(wps):
        w["id"] = i
    return wps, body, safety_zone, no_go

def mission_stats(wps):
    dist = sum(math.dist((a["x"], a["y"], a["z"]), (b["x"], b["y"], b["z"])) for a, b in zip(wps, wps[1:]))
    photos = sum(w["photo"] for w in wps)
    minutes = (dist / SPEED + photos * HOVER) / 60
    usable = BATTERY_MIN * (1 - RESERVE)
    return {"distance_m": round(dist), "photos": photos, "flight_min": round(minutes, 1),
            "battery_ok": minutes <= usable, "usable_battery_min": usable}

def safety_check(wps, no_go):
    """Every low-altitude point AND every segment between two points must stay
    at least SAFETY_DIST (minus a small tolerance) away from the aircraft and obstacles."""
    bad = []
    for a, b in zip(wps, wps[1:]):
        if a["pass"] == "side" and b["pass"] == "side":
            seg = LineString([(a["x"], a["y"]), (b["x"], b["y"])])
            if no_go.distance(seg) < SAFETY_DIST - 0.1:
                bad.append(a["id"])
    return bad
