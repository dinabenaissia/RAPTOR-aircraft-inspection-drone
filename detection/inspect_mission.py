"""RAPTOR - Step 4: connect the drone mission and the defect detection model.

For each photo point of the mission, the drone's camera image goes through the YOLO model.
Each detected defect gets: a confidence status, a severity (with the reasons), the aircraft
zone, and a position on the aircraft. Results are saved as JSON + images + a defect map.

Simulated camera: we can't photograph the simulated aircraft, so a damage scenario is created:
N photo points (chosen at random) receive a real image from the held-out TEST set; the other
photo points are treated as clean surface.
"""
import argparse, glob, json, os, random, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "simulation")):   # find aircraft.py / planner.py
    sys.path.insert(0, os.path.abspath(p))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from shapely.geometry import Point
from shapely.ops import nearest_points
from aircraft import build_aircraft

LEVELS = ["low", "medium", "high", "critical"]
BASE_SEVERITY = {"crack": "high", "corrosion": "high", "dent": "medium"}   # rules from Step 1.2
LARGE_AREA = 0.15          # a box covering more than 15% of the image = large defect
FOOTPRINT = 1.5            # metres of aircraft surface seen by one photo (for placing defects)

def severity_of(cls, zone, zone_priority, area):
    """Severity = base level of the defect type, +1 if on a high-risk zone, +1 if large."""
    level = LEVELS.index(BASE_SEVERITY.get(cls, "medium"))
    reasons = [f"base: {cls} = {LEVELS[level]}"]
    if zone_priority == "high":
        level += 1
        reasons.append(f"location: {zone} is a high-risk zone (+1)")
    if area > LARGE_AREA:
        level += 1
        reasons.append(f"size: large defect ({area:.0%} of the image) (+1)")
    level = min(level, len(LEVELS) - 1)
    return LEVELS[level], reasons

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to best.pt")
    ap.add_argument("--images", required=True, help="folder of TEST images")
    ap.add_argument("--mission", required=True, help="path to mission.json")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--n", type=int, default=15, help="photo points that receive a defect image")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conf_confirm", type=float, default=0.25, help="confirmed above this")
    ap.add_argument("--conf_min", type=float, default=0.05, help="ignored below this")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.model)
    body, _ = build_aircraft()
    mission = json.load(open(a.mission))["waypoints"]
    photo_wps = [w for w in mission if w["photo"]]
    images = sorted(glob.glob(os.path.join(a.images, "*.jpg")) + glob.glob(os.path.join(a.images, "*.png")))
    if not images:
        sys.exit(f"No images found in {a.images}")

    random.seed(a.seed)
    n = min(a.n, len(photo_wps), len(images))
    scenario = list(zip(random.sample(photo_wps, n), random.sample(images, n)))
    scenario.sort(key=lambda t: t[0]["id"])          # in flight order

    for sub in ("annotated", "crops"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)

    defects = []
    for wp, img_path in scenario:
        res = model.predict(img_path, conf=a.conf_min, verbose=False)[0]
        names = model.names
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        shot = f"wp{wp['id']:03d}.jpg"
        Image.fromarray(res.plot()[..., ::-1]).save(os.path.join(a.out, "annotated", shot))

        # where the camera points on the aircraft = closest point of the aircraft to the drone
        surf = nearest_points(body, Point(wp["x"], wp["y"]))[0]
        for cls_id, conf, (x1, y1, x2, y2) in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(),
                                                  res.boxes.xyxyn.tolist()):
            cls = names[int(cls_id)].lower()
            area = (x2 - x1) * (y2 - y1)
            sev, reasons = severity_of(cls, wp["zone"], wp["priority"], area)
            did = len(defects) + 1
            crop = img.crop((max(0, x1 - .05) * W, max(0, y1 - .05) * H, min(1, x2 + .05) * W, min(1, y2 + .05) * H))
            crop_name = f"defect{did:03d}_{cls}.jpg"
            crop.save(os.path.join(a.out, "crops", crop_name))
            cx, cy = (x1 + x2) / 2 - 0.5, (y1 + y2) / 2 - 0.5
            defects.append({
                "id": did, "class": cls, "confidence": round(conf, 3),
                "status": "confirmed" if conf >= a.conf_confirm else "to verify",
                "severity": sev, "reasons": reasons,
                "zone": wp["zone"], "zone_priority": wp["priority"],
                "waypoint": wp["id"], "drone_position": [wp["x"], wp["y"], wp["z"]], "pass": wp["pass"],
                "aircraft_position": [round(surf.x + cx * FOOTPRINT, 2), round(surf.y - cy * FOOTPRINT, 2)],
                "box_area": round(area, 3), "source_image": os.path.basename(img_path),
                "annotated_image": f"annotated/{shot}", "crop": f"crops/{crop_name}"})

    summary = {"photos_taken": len(photo_wps), "photos_with_damage_scenario": n,
               "defects_found": len(defects),
               "by_class": dict(Counter(d["class"] for d in defects)),
               "by_severity": {l: sum(d["severity"] == l for d in defects) for l in LEVELS[::-1]},
               "by_status": dict(Counter(d["status"] for d in defects))}
    json.dump({"summary": summary, "defects": defects},
              open(os.path.join(a.out, "inspection_results.json"), "w"), indent=2)
    draw_map(body, mission, defects, summary, os.path.join(a.out, "defect_map.png"))

    print(json.dumps(summary, indent=2))
    print(f"Saved inspection_results.json, defect_map.png, {len(defects)} crops and {n} annotated images in {a.out}")

def draw_map(body, mission, defects, summary, path):
    SEV_COLOR = {"critical": "#7f0000", "high": "#d62728", "medium": "#ff7f0e", "low": "#e6b800"}
    MARK = {"crack": "X", "dent": "o", "corrosion": "s"}
    fig, ax = plt.subplots(figsize=(11, 9))
    for g in getattr(body, "geoms", [body]):
        ax.fill(*g.exterior.xy, color="#d5dbe1", ec="#3d4852", lw=1.2)
    ax.plot([w["x"] for w in mission], [w["y"] for w in mission], "-", color="grey", lw=0.5, alpha=0.35)
    for d in sorted(defects, key=lambda d: LEVELS.index(d["severity"])):
        x, y = d["aircraft_position"]
        c, m = SEV_COLOR[d["severity"]], MARK.get(d["class"], "o")
        filled = d["status"] == "confirmed"
        ax.scatter(x, y, s=130, marker=m, facecolor=c if filled else "white", edgecolor=c, linewidths=2, zorder=4)
        ax.annotate(str(d["id"]), (x, y), xytext=(6, 6), textcoords="offset points", fontsize=8, zorder=5)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, ls="", color="#3d4852", markersize=9, label=c) for c, m in MARK.items()]
    handles += [Line2D([], [], marker="o", ls="", color=col, markersize=9, label=f"severity: {s}") for s, col in SEV_COLOR.items()]
    handles += [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#3d4852",
                       markersize=9, label="hollow = to verify")]
    ax.legend(handles=handles, loc="lower left", fontsize=8)
    sev = summary["by_severity"]
    ax.set_title(f"RAPTOR defect map - {summary['defects_found']} defects "
                 f"({sev['critical']} critical, {sev['high']} high, {sev['medium']} medium, {sev['low']} low)")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    main()
