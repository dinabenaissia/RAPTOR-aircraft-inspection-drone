"""3D view of the planned mission: the aircraft in volume + the drone route at its real altitudes.
Run AFTER run_simulation.py (it reads mission.json)."""
import json, os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from aircraft import build_aircraft
from planner import OBSTACLES

OUT = os.path.dirname(os.path.abspath(__file__))
wps = json.load(open(os.path.join(OUT, "mission.json")))["waypoints"]
body, engines = build_aircraft()

def prism(poly, z0, z1, color, alpha=0.9):
    """Turn a flat 2D shape into a 3D block between heights z0 and z1."""
    pts = list(poly.exterior.coords)[:-1]
    faces = [[(x, y, z0) for x, y in pts], [(x, y, z1) for x, y in pts]]
    for (xa, ya), (xb, yb) in zip(pts, pts[1:] + pts[:1]):
        faces.append([(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)])
    return Poly3DCollection(faces, facecolor=color, edgecolor="#3d4852", linewidths=0.3, alpha=alpha)

def view(elev, azim, filename):
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(projection="3d")
    # Aircraft: wings/tail as a thin slab at ~3 m, fuselage as a block, engines below the wings
    for g in getattr(body, "geoms", [body]):
        ax.add_collection3d(prism(g, 2.8, 3.3, "#b8c2cc"))
    from shapely.geometry import box
    ax.add_collection3d(prism(box(1.5, -2, 36, 2), 1.5, 5.5, "#9aa5b1"))          # fuselage
    for e in engines.values():
        ax.add_collection3d(prism(e, 1.2, 2.8, "#6b7785"))                         # engines
    fin = [[(31, 0, 5.5), (37.6, 0, 5.5), (37.6, 0, 11.8), (35.5, 0, 11.8)]]       # tail fin (11.8 m)
    ax.add_collection3d(Poly3DCollection(fin, facecolor="#8a96a3", edgecolor="#3d4852", linewidths=0.5))
    for o in OBSTACLES:
        ax.add_collection3d(prism(o, 0, 3.0, "#8c564b"))                           # ground vehicle

    side = [w for w in wps if w["pass"] in ("takeoff", "side")]
    top = [w for w in wps if w["pass"] == "top"]
    climb = [side[-1], top[0]]          # climb from the side pass to the top pass
    descent = [top[-1], wps[-1]]        # return and landing at home
    for seg, c, lab in [(side, "#2ca02c", "side pass (3 m)"), (top, "#9467bd", "top pass (14.8 m)"),
                        (climb, "#ff7f0e", "climb / descent"), (descent, "#ff7f0e", None)]:
        ax.plot([w["x"] for w in seg], [w["y"] for w in seg], [w["z"] for w in seg], color=c, lw=1.6, label=lab)
    for prio, c in {"high": "#d62728", "medium": "#1f77b4"}.items():
        pts = [w for w in wps if w["photo"] and w["priority"] == prio]
        ax.scatter([w["x"] for w in pts], [w["y"] for w in pts], [w["z"] for w in pts], s=8, color=c,
                   depthshade=False, label=f"photo - {prio}")
    ax.set_xlim(-10, 42); ax.set_ylim(-24, 24); ax.set_zlim(0, 18)
    ax.set_box_aspect((52, 48, 18))
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("altitude (m)")
    ax.view_init(elev=elev, azim=azim)
    ax.set_title("RAPTOR - 3D view of the inspection mission")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(os.path.join(OUT, filename), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved simulation/" + filename)

view(28, -60, "mission_3d.png")         # 3/4 view from the front-left
view(12, -100, "mission_3d_side.png")    # low side view: shows the two altitudes clearly
