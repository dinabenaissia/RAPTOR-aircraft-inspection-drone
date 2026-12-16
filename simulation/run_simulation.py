"""Plan the inspection mission, check it, draw it, animate it and export it."""
import json, os
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from planner import plan_mission, mission_stats, safety_check, OBSTACLES, HOME

OUT = os.path.dirname(os.path.abspath(__file__))
COLORS = {"high": "#d62728", "medium": "#1f77b4"}

wps, body, safety_zone, no_go = plan_mission()
stats = mission_stats(wps)
bad = safety_check(wps, no_go)

print("Waypoints:", len(wps), "| photos:", stats["photos"], "| distance:", stats["distance_m"], "m")
print("Estimated flight time:", stats["flight_min"], "min  (usable battery:", stats["usable_battery_min"], "min)")
print("Battery OK" if stats["battery_ok"] else "WARNING: mission too long for one battery")
print("Safety check passed" if not bad else f"SAFETY VIOLATION at waypoints {bad}")

with open(os.path.join(OUT, "mission.json"), "w") as f:
    json.dump({"stats": stats, "waypoints": wps}, f, indent=2)
print("Mission saved to simulation/mission.json")

def draw_base(ax):
    ax.fill(*safety_zone.exterior.xy, color="#ffcc00", alpha=0.12, label="safety bubble (3 m)")
    for g in getattr(body, "geoms", [body]):
        ax.fill(*g.exterior.xy, color="#9aa5b1", ec="#3d4852", lw=1.2)
    for o in OBSTACLES:
        ax.fill(*o.exterior.xy, color="#8c564b", alpha=0.8, label="ground vehicle")
    ax.plot(*HOME, marker="s", color="black", ms=8, label="home")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")

# Static overview (for the slides)
fig, ax = plt.subplots(figsize=(11, 9))
draw_base(ax)
side = [w for w in wps if w["pass"] in ("takeoff", "side")]
top = [w for w in wps if w["pass"] == "top"]
ax.plot([w["x"] for w in side], [w["y"] for w in side], "-", color="#2ca02c", lw=1.5, label="side pass (3 m alt.)")
ax.plot([w["x"] for w in top], [w["y"] for w in top], "-", color="#9467bd", lw=1, alpha=0.7, label="top pass (14.8 m alt.)")
for prio, c in COLORS.items():
    pts = [w for w in wps if w["photo"] and w["priority"] == prio]
    ax.scatter([w["x"] for w in pts], [w["y"] for w in pts], s=10, color=c, zorder=3, label=f"photo - {prio} priority")
ax.set_title(f"RAPTOR inspection mission - {stats['photos']} photos, {stats['distance_m']} m, ~{stats['flight_min']} min")
ax.legend(loc="lower left", fontsize=8)
fig.savefig(os.path.join(OUT, "mission_overview.png"), dpi=150, bbox_inches="tight")
print("Overview saved to simulation/mission_overview.png")

# Animation (GIF)
fig, ax = plt.subplots(figsize=(9, 7.5))
draw_base(ax)
ax.plot([w["x"] for w in wps], [w["y"] for w in wps], "-", color="grey", lw=0.5, alpha=0.4)
trail, = ax.plot([], [], "-", color="#2ca02c", lw=1.5)        # side pass
trail_top, = ax.plot([], [], "-", color="#9467bd", lw=1.2)  # top pass
drone, = ax.plot([], [], marker="o", color="black", ms=9)
shots = ax.scatter([], [], s=12)
info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=9, family="monospace",
               bbox=dict(boxstyle="round", fc="white", alpha=0.85))

def update(i):
    w = wps[i]
    done_side = [p for p in wps[:i + 1] if p["pass"] in ("takeoff", "side")]
    done_top = [p for p in wps[:i + 1] if p["pass"] in ("top", "landing")]
    trail.set_data([p["x"] for p in done_side], [p["y"] for p in done_side])
    trail_top.set_data([p["x"] for p in done_top], [p["y"] for p in done_top])
    drone.set_data([w["x"]], [w["y"]])
    taken = [p for p in wps[:i + 1] if p["photo"]]
    if taken:
        shots.set_offsets([[p["x"], p["y"]] for p in taken])
        shots.set_color([COLORS[p["priority"]] for p in taken])
    info.set_text(f"waypoint {w['id']:>3}/{len(wps) - 1}\npass     {w['pass']}\nzone     {w['zone']}\n"
                  f"altitude {w['z']:.1f} m\nphotos   {len(taken)}")
    return trail, trail_top, drone, shots, info

frames = list(range(0, len(wps), 3)) + [len(wps) - 1]   # 1 frame every 3 waypoints
anim = FuncAnimation(fig, update, frames=frames, interval=60)
anim.save(os.path.join(OUT, "mission.gif"), writer=PillowWriter(fps=15))
print("Animation saved to simulation/mission.gif")
