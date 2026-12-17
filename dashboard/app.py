"""RAPTOR dashboard - the whole inspection in one page.
Run from the project root:   streamlit run dashboard/app.py"""
import json, os, sys, glob
import pandas as pd
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SIM, RES, DOCS = (os.path.join(ROOT, p) for p in ("simulation", "results", "docs"))
sys.path.insert(0, os.path.join(ROOT, "agent"))

# Detection model scores on the held-out test set (Step 2, raptor_v2) - edit if you retrain
MODEL_SCORES = pd.DataFrame(
    [["all", 0.688, 0.454, 0.475, 0.240], ["crack", 0.886, 0.617, 0.659, 0.363],
     ["dent", 0.655, 0.413, 0.431, 0.175], ["corrosion", 0.522, 0.333, 0.336, 0.182]],
    columns=["class", "precision", "recall", "mAP50", "mAP50-95"])
SEV_ICON = {"critical": "🟥 critical", "high": "🔴 high", "medium": "🟠 medium", "low": "🟡 low"}
LEVELS = ["low", "medium", "high", "critical"]

st.set_page_config(page_title="RAPTOR - Aircraft Inspection", page_icon="✈️", layout="wide")

def load(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None

def show_image(path, caption=None):
    if os.path.exists(path):
        st.image(path, caption=caption, width="stretch")
    else:
        st.info(f"Not found yet: {os.path.relpath(path, ROOT)}")

mission = load(os.path.join(SIM, "mission.json"))
results = load(os.path.join(RES, "inspection_results.json"))
report = load(os.path.join(RES, "report_data.json"))

# ---------- Header ----------
st.title("✈️ RAPTOR - Autonomous Drone Inspection of Aircraft")
st.caption("Airbus A320 - simulated mission - AI defect detection (YOLO26) - maintenance agent with RAG on FAA AC 43.13-1B")

c = st.columns(5)
if mission:
    c[0].metric("Photos taken", mission["stats"]["photos"])
    c[1].metric("Flight time", f"{mission['stats']['flight_min']} min")
if results:
    sev = results["summary"]["by_severity"]
    c[2].metric("Defects found", results["summary"]["defects_found"])
    c[3].metric("Critical / high", f"{sev['critical']} / {sev['high']}")
if report and report["sections"] and "citations_verified" in report["sections"][0]:
    ok = sum(s.get("citations_verified", False) for s in report["sections"])
    c[4].metric("Citations verified", f"{ok}/{len(report['sections'])}")

tabs = st.tabs(["🛩️ Mission", "📍 Defects", "📋 Report", "📖 Ask the manual", "🧠 Detection model"])

# ---------- 1. Mission ----------
with tabs[0]:
    st.subheader("Planned inspection route")
    left, right = st.columns([3, 2])
    with left:
        show_image(os.path.join(SIM, "mission_overview.png"),
                   "Side pass (green, 3 m) + top pass (purple, 14.8 m). Red = high-priority photos.")
    with right:
        show_image(os.path.join(SIM, "mission.gif"), "Simulated flight")
        if mission:
            s = mission["stats"]
            st.markdown(f"""
| Check | Result |
|---|---|
| Waypoints | {len(mission['waypoints'])} |
| Distance | {s['distance_m']} m |
| Photos | {s['photos']} |
| Flight time | {s['flight_min']} min |
| Battery (usable {s['usable_battery_min']} min) | {'✅ OK' if s['battery_ok'] else '⚠️ too long'} |
| Safety bubble | 3 m from aircraft and obstacles |""")
    if os.path.exists(os.path.join(SIM, "mission_3d.png")):
        st.subheader("3D view")
        show_image(os.path.join(SIM, "mission_3d.png"))

# ---------- 2. Defects ----------
with tabs[1]:
    if not results:
        st.warning("No inspection results yet - run Step 4.")
    else:
        st.subheader("Defect map")
        show_image(os.path.join(RES, "defect_map.png"),
                   "Shape = type (X crack, o dent, square corrosion) - colour = severity - hollow = to verify")
        df = pd.DataFrame(results["defects"])
        f1, f2, f3 = st.columns(3)
        sev_f = f1.multiselect("Severity", LEVELS[::-1], default=LEVELS[::-1])
        cls_f = f2.multiselect("Type", sorted(df["class"].unique()), default=sorted(df["class"].unique()))
        sta_f = f3.multiselect("Status", sorted(df["status"].unique()), default=sorted(df["status"].unique()))
        view = df[df.severity.isin(sev_f) & df["class"].isin(cls_f) & df.status.isin(sta_f)].copy()
        view["sev_rank"] = view.severity.map(LEVELS.index)
        view = view.sort_values(["sev_rank", "confidence"], ascending=False)
        st.dataframe(view[["id", "class", "severity", "status", "confidence", "zone", "waypoint"]]
                     .assign(severity=lambda d: d.severity.map(SEV_ICON)),
                     hide_index=True, width="stretch")

        st.subheader("Defect details")
        if len(view):
            pick = st.selectbox("Choose a defect", view["id"].tolist(),
                                format_func=lambda i: f"#{i} - " + " - ".join(
                                    str(df.loc[df.id == i, k].iloc[0]) for k in ("class", "zone", "severity")))
            d = df[df.id == pick].iloc[0]
            a, b, t = st.columns([1, 2, 2])
            with a:
                show_image(os.path.join(RES, d["crop"]), "Close-up")
            with b:
                show_image(os.path.join(RES, d["annotated_image"]), f"Drone photo at waypoint {d['waypoint']}")
            with t:
                st.markdown(f"**{d['class'].capitalize()}** on **{d['zone'].replace('_', ' ')}**")
                st.markdown(f"Severity: **{SEV_ICON[d['severity']]}**  \nConfidence: **{d['confidence']:.2f}** ({d['status']})")
                st.markdown("**Why this severity:**\n" + "\n".join(f"- {r}" for r in d["reasons"]))
                st.caption(f"Drone position: {d['drone_position']} ({d['pass']} pass) - box covers {d['box_area']:.0%} of the photo")

# ---------- 3. Report ----------
with tabs[2]:
    if not report:
        st.warning("No report yet - run Step 5 (python agent/agent.py).")
    else:
        st.subheader("Maintenance report (AI agent)")
        md = os.path.join(RES, "inspection_report.md")
        if os.path.exists(md):
            st.download_button("⬇️ Download the full report (Markdown)", open(md, encoding="utf-8").read(),
                               file_name="RAPTOR_inspection_report.md")
        for i, s in enumerate(report["sections"], 1):
            adv = s.get("advice") or {}
            badge = "✅ citations verified" if s.get("citations_verified") else (
                "⚠️ unverified citations" if "citations_verified" in s else "")
            with st.expander(f"{i}. {SEV_ICON[s['severity']]} - {s['class']} on {s['zone'].replace('_', ' ')} "
                             f"({len(s['defects'])} defect(s)) {badge}", expanded=(i == 1)):
                if adv:
                    st.markdown(f"**Summary:** {adv.get('summary', '')}")
                    st.markdown(f"**Urgency:** {adv.get('urgency', '')}")
                    st.markdown("**Recommended actions:**\n" + "\n".join(
                        f"{k}. {x.get('step', '')} - *{x.get('reference', '')}*"
                        for k, x in enumerate(adv.get("actions", []), 1)))
                    st.markdown(f"**How to confirm:** {adv.get('verification', '')}")
                st.markdown("**Defects:** " + ", ".join(f"#{d['id']} ({d['confidence']:.2f}, {d['status']})"
                                                        for d in s["defects"]))
                st.caption("Manual pages consulted: " + ", ".join(f"Page {r['page']}" for r in s["references"]))
        st.caption("RAPTOR assists inspection; the certified technician makes the final decision.")

# ---------- 4. Ask the manual ----------
with tabs[3]:
    st.subheader("Technician assistant - ask the FAA manual")
    st.caption("Answers come only from FAA AC 43.13-1B (chapters 4-6), with page references that are checked.")
    q = st.text_input("Your question", placeholder="e.g. How should corrosion be removed from aluminum alloy?")
    if st.button("Ask", type="primary") and q:
        try:
            from rag import ManualIndex, get_client, MANUAL
            from agent import ask_llm, check_citations

            @st.cache_resource
            def resources():
                return get_client(), ManualIndex()

            client, index = resources()
            with st.spinner("Searching the manual and writing the answer..."):
                hits = index.search(client, q, k=5)
                excerpts = "\n\n".join(f"[{MANUAL}, Page {h['page']}]\n{h['text']}" for h in hits)
                prompt = (f"A technician asks: {q}\n\nAnswer in 3-6 sentences using ONLY these manual excerpts. "
                          f"Cite every fact as [{MANUAL}, Page X-Y]. If the excerpts don't answer, say so.\n\n{excerpts}")
                answer = ask_llm(client, prompt, json_mode=False)
                ok, bad = check_citations(answer, {h["page"] for h in hits})
            st.markdown(answer)
            st.success("All citations verified against the retrieved pages") if ok else st.warning(f"Unverified pages: {bad}")
            with st.expander("Manual excerpts used"):
                for h in hits:
                    st.markdown(f"**Page {h['page']}** (similarity {h['score']})")
                    st.caption(h["text"][:600] + "...")
        except SystemExit as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"The assistant could not answer right now ({type(e).__name__}). "
                     "If it's a 503/429, Gemini is busy: wait a minute and try again.")

# ---------- 5. Detection model ----------
with tabs[4]:
    st.subheader("Defect detection model - YOLO26s, scores on the held-out test set")
    st.dataframe(MODEL_SCORES, hide_index=True, width="stretch")
    st.caption("Recall matters most for safety: a missed crack is worse than a false alarm. "
               "Detections between 0.05 and 0.25 confidence are kept as 'to verify'.")
    a, b = st.columns(2)
    with a:
        show_image(os.path.join(DOCS, "results.png"), "Training curves")
    with b:
        show_image(os.path.join(DOCS, "confusion_matrix.png"), "Confusion matrix")
    preds = [p for p in sorted(glob.glob(os.path.join(DOCS, "*.jp*g")) + glob.glob(os.path.join(DOCS, "pred*.png")))]
    if preds:
        st.subheader("Example detections")
        cols = st.columns(min(4, len(preds)))
        for i, p in enumerate(preds[:8]):
            cols[i % len(cols)].image(p, caption=os.path.basename(p), width="stretch")
