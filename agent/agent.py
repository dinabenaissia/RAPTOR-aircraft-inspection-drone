"""RAPTOR maintenance agent: reads the inspection results, searches the FAA manual (RAG)
and writes the inspection report, with page references that are verified.

Workflow: 1 PLAN (group + rank defects)  2 RETRIEVE (search the manual)
          3 REASON (Gemini writes actions from the excerpts only)  4 VERIFY (check citations)
          5 REPORT (markdown + JSON for the dashboard)"""
import argparse, json, os, re, time
from collections import defaultdict
from datetime import date
from rag import ROOT, MANUAL, ManualIndex, get_client, call_with_retry, PAGE_RE

MODEL = os.getenv("RAPTOR_MODEL", "gemini-3.6-flash")
LEVELS = ["low", "medium", "high", "critical"]
SYSTEM = (
    "You are RAPTOR's maintenance assistant for certified aircraft technicians. "
    f"Use ONLY the excerpts from {MANUAL} given to you. Cite every recommendation as "
    f"[{MANUAL}, Page X-Y] using the page shown above the excerpt. If the excerpts do not cover "
    "something, say 'Not covered in the indexed manual - refer to the aircraft SRM/AMM'. "
    "Never declare the aircraft airworthy or not: the certified technician decides.")
QUERIES = {   # what to look up in the manual for each defect type
    "crack": "inspection and repair of cracks in aluminum aircraft skin, crack stop drilling, damage limits",
    "dent": "evaluation and repair of dents in metal skin, allowable damage limits, dent depth",
    "corrosion": "identification, removal and treatment of corrosion on aluminum alloy structure",
}

def ask_llm(client, prompt, json_mode=True):
    from google.genai import types
    cfg = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.2,
                                      response_mime_type="application/json" if json_mode else "text/plain")
    res = call_with_retry(lambda: client.models.generate_content(model=MODEL, contents=prompt, config=cfg))
    return res.text

def check_citations(text, allowed):
    """VERIFY step: every 'Page X-Y' the model wrote must be one of the pages it was given."""
    cited = {f"{a}-{b}" for a, b in PAGE_RE.findall(text)}
    bad = sorted(cited - set(allowed))
    return not bad, bad

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "inspection_results.json"))
    ap.add_argument("--pause", type=float, default=6, help="seconds between Gemini calls (free-tier friendly)")
    ap.add_argument("--dry_run", action="store_true", help="plan + retrieve only, no text generation")
    a = ap.parse_args()

    data = json.load(open(a.results))
    defects = data["defects"]
    client, index = get_client(), ManualIndex()

    # 1 PLAN: group defects by (type, zone) and handle the most severe groups first
    groups = defaultdict(list)
    for d in defects:
        groups[(d["class"], d["zone"])].append(d)
    plan = sorted(groups.items(), key=lambda kv: (-max(LEVELS.index(d["severity"]) for d in kv[1]),
                                                  -len(kv[1])))
    print(f"PLAN: {len(defects)} defects -> {len(plan)} groups (type + zone), most severe first")

    sections = []
    for n, ((cls, zone), items) in enumerate(plan, 1):
        worst = max(items, key=lambda d: LEVELS.index(d["severity"]))["severity"]
        print(f"[{n}/{len(plan)}] {cls} on {zone} ({len(items)} defect(s), worst: {worst})")
        # 2 RETRIEVE
        hits = index.search(client, f"{QUERIES.get(cls, cls)} {zone.replace('_', ' ')}", k=4)
        allowed = {h["page"] for h in hits}
        sec = {"class": cls, "zone": zone, "severity": worst, "defects": items,
               "references": [{"page": h["page"], "pdf_page": h["pdf_page"], "score": h["score"],
                               "excerpt": h["text"][:400]} for h in hits]}
        if not a.dry_run:
            # 3 REASON
            facts = "\n".join(f"- defect #{d['id']}: confidence {d['confidence']} ({d['status']}), "
                              f"severity {d['severity']} because: {'; '.join(d['reasons'])}" for d in items)
            excerpts = "\n\n".join(f"[{MANUAL}, Page {h['page']}]\n{h['text']}" for h in hits)
            prompt = (f"Drone inspection of an Airbus A320 found {cls} on the {zone.replace('_', ' ')}.\n{facts}\n\n"
                      f"Manual excerpts:\n{excerpts}\n\n"
                      "Reply in JSON with keys: summary (1-2 sentences), "
                      "actions (list of objects with 'step' and 'reference'), "
                      "verification (how the technician should confirm the defect), "
                      "urgency (one of: before next flight, at next scheduled check, monitor).")
            raw = ask_llm(client, prompt)
            try:
                sec["advice"] = json.loads(raw)
            except json.JSONDecodeError:
                sec["advice"] = {"summary": raw, "actions": [], "verification": "", "urgency": ""}
            # 4 VERIFY
            ok, bad = check_citations(json.dumps(sec["advice"]), allowed)
            sec["citations_verified"], sec["unverified_pages"] = ok, bad
            print(f"   citations {'verified' if ok else 'NOT verified: ' + str(bad)}")
            time.sleep(a.pause)
        sections.append(sec)

    # 5 REPORT
    out_dir = os.path.dirname(a.results)
    json.dump({"summary": data["summary"], "model": MODEL, "manual": MANUAL, "sections": sections},
              open(os.path.join(out_dir, "report_data.json"), "w"), indent=2)
    write_markdown(data["summary"], sections, os.path.join(out_dir, "inspection_report.md"), a.dry_run)
    print("Saved results/inspection_report.md and results/report_data.json")

def write_markdown(summary, sections, path, dry):
    s = summary["by_severity"]
    L = [f"# RAPTOR - Aircraft Inspection Report",
         f"*Airbus A320 (simulated mission) - {date.today():%d %B %Y} - generated by the RAPTOR agent*", "",
         "## Overview",
         f"- Photos taken: **{summary['photos_taken']}** - defects found: **{summary['defects_found']}**",
         f"- Severity: **{s['critical']} critical**, {s['high']} high, {s['medium']} medium, {s['low']} low",
         f"- Status: {summary['by_status'].get('confirmed', 0)} confirmed, "
         f"{summary['by_status'].get('to verify', 0)} to verify by a technician", ""]
    for i, sec in enumerate(sections, 1):
        L += [f"## {i}. {sec['class'].capitalize()} - {sec['zone'].replace('_', ' ')} - "
              f"severity: {sec['severity'].upper()}", "",
              "| Defect | Confidence | Status | Severity | Why |", "|---|---|---|---|---|"]
        L += [f"| #{d['id']} | {d['confidence']:.2f} | {d['status']} | {d['severity']} | {'; '.join(d['reasons'])} |"
              for d in sec["defects"]]
        adv = sec.get("advice")
        if adv:
            L += ["", f"**Summary:** {adv.get('summary', '')}", "", f"**Urgency:** {adv.get('urgency', '')}", "",
                  "**Recommended actions:**"]
            L += [f"{k}. {a.get('step', '')} - *{a.get('reference', '')}*" for k, a in enumerate(adv.get("actions", []), 1)]
            L += ["", f"**How to confirm:** {adv.get('verification', '')}", "",
                  "Citations: " + ("verified against the retrieved manual pages"
                                   if sec["citations_verified"] else f"UNVERIFIED pages {sec['unverified_pages']} - check manually")]
        L += ["", "Manual pages consulted: " + ", ".join(f"Page {r['page']} (PDF p.{r['pdf_page']})" for r in sec["references"]), ""]
    if dry:
        L += ["*Dry run: retrieval only, no recommendations generated.*", ""]
    L += ["---", "*RAPTOR assists inspection; it does not replace it. All findings must be confirmed by a certified "
          f"technician using the aircraft's approved manuals. Reference used: {MANUAL}.*"]
    open(path, "w", encoding="utf-8").write("\n".join(L))

if __name__ == "__main__":
    main()
