"""Ask the maintenance manual a question - answers cite the pages they come from.
Example:  python agent/ask.py "How do I evaluate a dent in aluminum skin?" """
import sys
from rag import ManualIndex, get_client, MANUAL
from agent import MODEL, ask_llm, check_citations

q = " ".join(sys.argv[1:]) or input("Your question: ")
client, index = get_client(), ManualIndex()
hits = index.search(client, q, k=5)
excerpts = "\n\n".join(f"[{MANUAL}, Page {h['page']}]\n{h['text']}" for h in hits)
prompt = (f"A technician asks: {q}\n\nAnswer in 3-6 sentences using ONLY these manual excerpts. "
          f"Cite every fact as [{MANUAL}, Page X-Y]. If the excerpts don't answer, say so.\n\n{excerpts}")
answer = ask_llm(client, prompt, json_mode=False)
ok, bad = check_citations(answer, {h["page"] for h in hits})
print("\n" + answer + "\n")
print("Sources searched:", ", ".join(f"Page {h['page']} (score {h['score']})" for h in hits))
print("Citation check:", "all citations verified" if ok else f"UNVERIFIED citations: {bad}")
