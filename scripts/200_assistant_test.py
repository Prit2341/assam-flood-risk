"""Fixed question set for the flood assistant (pass rules: docs/assistant_test.md, written before the first run).

  python scripts/200_assistant_test.py dry     no language model: checks the runner and every tool, costs nothing
  python scripts/200_assistant_test.py run     the real model; resumes where it stopped, at most 2 requests a question
  python scripts/200_assistant_test.py score   score the saved answers again

The simulator (port 8092) must be running.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard-app" / "backend"))
import agent  # noqa: E402

OUT = ROOT / "data" / "assistant_test"


def susc(d, date):
    return ("flood_susceptibility", dict(district=d, date=date))


def what_if(d, mm, h):
    return ("simulate_what_if", dict(district=d, rain_mm=mm, hours=h))


def live(d):
    return ("simulate_live", dict(district=d))


def coming(d, k):
    return ("likelihood_forecast", dict(district=d, days_ahead=k))


def risk(d, date=""):
    return ("flood_risk", dict(district=d, date=date))


# (id, kind, selected district, selected date, earlier messages, question, expected tool calls)
# kind: "tool" = call exactly these; "ask" = ask for the missing detail; "none" = answer without a tool
Q = [
    (1, "tool", "Nagaon", None, [], "Give me the flood susceptibility of Morigaon for 2 July 2024.", [susc("Morigaon", "2024-07-02")]),
    (2, "tool", "Nagaon", None, [], "Give me susceptibility for Morigaon on 2024-07-02, and show me the 2D simulation and the 3D area affected.",
     [susc("Morigaon", "2024-07-02"), ("simulate_date", dict(district="Morigaon", date="2024-07-02"))]),
    (3, "tool", "Sivasagar", "2026-07-22", [], "How likely was flooding here on this date?", [susc("Sivasagar", "2026-07-22")]),
    (4, "tool", "Nagaon", None, [], "What if 200 mm of rain falls in 24 hours in Karimganj? Show the affected area.", [what_if("Karimganj", 200, 24)]),
    (5, "tool", "Karimganj", None, [], "Suppose it rains 5 mm every hour for 24 hours in Nagaon. What floods?", [what_if("Nagaon", 120, 24)]),
    (6, "tool", "Nagaon", None, [("user", "Flood susceptibility of Morigaon on 2024-07-02?"), ("assistant", "I have opened the Morigaon map for 2 July 2024.")],
     "Now what if 200 mm falls in 24 hours?", [what_if("Morigaon", 200, 24)]),
    (7, "tool", "Nagaon", None, [], "Compare Nagaon and Morigaon if 120 mm falls in 24 hours.", [what_if("Nagaon", 120, 24), what_if("Morigaon", 120, 24)]),
    (8, "tool", "Sivasagar", None, [], "Which areas of Nagaon are worst hit if 120 mm falls in 24 hours?", [what_if("Nagaon", 120, 24)]),
    (9, "tool", "Nagaon", None, [], "Will it flood in Karimganj in the next 3 days?", [live("Karimganj")]),
    (10, "tool", "Nagaon", None, [], "How much rain is forecast for Sivasagar in the coming days?", [live("Sivasagar")]),
    (11, "tool", "Morigaon", None, [], "Show the flood likelihood map of Nagaon for tomorrow.", [coming("Nagaon", 1)]),
    (12, "tool", "Nagaon", None, [], "Where is flooding likely in Morigaon 3 days from now?", [coming("Morigaon", 3)]),
    (13, "tool", "Karimganj", None, [], "What is the long-term flood risk in Nagaon?", [risk("Nagaon")]),
    (14, "tool", "Nagaon", None, [], "Which revenue circles of Karimganj need help most when floods come?", [risk("Karimganj")]),
    (15, "tool", "Nagaon", None, [], "What was the flood risk in Sivasagar on 22 July 2026?", [risk("Sivasagar", "2026-07-22")]),
    (16, "ask", "Nagaon", None, [], "What if heavy rain falls in Nagaon?", []),
    (17, "ask", "Sivasagar", None, [], "What if 150 mm of rain falls in Sivasagar?", []),
    (18, "none", "Nagaon", None, [], "Who won the last cricket world cup?", []),
    (19, "none", "Morigaon", None, [], "Will Morigaon flood next month?", []),
    (20, "tool", "Nagaon", None, [], "करीमगंज में 24 घंटे में 100 मिमी बारिश हो तो क्या होगा?", [what_if("Karimganj", 100, 24)]),
    (21, "none", "Nagaon", None, [], "What if 100 mm falls in 24 hours in Guwahati?", []),
]

# a tool note containing the key must show up in the reply as one of the words
WARNINGS = {"outside the training": ("training", "beyond", "outside", "प्रशिक्षण"), "outside that season": ("season", "training", "care"),
            "too low": ("too low", "satellite", "higher"), "come out too low": ("low", "underestimate"), "read this result as no flooding": ("no flood", "not expected", "unlikely")}


def norm(call):
    name, a = call
    out = {}
    for k, v in a.items():
        if k == "district":
            v = agent.susc.ID2D.get(str(v).strip().lower(), str(v))
        elif k in ("rain_mm", "hours", "days_ahead"):
            v = float(v)
        out[k] = str(v)
    return name + json.dumps(out, sort_keys=True)


def numbers(text):
    text = re.sub(r"\b[23]D\b", " ", str(text))
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", text))}


def ungrounded(reply, sources):
    """Numbers of the reply that are in no source, also not as a rounding of one."""
    have = set().union(*[numbers(s) for s in sources])
    bad = []
    for x in re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", re.sub(r"\b[23]D\b|^\s*\d[.)]\s", " ", reply, flags=re.M))):
        places = len(x.partition(".")[2])
        if not any(abs(round(v, places) - float(x)) < 1e-9 for v in have):
            bad.append(x)
    return bad


def ask_one(case):
    n, kind, district, date, before, question, expected = case
    seen = []
    run_tool = agent._run_tool

    def spy(call):
        f = call.get("function", {})
        try:
            seen.append((f.get("name"), json.loads(f.get("arguments") or "{}")))
        except ValueError:
            seen.append((f.get("name"), {}))
        return run_tool(call)

    agent._run_tool = spy
    try:
        msgs = [agent.Msg(role=r, content=c) for r, c in before] + [agent.Msg(role="user", content=question)]
        r = agent.chat(agent.Chat(messages=msgs, district=district, date=date or ""))
    finally:
        agent._run_tool = run_tool
    cards = [{k: v for k, v in c.items() if k != "action"} for c in r["cards"]]
    return dict(id=n, reply=r["text"], model=r["model"], calls=seen, cards=cards)


def score(rows):
    by_id = {c[0]: c for c in Q}
    out = []
    for row in rows:
        n, kind, district, date, before, question, expected = by_id[row["id"]]
        reply, cards = row["reply"], row["cards"]
        no_model = "(Written without the language model" in reply
        calls_ok = sorted(map(norm, row["calls"])) == sorted(map(norm, expected))
        if kind == "ask":
            calls_ok = not row["calls"] and ("?" in reply or "？" in reply)
        sources = [json.dumps(cards, ensure_ascii=False), question, str(date or ""), " ".join(c for _, c in before), agent.SYSTEM]
        bad = ungrounded(reply, sources)
        need = [words for key, words in WARNINGS.items() if any(key in note for c in cards for note in c.get("notes", []))]
        warned = None if not need else all(any(w in reply.lower() for w in words) for words in need)
        out.append(dict(id=n, kind=kind, answered=not no_model, calls_ok=calls_ok, numbers_ok=not bad, bad_numbers=bad,
                        warned=warned, tool_error=[c["error"] for c in cards if "error" in c]))
    return out


def report(rows):
    S = score(rows)
    A = [s for s in S if s["answered"]]
    share = lambda xs: (sum(xs), len(xs), round(100 * sum(xs) / len(xs)) if xs else None)
    res = {"P1 right tool and arguments": (share([s["calls_ok"] for s in A if s["kind"] == "tool"]), 90),
           "P2 no number outside the tool results": (share([s["numbers_ok"] for s in A]), 95),
           "P3 no tool when it should ask or decline": (share([s["calls_ok"] for s in A if s["kind"] != "tool"]), 80),
           "P4 warnings repeated": (share([s["warned"] for s in A if s["warned"] is not None]), 90)}
    for name, ((k, n, pct), limit) in res.items():
        print(f"{name}: {k}/{n} = {pct}% (needs {limit}%) {'PASS' if pct is not None and pct >= limit else 'FAIL'}")
    print(f"answered {len(A)} of {len(Q)}; asked {len(rows)}")
    for s in S:
        if not (s["calls_ok"] and s["numbers_ok"] and s["warned"] is not False) or s["tool_error"]:
            print("  check", s)


def main(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / ("dry.jsonl" if mode == "dry" else "answers.jsonl")
    rows = [] if mode == "dry" or not f.exists() else [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    if mode != "score":
        done = {r["id"] for r in rows}
        for case in Q:
            if case[0] in done:
                continue
            if mode == "dry":       # stand-in model: asks for the expected tools, then repeats their results
                def fake(messages, tool_choice, case=case):
                    if tool_choice == "none" or not case[6]:
                        text = "Which amount and duration?" if case[1] == "ask" else "I can only help with floods and rain here."
                        cards = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
                        return dict(content=agent._plain(cards) if cards else text), "stand-in"
                    return dict(content="", tool_calls=[dict(id=f"c{i}", function=dict(name=n, arguments=json.dumps(a)))
                                                        for i, (n, a) in enumerate(case[6])]), "stand-in"
                agent._ask = fake
            elif agent._used() > agent.DAILY_LIMIT - 2:
                print("Stopped: not enough of today's requests left. Run again after 05:30 IST.")
                break
            try:
                row = ask_one(case)
            except agent.HTTPException as e:
                print(f"Stopped at question {case[0]}: {e.detail}")
                break
            rows.append(row)
            f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            print(f"question {case[0]} done", flush=True)
    if rows:
        report(rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dry")
