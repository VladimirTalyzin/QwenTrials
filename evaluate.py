"""Small English sanity check for Qwen4 generation profiles. No model downloads."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
import urllib.request

from src.qwen4_profile import qwen4_request, final_text


def cases():
    yield "ledger", "Start with 46 items. Receive 9, issue 13, cancel a planned issue of 4 and reserve 6. Reservations remain in stock. Return stock and free as integers.", {"stock":42,"free":36}
    yield "overlap", "A machine runs from 10:00 to 12:00 except for outages from 10:10 to 10:45 and 10:25 to 11:10. Count the overlap only once. Return active_minutes as an integer.", {"active_minutes":60}
    yield "revision", "Job P revisions in arrival order are 6=hold, 4=ready, 3=ready. Q revisions are 1=hold, 2=ready. Use the highest revision per job. Return P and Q as strings.", {"P":"hold","Q":"ready"}
    yield "identifier", "Row 04: B11 accepted. Row 05: B110 accepted. Row 06: B11 revoked. Return the currently accepted code as code and the row revoking B11 as row. Both fields are strings.", {"code":"B110","row":"06"}
    yield "validity", "The window is inclusive from 11:30 through 12:10. A at 11:29, B at 12:10, C at 11:30, D at 12:11. Return valid as a list of IDs in input order.", {"valid":["B","C"]}
    yield "empty", "Return id as the string 0002, enabled as false, seen as null, notes as an empty list and meta as an empty object.", {"id":"0002","enabled":False,"seen":None,"notes":[],"meta":{}}
    yield "toggle", "Start empty. Add X, remove X, add Y, add X, add Y, remove Y. Only adding an already active entry is a duplicate. Return final and duplicate as arrays of IDs.", {"final":["X"],"duplicate":["Y"]}
    yield "threshold", "A request is open 08:40 to 09:23 and again 16:40 to 17:20. Only time between 09:00 and 17:00 counts. Return minutes as an integer and meets_limit as a boolean for an inclusive 43 minute limit.", {"minutes":43,"meets_limit":True}
    yield "source", "M1: Ada proposes a quota of 15. M2: owner approves 12. M3: Ada repeats her proposal. Only the owner can approve. Return quota as an integer and source as the message ID.", {"quota":12,"source":"M2"}
    yield "order", "There are red, blue and black trays. Red precedes black. Blue follows red and precedes black. Return order as an array of lowercase colors.", {"order":["red","blue","black"]}
    yield "returns", "Cash starts at 90. One payment of 17 is reversed in full. A second payment of 21 is refunded by 6. A pending transfer of 10 has no effect. Payments decrease cash. Return balance as an integer.", {"balance":75}
    yield "merge", "Warehouse U keeps oak=3, ash=1. The next update replaces ash with 4 and adds pine=0. Warehouse V keeps ash=6. Return only U with keys oak, ash, pine and integer values.", {"oak":3,"ash":4,"pine":0}


def strict_loads(text):
    def pairs(xs):
        result = dict(xs)
        if len(result) != len(xs):
            raise ValueError("Duplicate key")
        return result

    def reject(s):
        raise ValueError(s)

    return json.loads(text, object_pairs_hook=pairs, parse_constant=reject)


def matches(text, expected):
    try:
        actual = strict_loads(text)
        normalize = lambda obj: json.dumps(obj, sort_keys=True, allow_nan=False)
        return normalize(actual) == normalize(expected)
    except (ValueError, TypeError):
        return False


def run(args):
    endpoint = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    profiles = ["direct", "bounded", "extended"]
    if args.adapter:
        profiles.extend(["direct+adapter", "bounded+adapter"])
    records = []
    with args.output.open("x", encoding="utf-8") as file:
        for index,(case_id, text, expected) in enumerate(cases()):
            messages = [
                {"role":"system","content":"Return only a single JSON object with the requested keys and types. No markdown or extra text."},
                {"role":"user","content":text},
            ]
            shift = index % len(profiles)
            for profile in profiles[shift:] + profiles[:shift]:
                request = qwen4_request(messages, args.model, profile.split("+")[0])
                if args.adapter:
                    request["lora"] = [{"id":0, "scale":float("+" in profile)}]
                data = json.dumps(request).encode()
                req = urllib.request.Request(endpoint, data, {"Content-Type":"application/json"})
                start = time.monotonic()
                with client.open(req, timeout=180) as response:
                    reply = json.load(response)
                seconds = round(time.monotonic() - start, 3)
                try:
                    answer = final_text(reply)
                except ValueError:
                    answer = ""
                row = dict(case=case_id, profile=profile, correct=matches(answer,expected),
                           tokens=reply["usage"]["completion_tokens"], seconds=seconds,
                           finish=reply["choices"][0]["finish_reason"], request_sha256=hashlib.sha256(data).hexdigest())
                records.append(row)
                file.write(json.dumps(row)+"\n")
                file.flush()
    for profile in profiles:
        rows = [r for r in records if r["profile"] == profile]
        print(profile, sum(row["correct"] for row in rows), "/", len(rows),
              "median seconds", round(statistics.median(r["seconds"] for r in rows),3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--adapter", action="store_true", help="Compare adapter 0 at scale 0 and 1.")
    parser.add_argument("--output", type=Path, default=Path("trial.jsonl"))
    run(parser.parse_args())
