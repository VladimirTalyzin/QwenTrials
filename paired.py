"""Generate or score a paired structured-output experiment on loopback."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time
import urllib.request

from src.independent import canonical, decide, digest, encode, make_request, unique


COLUMNS = ["id", "role", "answer", "finish", "tokens", "prompt", "seconds", "batch", "request"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def validate(tasks):
    if not tasks or any(set(t) != {"id", "question", "fields"} for t in tasks):
        raise ValueError("Use the questions file without keys or prior answers")
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate case ID")


def stream(prompt, port):
    """Record the final answer and aggregate usage only."""
    data = dict(prompt, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(data).encode(), {"Content-Type": "application/json"})
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    pieces, usage, finish = [], None, None
    start = time.monotonic()
    with client.open(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            content = line[5:].strip()
            if content == b"[DONE]":
                break
            packet = json.loads(content)
            if packet.get("error"):
                raise ValueError("Generation failed")
            usage = packet.get("usage") or usage
            choice = (packet.get("choices") or [{}])[0]
            text = choice.get("delta", {}).get("content")
            if text:
                pieces.append(text)
            finish = choice.get("finish_reason") or finish
    answer = "".join(pieces)
    if not usage or finish not in ("stop", "length") or "<think>" in answer or "</think>" in answer:
        raise ValueError("Incomplete stream or unseparated reasoning")
    return dict(answer=answer if finish == "stop" else "", finish=finish,
                seconds=round(time.monotonic() - start, 3), tokens=usage["completion_tokens"],
                prompt=usage["prompt_tokens"])


def request_for(task, role, model, proposals=None, proposal_limit=1024):
    """The reviewer always gets 1024 tokens. Only A and B may have shorter budgets."""
    if proposal_limit not in (256, 1024):
        raise ValueError("Unsupported proposal limit")
    request = make_request(task, role, model, proposals)
    if role != "C" and proposal_limit == 256:
        request.update(max_tokens=256, reasoning_budget_tokens=160)
    return request


def run(tasks, model, call, file, proposal_limit=1024):
    """This path has no argument for a reference key."""
    validate(tasks)
    batch = digest(tasks)
    out = csv.DictWriter(file, fieldnames=COLUMNS)
    out.writeheader()
    for i, t in enumerate(tasks):
        answers = {}
        for role in ("ABC" if i % 2 == 0 else "BAC"):
            proposals = None
            if role == "C":
                proposals = [answers["A"], answers["B"]]
                if decide(t["fields"], *proposals)[0] == "agree":
                    break
            request = request_for(t, role, model, proposals, proposal_limit)
            result = call(request)
            out.writerow(dict(result, id=t["id"], role=role, batch=batch, request=digest(request)))
            answers[role] = result["answer"]
            file.flush()


def audit(tasks, model, rows, proposal_limit=1024):
    """Reconstruct every choice from the response log before loading any labels."""
    validate(tasks)
    batch = digest(tasks)
    grouped = {t["id"]: {} for t in tasks}
    for r in rows:
        role = r["role"]
        if r["id"] not in grouped or role not in ("A", "B", "C") or role in grouped[r["id"]]:
            raise ValueError("Invalid or duplicate observation")
        if (r["batch"] != batch or r["finish"] not in ("stop", "length")
                or (r["finish"] == "length" and r["answer"] != "")
                or not 0 < int(r["tokens"]) <= 1024 or not 0 < int(r["prompt"])
                or not math.isfinite(float(r["seconds"])) or float(r["seconds"]) <= 0):
            raise ValueError("Invalid record for " + r["id"])
        grouped[r["id"]][role] = r
    results = []
    for t in tasks:
        case = t["id"]
        records = grouped[case]
        if not {"A", "B"}.issubset(records):
            raise ValueError("Missing A or B for " + case)
        proposals = [records[k]["answer"] for k in ("A", "B")]
        needed = decide(t["fields"], *proposals)[0] == "review"
        if needed != ("C" in records):
            raise ValueError("Unexpected or missing review for " + case)
        for role, row in records.items():
            req = request_for(t, role, model, proposals if role == "C" else None, proposal_limit)
            if int(row["tokens"]) > req["max_tokens"]:
                raise ValueError("Token limit exceeded for " + case)
            if digest(req) != row["request"]:
                raise ValueError("Mismatched prompt for " + case)
        mode, final = decide(t["fields"], *proposals, records.get("C", {}).get("answer"))
        results.append(dict(id=case, mode=mode, final=final, records=records))
    return results


def grade(tasks, results, keys):
    if set(keys) != {t["id"] for t in tasks} or len(tasks) != len(results):
        raise ValueError("Mismatched answer key")
    scored = []
    for task, item in zip(tasks, results):
        fields = task["fields"]
        target = canonical(encode(keys[task["id"]]), fields)
        if item["id"] != task["id"] or target is None:
            raise ValueError("Invalid key or case order")
        rec = item["records"]
        a, b = [canonical(rec[role]["answer"], fields) == target for role in ("A", "B")]
        # Exploratory only. This never changes the primary result.
        revision = canonical(rec.get("C", {}).get("answer"), fields) or item["final"]
        scored.append(dict(id=item["id"], mode=item["mode"], a=a, b=b, either=a or b,
                           exploratory_revision=revision == target,
                           final=item["final"] == target,
                           baseline_s=float(rec["A"]["seconds"]),
                           total_s=round(sum(float(r["seconds"]) for r in rec.values()), 3),
                           baseline_tokens=int(rec["A"]["tokens"]),
                           total_tokens=sum(int(r["tokens"]) for r in rec.values())))
    return scored


def summary(scored):
    totals = {k: sum(row[k] for row in scored) for k in
              ("a", "b", "final", "either", "baseline_tokens", "total_tokens")}
    return dict(n=len(scored), **totals,
                exploratory_revisions=sum(r["exploratory_revision"] for r in scored),
                reviewed=sum(r["mode"] != "agree" for r in scored),
                wrong_agreements=sum(r["mode"] == "agree" and not r["final"] for r in scored),
                unresolved=sum(r["mode"] == "unresolved" for r in scored),
                improved=sum(r["final"] and not r["a"] for r in scored),
                regressed=sum(r["a"] and not r["final"] for r in scored),
                median_baseline_s=round(statistics.median(r["baseline_s"] for r in scored), 3),
                median_serial_s=round(statistics.median(r["total_s"] for r in scored), 3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["run", "score"])
    cli.add_argument("questions", type=Path)
    cli.add_argument("trace", type=Path)
    cli.add_argument("--model", default="qwen4")
    cli.add_argument("--port", type=int, default=8080)
    cli.add_argument("--keys", type=Path)
    cli.add_argument("--proposal-limit", type=int, choices=[256, 1024], default=1024)
    args = cli.parse_args()
    questions = load(args.questions)
    if args.action == "run":
        if args.keys:
            cli.error("Pass --keys only to score")
        with args.trace.open("x", encoding="utf-8", newline="") as output:
            run(questions, args.model, lambda req: stream(req, args.port), output, args.proposal_limit)
    else:
        if not args.keys:
            cli.error("Scoring requires --keys")
        with args.trace.open(encoding="utf-8", newline="") as trace:
            decisions = audit(questions, args.model, csv.DictReader(trace), args.proposal_limit)
        print(json.dumps(summary(grade(questions, decisions, load(args.keys))), indent=2))
