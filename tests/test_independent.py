import csv
import io
import json
import re
import unittest

from experiments.paired_cases import build
from paired import audit, grade, run, stream, summary, request_for
from src.independent import canonical, decide, digest, encode, make_request
from unittest.mock import patch


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.spec = {"n": "int"}
        self.task = dict(id="x", question="Return n.", fields=self.spec)
        self.a, self.b = '{"n":1}', '{"n":2}'

    def test_strict_comparison(self):
        for bad in ["", "false", "{}", '{"n":1.0}', '{"n":true}', '{"n":1,"n":1}',
                    '{"n":1} notes', '{"n":1,"extra":2}', '{"n":Infinity}']:
            self.assertIsNone(canonical(bad, self.spec))
        self.assertEqual(canonical(' {"n": 1} ', self.spec), self.a)
        x, y = '{"v":["a","b"]}', '{"v":["b","a"]}'
        self.assertEqual(decide({"v": "set"}, x, y)[0], "agree")
        self.assertEqual(decide({"v": "list"}, x, y)[0], "review")
        self.assertIsNone(canonical('{"v":["a","a"]}', {"v": "set"}))

    def test_review_is_conditional(self):
        self.assertEqual(decide(self.spec, self.a, self.b), ("review", None))
        self.assertEqual(decide(self.spec, self.a, self.b, self.a), ("confirm_A", self.a))
        self.assertEqual(decide(self.spec, self.a, self.b, self.b), ("confirm_B", self.b))
        self.assertEqual(decide(self.spec, self.a, self.b, '{"n":3}'), ("unresolved", self.a))
        self.assertEqual(decide(self.spec, "", self.b, self.a), ("unresolved", self.b))
        self.assertEqual(decide(self.spec, "", "", ""), ("unresolved", None))
        self.assertEqual(decide(self.spec, self.a, self.a), ("agree", self.a))

    def test_new_review_answer_is_scored_separately(self):
        responses = iter([self.a, self.b, '{"n":3}'])
        trace = io.StringIO()
        run([self.task], "test", lambda q: dict(answer=next(responses), finish="stop", tokens=3,
            seconds=0.25, prompt=12), trace, 256)
        records = list(csv.DictReader(io.StringIO(trace.getvalue())))
        choices = audit([self.task], "test", records, 256)
        scores = summary(grade([self.task], choices, {"x":{"n":3}}))
        self.assertEqual((scores["final"], scores["unresolved"], scores["exploratory_revisions"]),
                         (0, 1, 1))
        with self.assertRaises(ValueError):
            audit([self.task], "test", records, 1024)

    def test_budget_variants(self):
        for role in ("A", "B"):
            base = make_request(self.task, role, "test")
            self.assertEqual(base, request_for(self.task, role, "test"))
            short = request_for(self.task, role, "test", proposal_limit=256)
            self.assertEqual(short, dict(base, max_tokens=256, reasoning_budget_tokens=160))
        proposals = [self.a, self.b]
        self.assertEqual(request_for(self.task, "C", "test", proposals, 256),
                         make_request(self.task, "C", "test", proposals))

    def test_blind_inputs(self):
        first = make_request(self.task, "A", "test")
        second = make_request(self.task, "B", "test")
        self.assertNotEqual(first["messages"][0], second["messages"][0])
        self.assertEqual(first["messages"][1], second["messages"][1])
        self.assertEqual({k:v for k,v in first.items() if k != "messages"},
                         {k:v for k,v in second.items() if k != "messages"})
        with self.assertRaises(ValueError):
            make_request(self.task, "B", "test", [self.a])
        third = make_request(self.task, "C", "test", ["bad prose", self.b])
        self.assertNotIn("bad prose", encode(third))
        self.assertIn(self.b, third["messages"][1]["content"])

    def test_offline_trace(self):
        tasks = [self.task, dict(self.task, id="y")]
        responses = iter([self.a, self.b, self.b, self.a, self.a])
        f = io.StringIO()
        run(tasks, "test", lambda q: dict(answer=next(responses), finish="stop", tokens=3,
                                         seconds=0.25, prompt=12), f)
        records = list(csv.DictReader(io.StringIO(f.getvalue())))
        self.assertEqual("".join(v["role"] for v in records), "ABCBA")
        choices = audit(tasks, "test", records)
        scores = summary(grade(tasks, choices, {"x":{"n":2},"y":{"n":2}}))
        self.assertEqual((scores["a"], scores["b"], scores["final"]), (0, 1, 1))
        self.assertEqual((scores["reviewed"], scores["wrong_agreements"]), (1, 1))
        for bad in (records[1:], records[:2] + records[3:], records + records[:1],
                    [dict(records[0], request="tampered")] + records[1:]):
            with self.assertRaises(ValueError):
                audit(tasks, "test", bad)
        with self.assertRaises(ValueError):
            run([dict(self.task, expected=self.b)], "test", None, f)

    @patch("paired.urllib.request.build_opener")
    def test_stream(self, opener):
        for stop in ["length", "stop"]:
            packets = [{"choices":[{"delta":{"reasoning_content":"private"}}]},
                       {"choices":[{"delta":{"content":self.b}, "finish_reason":stop}]},
                       {"usage":{"prompt_tokens":42,"completion_tokens":12}}]
            opener.return_value.open.return_value = io.BytesIO(
                b"".join(("data: " + json.dumps(p) + "\n\n").encode() for p in packets)
                + b"data: [DONE]\n")
            reply = stream(make_request(self.task, "A", "test"), 8080)
            self.assertEqual(reply["answer"], self.b if stop == "stop" else "")
            self.assertNotIn("private", encode(reply))


class FixtureTest(unittest.TestCase):
    def test_commitments(self):
        q, k = build()
        self.assertEqual(len(q), 24)
        self.assertEqual(digest(q), "f8436e78eb4bbb2298ac484f0b3348e790b7dd599c986a31340bbb55a5b0c46e")
        self.assertEqual(digest(k), "25444bdc1746a5e20f342f28147cf0d76ca79dc1645dac383014afc85fed47d3")

    def test_reference_from_text(self):
        # Independent arithmetic and state checks use the exact rendered text.
        for seed in [221226] + list(range(20)):
            questions, keys = build(seed)
            for q in questions:
                text = q["question"]
                family = q["id"].split("-")[0]
                nums = [int(x) for x in re.findall(r"\d+", text)]
                if family == "stock":
                    opening, shipped, incoming, _, _, returned, damage, reserved, need = nums
                    self.assertLessEqual(returned, shipped)
                    stock = opening + incoming - (shipped - returned) - damage
                    value = dict(physical=stock, free=stock-reserved, can_fill=stock >= need+reserved)
                elif family == "window":
                    pairs = [(int(h)*60+int(m), int(j)*60+int(n))
                             for h,m,j,n in re.findall(r"(\d+):(\d+)-(\d+):(\d+)", text)]
                    minutes = sum(all(t < lo or t >= hi for lo,hi in pairs[1:])
                                  for t in range(*pairs[0]))
                    value = dict(minutes=minutes, over=minutes>nums[-1])
                elif family == "access":
                    live, dups = set(), set()
                    for op, key in re.findall(r"([+-])(P\d+)", text):
                        if op == "-":
                            live.discard(key)
                        else:
                            if key in live:
                                dups.add(key)
                            live.add(key)
                    value = dict(active=sorted(live), repeats=sorted(dups))
                elif family == "revisions":
                    signed = {}
                    for key, rev, act in re.findall(r"(A\d+) (\d+) signed (hold|release)", text):
                        signed[key] = max((int(rev), act), signed.get(key, (0, "")))
                    keep = sorted(k for k, (_, act) in signed.items() if act == "release")
                    value = dict(released=keep, count=len(keep))
                elif family == "schedule":
                    _, a, c, b, d, e, f, deadline = nums
                    end = max(a+b+d+f, c+d+f, a+e+f)
                    value = dict(start_d=max(c,a+b), finish_f=end, on_time=end<=deadline)
                elif family == "payments":
                    paid = re.findall(r"(T\d+) settled (\d+)", text)
                    refund = int(re.search(r"refund of (\d+)", text).group(1))
                    value = dict(count=len(set(paid)), net=sum(int(n) for _,n in set(paid))-refund,
                                 duplicates=sorted({k for k,n in paid if paid.count((k,n))>1}))
                else:
                    self.fail(family)
                self.assertEqual(value, keys[q["id"]])
                self.assertIsNotNone(canonical(encode(value), q["fields"]))
