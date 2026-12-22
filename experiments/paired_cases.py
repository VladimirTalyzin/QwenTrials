"""Generate a fixed, synthetic English evaluation. Ship questions without keys."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random


def clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def build(seed=221226):
    rng = random.Random(seed)
    tasks, keys = [], {}

    def add(family, prompt, fields, answer):
        name = f"{family}-{i + 1}"
        if name in keys or set(fields) != set(answer):
            raise ValueError(name)
        tasks.append(dict(id=name, question=prompt, fields=fields))
        keys[name] = answer

    for i in range(4):
        # Include a real return, a cancelled transfer and a distractor.
        opening, delivered, shipped, wrong_site, reserved, back, cancelled, lost = rng.sample(range(3, 24), 8)
        opening += 68
        shipped, back = max(shipped, back), min(shipped, back)
        on_hand = sum([opening, delivered, -shipped, back, -lost])
        available = on_hand - reserved
        amount = available + [-1, 1, 0, 3][i]
        add("stock", f"Depot V opens with {opening} kits. It ships {shipped} and receives {delivered}. "
            f"A transfer of {cancelled} to depot W is cancelled before dispatch. W separately receives {wrong_site}. "
            f"{back} kits from the shipment come back to V, usable again. V discards {lost} damaged kits. "
            f"{reserved} of the kits still in V are reserved. Give V's physical count physical, unreserved count "
            f"free, and whether it can fill a new order of {amount} without using reservations as can_fill.",
            {"physical": "int", "free": "int", "can_fill": "bool"},
            dict(physical=on_hand, free=available, can_fill=available >= amount))

        # Clipped intervals with internal overlap and a boundary outside the window.
        start, end = 480 + rng.randrange(65), 875 + rng.randrange(60)
        periods = [(start - 16, start + rng.randrange(8, 33)), (635, 697 + rng.randrange(27)),
                   (688, 731 + rng.randrange(36)), (end - rng.randrange(4, 33), end + 19)]
        rng.shuffle(periods)
        excluded = set()
        for u, v in periods:
            excluded.update(range(u, v))
        active = len(set(range(start, end)) - excluded)
        limit = active + [0, -3, 2, 0][i]
        intervals = ", ".join(f"{clock(u)}-{clock(v)}" for u, v in periods)
        add("window", f"One session ran {clock(start)}-{clock(end)} on a single day. Its breaks were "
            f"{intervals}. Count only time inside the session, excluding each minute on break once. "
            f"Return active minutes as minutes and whether this exceeds {limit} minutes as over. "
            "Intervals include their start and exclude their end.",
            {"minutes": "int", "over": "bool"}, dict(minutes=active, over=active > limit))

        # Distinguish an add while present from a re-add after removal.
        ids = rng.sample(["P02", "P20", "P2", "P22", "P202", "P12"], 5)
        ops = [(0,1),(3,1),(1,1),(0,0),(2,1),(1,1),(2,0),(0,1),(4,1),(3,0),(3,1),
               (i,1),(1,0),((i+2)%5,1),(4,0),(i,0)]
        events = " ".join(("+" if act else "-") + ids[j] for j, act in ops)
        hist = {k: [act for j, act in ops if ids[j] == k] for k in ids}
        live = sorted(k for k, h in hist.items() if h[-1])
        dup = sorted(k for k, h in hist.items() if any(a and b for a, b in zip(h, h[1:])))
        add("access", f"Starting with no active passes, apply these entries in order: {events}. "
            "+ activates and - deactivates. A repeat is an activation while that exact pass is active. "
            "Return active IDs at the end as active and all IDs ever repeated as repeats. "
            "Both lists are unordered with no duplicates. Keep all characters in each ID.",
            {"active": "set", "repeats": "set"}, dict(active=live, repeats=dup))

        # A newer draft cannot supersede a signed revision.
        count = [1, 2, 3, 2][i]
        states = ["release"] * count + ["hold"] * (4 - count)
        rng.shuffle(states)
        rows, decided = [], {}
        for label, status in zip(["A1", "A10", "A01", "A11"], states):
            rev = rng.randrange(3, 12)
            opposite = "hold" if status == "release" else "release"
            rows.extend([(label, rev-1, "signed", opposite), (label, rev, "signed", status),
                         (label, rev+1, "draft", opposite)])
            decided[label] = status
        rng.shuffle(rows)
        released = sorted(k for k, s in decided.items() if s == "release")
        log = "; ".join(" ".join(map(str, row)) for row in rows)
        add("revisions", f"Rows are item, revision, signature, action. {log}. "
            "For each distinct item only its highest signed revision counts. Ignore all drafts. "
            "Give the released item codes in released, unordered and unique, and their count in count.",
            {"released": "set", "count": "int"}, dict(released=released, count=len(released)))

        # Merge two independent branches of a dependency graph.
        p, q, r, s, t, u = rng.sample(range(5, 37), 6)
        start_d = max(p+q, r)
        total = max(start_d+s, p+t) + u
        target = total + [2, 0, -1, -3][i]
        add("schedule", f"At minute 0 start A ({p} minutes) and C ({r}). B ({q}) starts after A. "
            f"D ({s}) needs both B and C finished. E ({t}) needs only A. F ({u}) needs D and E. "
            "Start every task as soon as possible. Resources are unlimited. "
            f"Return D's start as start_d, F's finish as finish_f and whether F finishes by minute {target} "
            "inclusive as on_time.", {"start_d": "int", "finish_f": "int", "on_time": "bool"},
            dict(start_d=start_d, finish_f=total, on_time=total <= target))

        # Count only the first exact settlement per ID, with non-settled duplicates.
        keys4 = rng.sample(["T7", "T07", "T70", "T17", "T71", "T77"], 4)
        prices = rng.sample(range(8, 101), 4)
        x, y, z, w = keys4
        m, n, o, h = prices
        refund = rng.randrange(1, n)
        payments = [f"{x} pending {m}", f"{y} settled {n}", f"{z} failed {o}",
                    f"{y} settled {n}", f"{x} settled {m}", f"{w} pending {h}"]
        if i % 2:
            payments.append(f"{z} settled {o}")
        if i >= 2:
            payments.append(f"{w} settled {h}")
        captured = {row.split()[0]:int(row.split()[2]) for row in payments if " settled " in row}
        net = sum(captured.values()) - refund
        add("payments", "Chronological payment records in cents: " + "; ".join(payments) +
            f". Finally a partial refund of {refund} cents is paid on {y}. Count a settled ID once. "
            "Pending and failed attempts do not count. Use exact IDs. Give the number of distinct "
            "settled IDs as count, net receipts in cents as net, and IDs settled more than once "
            "as duplicates, unordered with no duplicates.",
            {"count": "int", "net": "int", "duplicates": "set"},
            dict(count=len(captured), net=net, duplicates=[y]))

        # Offset execution order within each family, keeping the family sequence fixed.
        if i % 2:
            tasks[-6:] = tasks[-5:] + tasks[-6:-5]
    return tasks, keys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    folder.mkdir(exist_ok=True, parents=True)
    for name, value in zip(["questions", "keys"], build()):
        with (folder / (name + ".json")).open("x", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2)
