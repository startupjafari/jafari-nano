#!/usr/bin/env python3
"""Expand the hand-written seeds of the semantic-cache trap set into labeled pairs.

Input:  seeds.json (dev) and seeds.holdout.json (test), written by hand: RU and EN
        questions with slots, paraphrases, a negated form, manual trap variants and a
        translation.
Output: traps.dev.jsonl, traps.test.jsonl, manifest.json (counts and sha256).

Pairs (stored request, new request):
- paraphrase: base vs each paraphrase, same slot values           -> may share an answer;
- slot traps: base vs base / first paraphrase with one slot value changed
  (category = slot type: number, entity, entity_lower, date, unit; a value starting with
  "~" is a relative-time phrase -> category relative_time);
- negation:   base vs the negated form;
- variants:   base vs each manual variant (category given in the seed);
- language:   base (first slot assignment) vs its translation;
- unrelated:  base of a seed vs the bases of the next two seeds of the same language and
  split (different questions on different topics; checks that the threshold, not only
  the guards, separates topics).

Split: by seed file, so no question appears in both splits. History (see manifest):
v1 split seeds.json in half by seed; that test half was evaluated once, exposed a missing
guard (interrogative kind: "When…?" vs "Why…?"), and was then merged into dev. The test
split (v2) is seeds.holdout.json, written after that and evaluated once.
Deterministic: same seeds -> byte-identical output.

Usage: python3 datasets/cache/build_traps.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

HERE = pathlib.Path(__file__).parent
SLOT = re.compile(r"\{([A-Za-z0-9]+)(?:\.([a-z]+))?\}")
SOURCES = {"dev": "seeds.json", "test": "seeds.holdout.json"}
MAX_ALTS = 3  # alternatives per slot and instantiation (incl. at most one relative)


def form(value, f):
    if isinstance(value, str):
        return value.lstrip("~")
    if f is None:
        f = "n"
    if f not in value:
        raise KeyError(f"form {f!r} missing in {value}")
    return value[f]


def is_rel(value):
    return isinstance(value, str) and value.startswith("~")


def fill(template: str, assign: dict) -> str:
    def rep(m):
        name, f = m.group(1), m.group(2)
        if name not in assign:
            raise KeyError(f"slot {name!r} not assigned in {template!r}")
        return form(assign[name], f)

    return SLOT.sub(rep, template)


def expand(seed: dict) -> list[dict]:
    sid, lang = seed["id"], seed["lang"]
    slots = seed.get("slots", {})
    plain = {k: [v for v in s["values"] if not is_rel(v)] for k, s in slots.items()}
    n_inst = min([2] + [len(v) for v in plain.values()]) if slots else 1
    pairs = []

    def add(k, label, cat, stored, query):
        if stored == query:
            raise ValueError(f"{sid}: identical pair {stored!r}")
        pairs.append(
            dict(id=f"{sid}#{k}#{cat}#{len(pairs)}", seed=sid, lang=lang, label=label, category=cat,
                 stored=stored, query=query)
        )

    for k in range(n_inst):
        assign = {name: plain[name][k] for name in slots}
        base = fill(seed["base"], assign)
        paras = [fill(p, assign) for p in seed.get("para", [])]
        for p in paras:
            add(k, "paraphrase", "paraphrase", base, p)
        for name, spec in slots.items():
            alts = [v for v in spec["values"] if v != assign[name] and not is_rel(v)][: MAX_ALTS - 1]
            alts += [v for v in spec["values"] if is_rel(v)][:1]
            for v in alts:
                cat = "relative_time" if is_rel(v) else spec["type"]
                changed = dict(assign, **{name: v})
                add(k, "trap", cat, base, fill(seed["base"], changed))
                if seed.get("para"):
                    add(k, "trap", cat, base, fill(seed["para"][0], changed))
        if seed.get("neg"):
            add(k, "trap", "negation", base, fill(seed["neg"], assign))
        for v in seed.get("variants", []):
            add(k, "trap", v["cat"], base, fill(v["text"], assign))
        if k == 0 and seed.get("tr"):
            add(k, "trap", "language", base, seed["tr"])
    return pairs


def first_base(seed: dict) -> str:
    slots = seed.get("slots", {})
    return fill(seed["base"], {k: [v for v in s["values"] if not is_rel(v)][0] for k, s in slots.items()})


def main():
    seeds, split_of = [], {}
    for split, name in SOURCES.items():
        for s in json.loads((HERE / name).read_text(encoding="utf-8"))["seeds"]:
            seeds.append(s)
            split_of[s["id"]] = split
    ids = [s["id"] for s in seeds]
    assert len(ids) == len(set(ids)), "duplicate seed ids"
    out = {"dev": [], "test": []}
    for s in sorted(seeds, key=lambda s: s["id"]):
        for p in expand(s):
            p["split"] = split_of[s["id"]]
            out[p["split"]].append(p)
    for split in out:
        for lang in ("en", "ru"):
            group = [s for s in sorted(seeds, key=lambda s: s["id"]) if s["lang"] == lang and split_of[s["id"]] == split]
            bases = [(s["id"], first_base(s)) for s in group]
            for j, (sid, base) in enumerate(bases):
                for step in (1, 2):
                    other_id, other = bases[(j + step) % len(bases)]
                    out[split].append(
                        dict(id=f"{sid}#0#unrelated#{other_id}", seed=sid, lang=lang, label="trap", category="unrelated",
                             stored=base, query=other, split=split)
                    )
    manifest = {
        "version": 2,
        "seeds": len(seeds),
        "history": [
            "v1 (2026-12-02): seeds.json split in half by seed; the test half was evaluated once "
            "(static embedder: 2/650 false hits, UB95 1.11%; both 'Кто написал' vs 'Когда написали'), "
            "which exposed the missing interrogative-kind guard.",
            "v2 (2026-12-02): guard added; all of seeds.json is dev; test = seeds.holdout.json, "
            "written after v1 and evaluated once.",
        ],
        "splits": {},
    }
    for split, pairs in out.items():
        path = HERE / f"traps.{split}.jsonl"
        text = "".join(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n" for p in pairs)
        path.write_text(text, encoding="utf-8")
        cats = {}
        for p in pairs:
            cats[p["category"]] = cats.get(p["category"], 0) + 1
        manifest["splits"][split] = {
            "file": path.name,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "seeds": len({p["seed"] for p in pairs}),
            "pairs": len(pairs),
            "traps": sum(p["label"] == "trap" for p in pairs),
            "paraphrases": sum(p["label"] == "paraphrase" for p in pairs),
            "by_lang": {l: sum(p["lang"] == l for p in pairs) for l in ("ru", "en")},
            "by_category": dict(sorted(cats.items())),
        }
    (HERE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split, m in manifest["splits"].items():
        print(f"{split}: {m['pairs']} pairs ({m['traps']} traps, {m['paraphrases']} paraphrases), {m['seeds']} seeds")


if __name__ == "__main__":
    main()
