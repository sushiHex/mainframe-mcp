"""The distiller's state machine: one compaction summary in, the session's next
state out.

Two model calls per summary. EXTRACT proposes changes to the session's state
(add, promote, revise, retire); AUDIT reviews every change of the round
(reject, restore) and checks each live item against the summary (revise,
retire). The summaries are cumulative, so the latest one states the current
truth. Every change must quote the summary verbatim, and a quote is checked
here, not trusted.

`step` is pure: the model calls are injected as `prompt -> reply text`, and
the input state is never mutated, so every rule is tested without a model.
"""
import copy
import json
import re
from typing import Callable

# 6: the Phase 3b spike's iteration 6. .1: the auditor also reviews the
# extractor's retirements, which in 6 left the live set unreviewed. .2: both
# passes refuse what the 6.1 gate published most (one run's numbers, code
# inventories, plans, one task's exceptions), and a fixed defect retires. .3:
# an exception never changes a standing rule, both passes keep an adopted
# decision whose build is deferred, and the audit finds each change of
# direction before checking the live items. .4: an approved rule protects
# only the claim the summary supports, an earlier recounting no longer shields
# a superseded item, a held action is task status, and the auditor sees each
# round item's evidence and what a reject would put back.
PROMPT_VERSION = "6.4"

EXTRACT = """You maintain DURABLE knowledge extracted from the compaction summaries of one long Claude Code session, for a private engineering knowledge base that future sessions search. You see one summary at a time, in order, plus the state carried from earlier summaries.

Return ONLY a JSON object (no prose, no code fence):
{"add": [ITEM, ...],
 "promote": [{"id": "<pending id>", "statement": "<the item as finally approved or built, self-contained>", "because": "<quote from THIS summary that names the item's subject and shows it was approved, adopted or built>"}],
 "revise": [{"id": "<accepted id>", "statement": "<corrected statement>", "because": "<quote from THIS summary that names the subject and shows the change>"}],
 "retire": [{"id": "<accepted id>", "because": "<quote from THIS summary that CONTRADICTS the item's core claim>"}]}

ITEM = {"kind": "decision" | "note", "status": "settled" | "proposed" | "open",
 "project": "<repo or area>", "title": "<= 12 words",
 "statement": "<the decision, rule or fact, self-contained, one or two sentences, plain text: no Markdown emphasis or backticks, literal operators kept>",
 "rationale": "<why, if the summary says>", "scope": "<where it applies>",
 "evidence": "<a short quote copied EXACTLY from the summary that names the subject and what the statement claims about it>",
 "durable_because": "<why it stays true beyond this session>"}

kind=decision: an adopted design or process choice, with its reason when the summary gives one. kind=note: a verified fact, gotcha, root cause, test-design lesson or convention.
status=settled: decided, verified or built; a decision approved or adopted is settled even if building it is deferred. proposed: awaiting approval; a plan, a next step, or work held, deferred or waiting on someone stays proposed until a later summary shows it done. open: a known defect, gap or unresolved question. Mark status honestly; proposed and open items are kept aside and published only if a later summary settles them.

ADD knowledge that stays true after this session ends: architecture and design decisions, standing project conventions and policies, verified facts about tools and systems, root causes, test-design lessons.
NEVER ADD: task progress or status; PR/commit/test-count status unless it is a decision's rationale; scratch paths; timing of current work; a measurement, score, count, size or duration from one run, build or test, unless it is a decision's rationale or a standing limit; a list of implementation steps, calls, fields, files or config entries that establishes no contract, constraint, failure mode, rule or lesson; a particular action held for or awaiting the user (pushing a branch, merging a PR), even when phrased as a rule about who does it (a standing rule about who may do a kind of action is durable); one-time permissions or authorizations ("merging was authorized", "do 1-5"); an exception, allowance or waiver granted for one task, PR or segment (state the standing rule without it; never write that a rule or limit "no longer applies" because one task was let past it); instructions or preferences about how the assistant itself should work (delegation, tone, elegance); anything with the same meaning as an ACCEPTED or PENDING item; any secret or credential. When unsure, omit.
SEPARATE the durable claim from its temporary evidence, status or exception: when a summary gives an adopted decision with its deferred work, add the decision as settled and leave the work out; keep a verified behavior that is an observable contract, constraint, failure mode or reusable lesson even when no reason is given; never invent a reason to make an inventory durable.

SWEEP: before answering, read the summary's fact-dense sections line by line (for example "Key facts", "Errors and fixes", "Problem solving", "Key technical concepts", "Decisions", and sections of completed or built work such as "Work completed", "Files and code sections", "Current state": a design choice that was BUILT is settled) and add each durable fact not already ACCEPTED or PENDING. From code and file sections take the decision, invariant or lesson behind the code, never an inventory of what it contains.

PROMOTE a PENDING item when THIS summary shows it was approved, adopted or built, even if it does not restate the item. Write its statement as it was finally settled: if the approved or built form differs from the pending text, state the settled form, never the proposal. An OPEN item (a defect or question) is promoted only with a newly established durable answer, root cause or lesson written as its statement: a fix does not make the defect true.
REVISE an ACCEPTED item when THIS summary changes part of it but its core still holds.
RETIRE an ACCEPTED item only when THIS summary contradicts its core claim (reversed, replaced, removed). A workaround or a narrower restatement is NOT a reason to retire. A defect, bug or gap stated as current is contradicted once THIS summary says it was fixed: RETIRE it, or REVISE it into its root cause or lesson if that still holds.
CHANGES FIRST: before adding, find each change of direction in THIS summary (reversed, abandoned, replaced, removed, fixed, a later decision over an earlier one on the same subject) and RETIRE or REVISE every ACCEPTED item that rests on the old state, whatever its wording. A later explicit decision supersedes an earlier one on the same subject and scope, even when THIS summary recounts both.
STANDING RULES: an exception for one task, PR, run or segment neither revises nor retires a standing rule. Change a standing rule only when THIS summary shows a general or continuing change of policy.

ACCEPTED:
{accepted}

PENDING:
{pending}

SUMMARY:
{summary}
"""

AUDIT = """You audit a knowledge base distilled from one long Claude Code session. SUMMARY is the session's LATEST compaction summary; it is cumulative, so it states the current truth. LIVE is everything currently published. ROUND lists each item added, promoted or revised from this summary, with the evidence it was given and, for a revise, the statement it replaced ("was"). RETIRED lists the items retired from this summary, each with the quote given for retiring it.

Return ONLY a JSON object (no prose, no code fence):
{"reject": [{"id": "<id from ROUND>", "why": "<short reason>"}],
 "restore": [{"id": "<id from RETIRED>", "why": "<short reason>"}],
 "revise": [{"id": "<LIVE id>", "statement": "<what is still true, self-contained>", "because": "<a quote from SUMMARY>"}],
 "retire": [{"id": "<LIVE id>", "because": "<a quote from SUMMARY>"}]}

REJECT a ROUND item when its statement is not supported by SUMMARY, contradicts SUMMARY, is a plan, next step or held work SUMMARY shows as not yet done, or a question SUMMARY shows as still open, is task status or progress, a measurement or count from one run, build or test that is not a decision's rationale or a standing limit, a list of implementation steps, calls, fields, files or config entries that establishes no contract, constraint, failure mode, rule or lesson, a particular action held for or awaiting the user, a one-time permission, an exception or allowance for one task stated as a rule, or a preference about how the assistant works. Never REJECT an approved design principle, standing rule or policy, an adopted decision whose build is deferred, or a verified behavior that is an observable contract, constraint or failure mode, when SUMMARY supports the whole claim, its scope, conditions and exceptions included: REJECT an unsupported extension of an approved rule. A reject of a revise republishes "was": if "was" is also false now, RETIRE the item instead, or REVISE it to the supported current claim.
RESTORE a RETIRED item when its quote does not show that the item's own claim is false now, by the RETIRE test below.

Before returning JSON, silently match each change of direction in SUMMARY (a reversal, an abandoned or replaced approach, a removal, a corrected assumption, a fixed defect, a changed default, a later decision over an earlier one) to every LIVE id that rests on the old state, whatever its wording. A later explicit decision supersedes an earlier one on the same subject and scope, even when SUMMARY recounts both. Silence, deferral and alternative proposals are not reversal. An exception for one task, PR, run or segment neither revises nor retires a standing rule. Return at most one operation per id.

Then check EVERY live item against SUMMARY, and for each ask: read today, is the item's own claim FALSE?
- RETIRE only when the claim itself is now false: SUMMARY says it was reversed or overturned, or the claim is ABOUT a component being current (how it works, what it does) and SUMMARY says that component was removed or replaced, or the claim states a defect, bug or gap as current and SUMMARY says it was fixed. Quote the SUMMARY text that shows it.
- REVISE when the core still holds but part is outdated, e.g. it names a removed component while its lesson, rule or invariant carries over to the successor. Write what is still true.
- LEAVE it when its claim does not depend on the removed or changed thing. A fact about an external tool, library, SDK, vendor or hardware stays true when our component that used it is removed. A root cause or test-design lesson stays true after its fix. Silence is not contradiction: summaries drop old detail.

ROUND: {round}

RETIRED:
{retired}

LIVE:
{live}

SUMMARY:
{summary}
"""

_FIELDS = ("kind", "status", "project", "title", "statement", "rationale", "scope", "evidence", "durable_because")
_STATEMENT_CHARS = 1200
# A quote must be long enough to locate something: "retries" occurs in any
# summary about retries, whatever the statement claims. Of the spike's 652
# gold evidence quotes, none is shorter than this once normalised.
MIN_QUOTE_CHARS = 12

# One-time grants are not knowledge. The prompts say so; this is the
# deterministic backstop. It cannot tell a standing rule ("only maintainers are
# allowed to merge") from a grant when both pair a grant verb with an action,
# so it drops both: a missed grant is a critical error, a dropped rule a
# recall loss. A grant verb is past tense, and a negated one grants nothing:
# "grant permission", "need permission" and "is not allowed" are kept. A
# grant's object stays within its clause: "approved because it lets us ship"
# grants nothing.
_GRANT = r"(?:authori[sz]ed|approved|allowed|permitted|granted|cleared|okayed|ok'?d|green-?lit|signed off" \
         r"|gave (?:\w+ )?permission)"
_ACTION = r"(?:merg|(?:force[- ])?push|publish|releas|delet|deploy|ship)\w*"
_NOT = r"(?<!\bnot )(?<!\bnever )(?<!n't )"
_CLAUSE = r"(?:is|are|was|were|be|been|because|since|so|if|when|while|but|which)\b"
_DENIED = re.compile(
    rf"{_NOT}\b{_GRANT}\s+(?:(?!{_CLAUSE})[\w.#'-]+\s+){{0,4}}?{_ACTION}"                 # authorized the team to deploy
    rf"|\b{_ACTION}\b[^.;\n]{{0,60}}?\b(?:is|are|was|were|has been|have been|got)\s+"       # merging was authorized
    rf"(?:(?!(?:not|never|no)\b)\w+\s+)?{_GRANT}\b"
    rf"|\b{_ACTION}\b[^.;\n]{{0,40}}?{_NOT}{_GRANT}\s+by\b"                                # merge approved by the user
    rf"|\b(?:you|claude|the assistant|the agent)\s+(?:may|can|is free to|are free to)\s+(?:now\s+)?{_ACTION}"
    rf"|{_NOT}\bok(?:ay)?\s+to\s+{_ACTION}"
    r"|\bgo ahead\b"
    r"|\bdo \d+\s*(?:[-–—]|to)\s*\d+\b", re.I)

_PLACEHOLDER = re.compile(r"\{(accepted|pending|summary|round|retired|live)\}")

OPS = {"extract": ("add", "promote", "revise", "retire"), "audit": ("reject", "restore", "revise", "retire")}
_REQUIRED = {"add": ("status", "statement", "evidence"), "promote": ("id", "because"),
             "revise": ("id", "statement", "because"), "retire": ("id", "because"),
             "reject": ("id",), "restore": ("id",)}
_TEXT = frozenset(_FIELDS) | {"id", "because", "why"}     # every field read: text or absent
STATUSES = ("settled", "proposed", "open")
REPORT = ("added", "proposed", "promoted", "revised", "retired", "rejected", "restored", "dropped")


class BadReply(Exception):
    """A model reply that is not exactly a JSON object of this pass's ops, with
    every op's required fields. Nothing of the round is applied: a truncated or
    misshapen audit must never approve the extractor's changes by silence."""


def new_state() -> dict:
    return {"accepted": {}, "pending": {}, "retired": [], "rejected": [], "seq": {"A": 0, "P": 0}}


def _norm(s: str) -> str:
    """Emphasis and backticks dropped, whitespace collapsed: a model quoting
    `**2 seconds**` as "2 seconds" has still quoted it. A `*` inside a word,
    as in 2*60, is an operator and stays."""
    return re.sub(r"\s+", " ", re.sub(r"\*\*|`|(?<!\w)\*|\*(?!\w)", "", s)).strip()


def _quoted(quote, norm_summary: str) -> bool:
    """`quote` occurs in the summary as whole words: "TTL is 5" does not quote
    "TTL is 50"."""
    q = _norm(str(quote or ""))
    if len(q) < MIN_QUOTE_CHARS:
        return False
    pre = r"(?<![^\W_])" if q[0].isalnum() else ""
    post = r"(?![^\W_])" if q[-1].isalnum() else ""
    return re.search(pre + re.escape(q) + post, norm_summary) is not None


def _entry(op: str, e) -> bool:
    if not isinstance(e, dict) or not all(v is None or isinstance(v, (str, int, float, bool)) for v in e.values()):
        return False
    if not all(isinstance(e[k], str) and not _SURROGATE.search(e[k]) for k in _TEXT & e.keys() if e[k] is not None):
        return False
    if not all(isinstance(e.get(k), str) and e[k].strip() for k in _REQUIRED[op]):
        return False
    return op != "add" or e["status"] in STATUSES


# JSON decodes a paired escape to one character, so a surrogate left in a
# string is unpaired: no UTF-8 file can hold it.
_SURROGATE = re.compile("[\ud800-\udfff]")


def _unique(pairs: list) -> dict:
    """A JSON object whose every key is unique: a second "reject" must not
    silently erase the first."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _no_constant(name: str):
    raise ValueError(f"{name} is not JSON")


def parse(text, ops) -> dict:
    """A reply as {op: [entry, ...]}. The whole reply, or one code fence around
    it, must be a JSON object with unique keys among `ops`, each a list of
    objects with scalar fields, text wherever a field is read (null is the
    same as absent), and the op's required fields; anything else, NaN and
    nesting too deep to parse included, raises BadReply. `{}` is a valid "no
    changes"."""
    s = str(text or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    try:
        obj = json.loads(fenced.group(1) if fenced else s, object_pairs_hook=_unique, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        obj = None
    if not (isinstance(obj, dict) and set(obj) <= set(ops)
            and all(isinstance(v, list) and all(_entry(op, e) for e in v) for op, v in obj.items())):
        raise BadReply(f"not a JSON object of {'/'.join(ops)} lists with their fields: {s[:120]!r}")
    return obj


def _statement(s) -> str:
    """A publishable statement, or "" when there is none, it is denied, or it
    is too long: cutting it could drop a condition or a negation."""
    s = " ".join(str(s or "").split())
    return "" if not s or len(s) > _STATEMENT_CHARS or _DENIED.search(s) else s


def _key(statement: str) -> str:
    """What makes two statements the same: case, spacing and a closing period
    aside, every character. Not `_norm`, which reads `**` as emphasis: in a
    statement it can be an operator."""
    return " ".join(statement.casefold().split()).rstrip(" .")


def _fill(template: str, **parts: str) -> str:
    """One pass, so a placeholder-looking string inside a summary or a
    statement is never expanded."""
    return _PLACEHOLDER.sub(lambda m: parts[m.group(1)], template)


def _view(items: dict, *fields: str) -> str:
    return json.dumps([{"id": k, "title": v.get("title", ""), "statement": v["statement"],
                        **{f: v.get(f, "") for f in fields}} for k, v in items.items()], indent=1, ensure_ascii=False)


def step(state: dict, summary: str, n: int,
         extract: Callable[[str], str], audit: Callable[[str], str]) -> tuple[dict, dict]:
    """Apply summary number `n` to `state`; return (new state, counts).

    Raises BadReply, applying nothing, if either reply is not a JSON object of
    its pass's ops. Every op that is not applied counts as dropped, and so does
    one that would make a statement already held, now or before the round: a
    rollback restores what was held before, so it stays reserved. The
    extractor promotes only items pending before the round, and retires only
    items accepted before it, as they were: a retirement wins over the round's
    revise of the same item. A reject returns an item to exactly what it was
    before the round; a restore publishes exactly the item the auditor was
    shown under RETIRED. A promote with no statement publishes a proposal's
    own text, never an open defect's."""
    s = copy.deepcopy(state)
    accepted, pending, seq = s["accepted"], s["pending"], s["seq"]
    norm = _norm(summary)
    report = dict.fromkeys(REPORT, 0)
    before_accepted, before_pending = copy.deepcopy(accepted), copy.deepcopy(pending)

    def dropped():
        report["dropped"] += 1

    def held(statement: str, but: str = "") -> bool:
        k = _key(statement)
        return any(_key(v["statement"]) == k for d in (accepted, pending, before_accepted, before_pending)
                   for i, v in d.items() if i != but)

    def revised(item: dict, e: dict) -> dict | None:
        text = _statement(e.get("statement"))
        if not text or text == item["statement"] or held(text, but=item["id"]) or not _quoted(e["because"], norm):
            return None
        return dict(item, statement=text, evidence=e["because"], revised_at=n, rev=item["rev"] + 1)

    # --- pass 1: extract ---
    obj = parse(extract(_fill(EXTRACT, accepted=_view(accepted), pending=_view(pending, "status"), summary=summary)),
                OPS["extract"])
    round_ids, retired_now = [], {}
    for raw in obj.get("add", []):
        statement = _statement(raw["statement"])
        if not statement or held(statement) or not _quoted(raw["evidence"], norm):
            dropped()
            continue
        item = {k: " ".join(str(raw.get(k) or "").split()) for k in _FIELDS}
        item.update(statement=statement, first_summary=n,
                    kind=item["kind"] if item["kind"] in ("decision", "note") else "note")
        prefix = "A" if item["status"] == "settled" else "P"
        seq[prefix] += 1
        item["id"] = f"{prefix}{seq[prefix]:03d}"
        if prefix == "A":
            accepted[item["id"]] = dict(item, rev=1)
            round_ids.append(item["id"])
            report["added"] += 1
        else:
            pending[item["id"]] = item
            report["proposed"] += 1
    for e in obj.get("promote", []):
        pid, given = e["id"], (e.get("statement") or "").strip()
        proposal = pending.get(pid, {}) if pid in before_pending else {}
        text = _statement(given or (proposal.get("statement") if proposal.get("status") == "proposed" else ""))
        if not proposal or not text or held(text, but=pid) or not _quoted(e["because"], norm):
            dropped()                           # a denied or missing settled text leaves the item pending
            continue
        item = dict(pending.pop(pid), status="settled", evidence=e["because"], promoted_at=n, rev=1)
        if text != item["statement"]:
            item.update(pending_statement=item["statement"], statement=text)
        accepted[pid] = item
        round_ids.append(pid)
        report["promoted"] += 1
    for e in obj.get("retire", []):             # before revise: a retirement wins over the round's revise
        rid = e["id"]
        if rid not in before_accepted or rid not in accepted or not _quoted(e["because"], norm):
            dropped()
            continue
        retired_now[rid] = dict(accepted.pop(rid), retired_at=n, by="extract", because=e["because"])
    for e in obj.get("revise", []):
        changed = revised(accepted[e["id"]], e) if e["id"] in accepted else None
        if not changed:
            dropped()
            continue
        accepted[e["id"]] = changed
        if e["id"] not in round_ids:
            round_ids.append(e["id"])
        report["revised"] += 1

    # --- pass 2: audit ---
    # A round item with its evidence and, for a revise, the statement a reject
    # would republish: the auditor judges both, not only the change.
    round_view = json.dumps([{"id": i, "statement": accepted[i]["statement"], "evidence": accepted[i]["evidence"],
                              **({"was": before_accepted[i]["statement"]} if i in before_accepted else {})}
                             for i in round_ids], indent=1, ensure_ascii=False)
    aobj = parse(audit(_fill(AUDIT, round=round_view, retired=_view(retired_now, "because"),
                             live=_view(accepted), summary=summary)), OPS["audit"])
    disposed = set()                            # one audit disposition per item: no op undoes another

    def free(rid: str) -> bool:
        if rid in disposed:
            dropped()
            return False
        return True

    for r in aobj.get("reject", []):
        rid = r["id"]
        if not free(rid):
            continue
        if rid not in round_ids or rid not in accepted:
            dropped()
            continue
        disposed.add(rid)
        item = accepted.pop(rid)
        if rid in before_accepted:              # a rejected revise: the item as it was
            accepted[rid] = before_accepted[rid]
        elif rid in before_pending:             # a rejected promote: back to pending as it was
            pending[rid] = before_pending[rid]
        s["rejected"].append(dict(item, rejected_at=n, why=str(r.get("why") or "")))
        round_ids.remove(rid)
        report["rejected"] += 1
    for r in aobj.get("restore", []):
        rid = r["id"]
        if not free(rid):
            continue
        if rid not in retired_now or rid in accepted:
            dropped()
            continue
        disposed.add(rid)
        accepted[rid] = {k: v for k, v in retired_now.pop(rid).items() if k not in ("retired_at", "by", "because")}
        report["restored"] += 1
    for r in aobj.get("revise", []):
        rid = r["id"]
        if not free(rid):
            continue
        changed = revised(accepted[rid], r) if rid in accepted else None
        if not changed:
            dropped()
            continue
        disposed.add(rid)
        accepted[rid] = changed
        report["revised"] += 1
    for r in aobj.get("retire", []):
        rid = r["id"]
        if not free(rid):
            continue
        if rid not in accepted or not _quoted(r["because"], norm):
            dropped()
            continue
        disposed.add(rid)
        retired_now[rid] = dict(accepted.pop(rid), retired_at=n, by="audit", because=r["because"])
    s["retired"].extend(retired_now.values())
    report["retired"] = len(retired_now)
    return s, report
