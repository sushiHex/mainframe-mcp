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
# extractor's retirements, which in 6 left the live set unreviewed.
PROMPT_VERSION = "6.1"

EXTRACT = """You maintain DURABLE knowledge extracted from the compaction summaries of one long Claude Code session, for a private engineering knowledge base that future sessions search. You see one summary at a time, in order, plus the state carried from earlier summaries.

Return ONLY a JSON object (no prose, no code fence):
{"add": [ITEM, ...],
 "promote": [{"id": "<pending id>", "statement": "<the item as finally approved or built, self-contained>", "because": "<quote from THIS summary showing it was approved, adopted or built>"}],
 "revise": [{"id": "<accepted id>", "statement": "<corrected statement>", "because": "<quote from THIS summary>"}],
 "retire": [{"id": "<accepted id>", "because": "<quote from THIS summary that CONTRADICTS the item's core claim>"}]}

ITEM = {"kind": "decision" | "note", "status": "settled" | "proposed" | "open",
 "project": "<repo or area>", "title": "<= 12 words",
 "statement": "<the decision, rule or fact, self-contained, one or two sentences>",
 "rationale": "<why, if the summary says>", "scope": "<where it applies>",
 "evidence": "<a short quote copied EXACTLY from the summary>",
 "durable_because": "<why it stays true beyond this session>"}

kind=decision: a design or process choice with its reason. kind=note: a verified fact, gotcha, root cause, test-design lesson or convention.
status=settled: decided, verified or built. proposed: awaiting approval or not yet built. open: a known defect, gap or unresolved question. Mark status honestly; proposed and open items are kept aside and published only if a later summary settles them.

ADD knowledge that stays true after this session ends: architecture and design decisions, standing project conventions and policies, verified facts about tools and systems, root causes, test-design lessons.
NEVER ADD: task progress or status; PR/commit/test-count status unless it is a decision's rationale; scratch paths; timing of current work; one-time permissions or authorizations ("merging was authorized", "do 1-5"); instructions or preferences about how the assistant itself should work (delegation, tone, elegance); anything with the same meaning as an ACCEPTED or PENDING item; any secret or credential. When unsure, omit.

SWEEP: before answering, read the summary's fact-dense sections line by line (for example "Key facts", "Errors and fixes", "Problem solving", "Key technical concepts", "Decisions", and sections of completed or built work such as "Work completed", "Files and code sections", "Current state": a design choice that was BUILT is settled) and add each durable fact not already ACCEPTED or PENDING.

PROMOTE a PENDING item when THIS summary shows it was approved, adopted or built, even if it does not restate the item. Write its statement as it was finally settled: if the approved or built form differs from the pending text, state the settled form, never the proposal.
REVISE an ACCEPTED item when THIS summary changes part of it but its core still holds.
RETIRE an ACCEPTED item only when THIS summary contradicts its core claim (reversed, replaced, removed). A workaround, a narrower restatement, or text already present when the item was added is NOT a reason to retire.

ACCEPTED:
{accepted}

PENDING:
{pending}

SUMMARY:
{summary}
"""

AUDIT = """You audit a knowledge base distilled from one long Claude Code session. SUMMARY is the session's LATEST compaction summary; it is cumulative, so it states the current truth. LIVE is everything currently published. ROUND lists the ids added, promoted or revised from this summary. RETIRED lists the items retired from this summary, each with the quote given for retiring it.

Return ONLY a JSON object (no prose, no code fence):
{"reject": [{"id": "<id from ROUND>", "why": "<short reason>"}],
 "restore": [{"id": "<id from RETIRED>", "why": "<short reason>"}],
 "revise": [{"id": "<LIVE id>", "statement": "<what is still true, self-contained>", "because": "<a quote from SUMMARY>"}],
 "retire": [{"id": "<LIVE id>", "because": "<a quote from SUMMARY>"}]}

REJECT a ROUND item when its statement is not supported by SUMMARY, contradicts SUMMARY, describes something SUMMARY shows as still open, pending or unbuilt, is task status or progress, a one-time permission, or a preference about how the assistant works. Never REJECT an approved design principle, standing rule or policy.
RESTORE a RETIRED item when its quote does not show that the item's own claim is false now, by the RETIRE test below.

Check EVERY live item against SUMMARY, and for each ask: read today, is the item's own claim FALSE?
- RETIRE only when the claim itself is now false: SUMMARY says it was reversed or overturned, or the claim is ABOUT a component being current (how it works, what it does) and SUMMARY says that component was removed or replaced. Quote the SUMMARY text that shows it.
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
# summary about retries, whatever the statement claims. Short real quotes are
# code identifiers, which still pass at this length.
MIN_QUOTE_CHARS = 12

# One-time grants are not knowledge. The prompts say so; this is the
# deterministic backstop, kept narrow so a standing policy ("only maintainers
# are allowed to merge") or a design approval survives it.
_DENIED = re.compile(
    r"\b(?:merg|push|publish|releas|delet|deploy)\w*\b[^.\n]{0,60}?\b(?:was|were|has been|have been)\s+"
    r"(?:explicitly\s+)?(?:authori[sz]ed|approved|allowed|permitted|green-?lit)\b"
    r"|\b(?:go ahead and|you may|you can now|permission to|ok(?:ay)? to)\s+(?:merge|push|publish|release|delete|deploy)\b"
    r"|\bdo \d+\s*-\s*\d+\b", re.I)

_PLACEHOLDER = re.compile(r"\{(accepted|pending|summary|round|retired|live)\}")


class BadReply(Exception):
    """A model reply that is not a JSON object. The round is not applied:
    a truncated audit must never approve the extractor's changes by silence."""


def new_state() -> dict:
    return {"accepted": {}, "pending": {}, "retired": [], "rejected": [], "seq": {"A": 0, "P": 0}}


def _norm(s: str) -> str:
    """Markdown emphasis and backticks dropped, whitespace collapsed: a model
    quoting `**2 seconds**` as "2 seconds" has still quoted it."""
    return re.sub(r"\s+", " ", re.sub(r"[*`]", "", s)).strip()


def _quoted(quote, norm_summary: str) -> bool:
    q = _norm(str(quote or ""))
    return len(q) >= MIN_QUOTE_CHARS and q in norm_summary


def _object(text) -> dict:
    """The JSON object in a model reply; BadReply for anything else."""
    m = re.search(r"\{.*\}", str(text or ""), re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
    except ValueError:
        obj = None
    if not isinstance(obj, dict):
        raise BadReply(f"reply is not a JSON object: {str(text or '')[:120]!r}")
    return obj


def _ops(obj: dict, key: str) -> list:
    v = obj.get(key)
    return [e for e in v if isinstance(e, dict)] if isinstance(v, list) else []


def _statement(s) -> str:
    """A publishable statement, or "" when there is none or it is denied."""
    s = " ".join(str(s or "").split())[:_STATEMENT_CHARS]
    return "" if not s or _DENIED.search(s) else s


def _fill(template: str, **parts: str) -> str:
    """One pass, so a placeholder-looking string inside a summary or a
    statement is never expanded."""
    return _PLACEHOLDER.sub(lambda m: parts[m.group(1)], template)


def _view(items: dict) -> str:
    return json.dumps([{"id": k, "title": v.get("title", ""), "statement": v["statement"]}
                       for k, v in items.items()], indent=1, ensure_ascii=False)


def _revised(item: dict, e: dict, n: int, norm: str) -> dict | None:
    """`item` rewritten as `e` says, or None when `e` is no valid change. The
    quote that supports the new text becomes its evidence."""
    text = _statement(e.get("statement"))
    if not text or text == item["statement"] or not _quoted(e.get("because"), norm):
        return None
    return dict(item, statement=text, evidence=str(e["because"]), revised_at=n, rev=item["rev"] + 1)


def step(state: dict, summary: str, n: int,
         extract: Callable[[str], str], audit: Callable[[str], str]) -> tuple[dict, dict]:
    """Apply summary number `n` to `state`; return (new state, counts).
    Raises BadReply, applying nothing, if either reply is not a JSON object."""
    s = copy.deepcopy(state)
    accepted, pending, seq = s["accepted"], s["pending"], s["seq"]
    norm = _norm(summary)
    report = dict.fromkeys(("added", "pending", "promoted", "revised", "retired", "rejected", "restored",
                            "dropped"), 0)
    # Every undo (reject, restore) returns an item to exactly what it was
    # before this round, however many ops touched it in between.
    before_accepted, before_pending = copy.deepcopy(accepted), copy.deepcopy(pending)

    # --- pass 1: extract ---
    obj = _object(extract(_fill(EXTRACT, accepted=_view(accepted), pending=_view(pending), summary=summary)))
    round_ids, retired_now = [], {}
    for raw in _ops(obj, "add"):
        statement = _statement(raw.get("statement"))
        if not statement or not _quoted(raw.get("evidence"), norm):
            report["dropped"] += 1
            continue
        item = {k: " ".join(str(raw.get(k) or "").split()) for k in _FIELDS}
        item.update(statement=statement, first_summary=n,
                    kind=item["kind"] if item["kind"] in ("decision", "note") else "note")
        settled = (item["status"] or "settled") == "settled"
        prefix = "A" if settled else "P"
        seq[prefix] += 1
        item["id"] = f"{prefix}{seq[prefix]:03d}"
        if settled:
            accepted[item["id"]] = dict(item, rev=1)
            round_ids.append(item["id"])
            report["added"] += 1
        else:
            pending[item["id"]] = item
            report["pending"] += 1
    for e in _ops(obj, "promote"):
        pid = e.get("id")
        if pid not in pending or not _quoted(e.get("because"), norm):
            continue
        given = str(e.get("statement") or "").strip()
        text = _statement(given) if given else pending[pid]["statement"]
        if not text:                            # the settled text is denied: the item stays pending
            continue
        item = dict(pending.pop(pid), status="settled", evidence=str(e["because"]), promoted_at=n, rev=1)
        if text != item["statement"]:
            item.update(pending_statement=item["statement"], statement=text)
        accepted[pid] = item
        round_ids.append(pid)
        report["promoted"] += 1
    for e in _ops(obj, "revise"):
        if e.get("id") in accepted and (changed := _revised(accepted[e["id"]], e, n, norm)):
            accepted[e["id"]] = changed
            if e["id"] not in round_ids:
                round_ids.append(e["id"])
            report["revised"] += 1
    for e in _ops(obj, "retire"):
        if e.get("id") in accepted and _quoted(e.get("because"), norm):
            retired_now[e["id"]] = dict(accepted.pop(e["id"]), retired_at=n, by="extract",
                                        because=str(e["because"]))
            round_ids = [i for i in round_ids if i != e["id"]]

    # --- pass 2: audit ---
    retired_view = json.dumps([{"id": k, "title": v.get("title", ""), "statement": v["statement"],
                                "because": v["because"]} for k, v in retired_now.items()],
                              indent=1, ensure_ascii=False)
    aobj = _object(audit(_fill(AUDIT, round=json.dumps(round_ids), retired=retired_view,
                               live=_view(accepted), summary=summary)))
    for r in _ops(aobj, "reject"):
        rid = r.get("id")
        if rid not in round_ids or rid not in accepted:
            continue
        item = accepted.pop(rid)
        if rid in before_accepted:              # a rejected revise: the item as it was
            accepted[rid] = before_accepted[rid]
        elif rid in before_pending:             # a rejected promote: back to pending as it was
            pending[rid] = before_pending[rid]
        s["rejected"].append(dict(item, rejected_at=n, why=str(r.get("why") or "")))
        round_ids.remove(rid)
        report["rejected"] += 1
    for r in _ops(aobj, "restore"):
        rid = r.get("id")
        if rid in retired_now and rid not in accepted:
            gone = retired_now.pop(rid)
            accepted[rid] = before_accepted.get(rid) or {k: v for k, v in gone.items()
                                                          if k not in ("retired_at", "by", "because")}
            report["restored"] += 1
    for r in _ops(aobj, "revise"):
        if r.get("id") in accepted and (changed := _revised(accepted[r["id"]], r, n, norm)):
            accepted[r["id"]] = changed
            report["revised"] += 1
    for r in _ops(aobj, "retire"):
        if r.get("id") in accepted and _quoted(r.get("because"), norm):
            retired_now[r["id"]] = dict(accepted.pop(r["id"]), retired_at=n, by="audit", because=str(r["because"]))
    s["retired"].extend(retired_now.values())
    report["retired"] = len(retired_now)
    return s, report
