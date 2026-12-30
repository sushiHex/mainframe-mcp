"""The distiller's state machine, with both model calls faked: every rule that
decides what the knowledge base holds is tested here without a model."""
import copy
import json

import pytest

from mainframe.distill import loop

SUMMARY = """## Key facts
- The watcher debounces file events for **2 seconds** before indexing.
- `rescan` reconciles the index with the lanes after a restart.
- Merging PR #12 was authorized by the user.

## Work completed
- The scheduler now retries a failed rescan with backoff.
"""


def model(*replies):
    """A fake model call: returns each reply in turn (JSON-encoded) and records
    the prompts it was given."""
    queue = list(replies)

    def call(prompt):
        call.prompts.append(prompt)
        reply = queue.pop(0) if queue else {}
        return reply if isinstance(reply, str) else json.dumps(reply)
    call.prompts = []
    return call


def item(statement, evidence, status="settled", kind="note", title="t"):
    return {"kind": kind, "status": status, "project": "p", "title": title,
            "statement": statement, "evidence": evidence}


WATCHER = item("The watcher debounces file events for 2 seconds.", "debounces file events for 2 seconds")
RESCAN = item("rescan reconciles the index with the lanes after a restart.", "rescan reconciles the index")


def run(state, extract_reply, audit_reply=None, summary=SUMMARY, n=1):
    extract, audit = model(extract_reply), model({} if audit_reply is None else audit_reply)
    out, report = loop.step(state, summary, n, extract, audit)
    return out, report, extract, audit


def test_a_quoted_add_is_accepted_and_an_unquoted_one_is_dropped():
    state, report, _, _ = run(loop.new_state(), {"add": [WATCHER, item("Invented.", "not in the summary")]})
    assert list(state["accepted"]) == ["A001"]
    a = state["accepted"]["A001"]
    assert (a["statement"], a["first_summary"], a["rev"]) == (WATCHER["statement"], 1, 1)
    assert report["added"] == 1 and report["dropped"] == 1


def test_emphasis_backticks_and_whitespace_do_not_break_the_quote_check():
    quoted = item("Debounce is 2 s.", "The watcher debounces   file events for 2 seconds before")
    coded = item("rescan reconciles.", "`rescan` reconciles the index")
    state, *_ = run(loop.new_state(), {"add": [quoted, coded]})
    assert len(state["accepted"]) == 2


def test_a_one_time_authorization_is_never_accepted_but_a_permission_fact_is():
    grant = item("Merging PR #12 was authorized by the user.", "Merging PR #12 was authorized by the user.")
    fact = item("Moving a file needs write permission on both directories.", "rescan reconciles the index")
    state, report, _, _ = run(loop.new_state(), {"add": [grant, fact]})
    assert [a["statement"] for a in state["accepted"].values()] == [fact["statement"]]
    assert report["dropped"] == 1


def test_an_open_item_waits_in_pending_and_a_promote_publishes_the_settled_text():
    proposal = item("The scheduler should retry a failed rescan.", "retries a failed rescan", status="proposed")
    state, *_ = run(loop.new_state(), {"add": [proposal]})
    assert list(state["pending"]) == ["P001"] and not state["accepted"]
    settled = "The scheduler retries a failed rescan with backoff."
    state, report, _, _ = run(state, {"promote": [{"id": "P001", "statement": settled,
                                                    "because": "retries a failed rescan with backoff"}]}, n=2)
    p = state["accepted"]["P001"]
    assert (p["statement"], p["pending_statement"], p["promoted_at"], p["rev"]) == \
        (settled, proposal["statement"], 2, 1)
    assert not state["pending"] and report["promoted"] == 1


def test_a_rejected_promote_returns_to_pending_with_its_original_text():
    proposal = item("The scheduler should retry a failed rescan.", "retries a failed rescan", status="proposed")
    state, *_ = run(loop.new_state(), {"add": [proposal]})
    state, report, _, _ = run(state, {"promote": [{"id": "P001", "statement": "Retries forever.",
                                                    "because": "retries a failed rescan"}]},
                              {"reject": [{"id": "P001", "why": "not built"}]}, n=2)
    assert state["pending"]["P001"]["statement"] == proposal["statement"]
    assert "promoted_at" not in state["pending"]["P001"] and not state["accepted"]
    assert report["rejected"] == 1 and state["rejected"][0]["rejected_at"] == 2


def test_a_rejected_revise_restores_the_prior_text():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    state, *_ = run(state, {"revise": [{"id": "A001", "statement": "The watcher debounces for 5 s.",
                                        "because": "debounces file events"}]},
                    {"reject": [{"id": "A001", "why": "the summary says 2 seconds"}]}, n=2)
    assert state["accepted"]["A001"]["statement"] == WATCHER["statement"]
    assert state["accepted"]["A001"]["rev"] == 1


def test_a_revise_bumps_the_revision():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    state, report, _, _ = run(state, {"revise": [{"id": "A001", "statement": "Debounce: 2 s, then index.",
                                                  "because": "debounces file events"}]}, n=2)
    a = state["accepted"]["A001"]
    assert (a["statement"], a["rev"], a["revised_at"]) == ("Debounce: 2 s, then index.", 2, 2)
    assert report["revised"] == 1


def test_an_audit_revise_or_retire_needs_a_quote_and_a_live_id():
    state, *_ = run(loop.new_state(), {"add": [WATCHER, RESCAN]})
    state, report, _, _ = run(state, {}, {
        "revise": [{"id": "A001", "statement": "Unquoted.", "because": "nowhere in the summary"},
                   {"id": "A002", "statement": "rescan reconciles index and lanes.", "because": "rescan reconciles"}],
        "retire": [{"id": "A001", "because": "nowhere in the summary"}, {"id": "A999", "because": "rescan"}]}, n=2)
    assert state["accepted"]["A001"]["statement"] == WATCHER["statement"]
    assert state["accepted"]["A002"]["statement"] == "rescan reconciles index and lanes."
    assert set(state["accepted"]) == {"A001", "A002"} and report["retired"] == 0


def test_an_audit_retire_moves_the_item_out_of_the_live_set():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    state, report, _, _ = run(state, {}, {"retire": [{"id": "A001", "because": "debounces file events"}]}, n=2)
    assert not state["accepted"] and report["retired"] == 1
    assert (state["retired"][0]["id"], state["retired"][0]["by"], state["retired"][0]["retired_at"]) == \
        ("A001", "audit", 2)


def test_the_auditor_sees_an_extractor_retirement_and_can_restore_it():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    state, report, _, audit = run(state, {"retire": [{"id": "A001", "because": "debounces file events"}]},
                                  {"restore": [{"id": "A001", "why": "the quote supports it"}]}, n=2)
    assert "A001" in audit.prompts[0].split("RETIRED:")[1].split("LIVE:")[0]
    assert state["accepted"]["A001"]["statement"] == WATCHER["statement"]
    assert not state["retired"] and report["restored"] == 1


def test_an_unrestored_extractor_retirement_stays_retired():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    state, report, _, _ = run(state, {"retire": [{"id": "A001", "because": "debounces file events"}]}, n=2)
    assert not state["accepted"] and state["retired"][0]["by"] == "extract" and report["retired"] == 1


def test_ids_continue_across_steps_and_the_input_state_is_not_mutated():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    frozen = copy.deepcopy(state)
    later, *_ = run(state, {"add": [RESCAN]}, n=2)
    assert state == frozen
    assert list(later["accepted"]) == ["A001", "A002"]


def test_the_prompts_carry_the_state_and_the_summary_verbatim():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    braces = SUMMARY + "\nLiteral {accepted} and {live} in the text.\n"
    _, _, extract, audit = run(state, {}, summary=braces, n=2)
    assert WATCHER["statement"] in extract.prompts[0] and braces in extract.prompts[0]
    assert WATCHER["statement"] in audit.prompts[0] and braces in audit.prompts[0]


@pytest.mark.parametrize("reply", [
    "not json at all", "", "[1, 2]", '[{"id": "A001", "why": "still true"}]',
    '{"retire": [{"id": "A001"',                              # truncated
    '{}\n{"restore": [',                                      # an object, then garbage
    'Here you go: {"restore": []}',                           # prose around the object
    '{"restore": {"id": "A001"}}',                            # an op that is not a list
    '{"restore": [["A001"]]}',                                # an element that is not an object
    '{"restore": [{"id": ["A001"]}]}',                        # a field that is not a scalar
    '{"rejects": []}',                                        # an op this pass does not have
    '{"restore": [{"id": "A001", "why": "x"}], "restore": []}',  # a second key erasing the first
    '{"restore": [{"id": "A001", "id": "A002"}]}',
    '{"restore": [{"id": "A001", "why": 5}]}',                # a text field that is not text
])
@pytest.mark.parametrize("which", ["extract", "audit"])
def test_a_reply_that_is_not_exactly_an_object_of_ops_fails_the_round(reply, which):
    """Fail closed: a truncated or misshapen audit must not approve the
    extractor's changes, and a garbled extract must not mark the summary done."""
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    good = {"retire": [{"id": "A001", "because": "debounces file events"}]}
    with pytest.raises(loop.BadReply):
        run(state, reply if which == "extract" else good, reply if which == "audit" else {}, n=2)


def test_an_empty_object_is_a_valid_no_op_and_a_fenced_object_is_read():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    later, report, _, _ = run(state, "{}", "```json\n{}\n```", n=2)
    assert later["accepted"] == state["accepted"] and report["added"] == 0
    fenced = "```json\n" + json.dumps({"add": [RESCAN]}) + "\n```"
    later, report, _, _ = run(state, fenced, n=2)
    assert report["added"] == 1


def test_the_report_counts_proposals_added_this_round():
    proposal = item("The scheduler should retry a failed rescan.", "retries a failed rescan", status="proposed")
    state, report, _, _ = run(loop.new_state(), {"add": [proposal]})
    assert report["proposed"] == 1
    _, report, _, _ = run(state, {}, n=2)
    assert report["proposed"] == 0


def test_every_op_that_is_not_applied_is_counted_as_dropped():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    _, report, _, _ = run(state, {"retire": [{"id": "A001", "because": "retries"}],       # quote too short
                                  "revise": [{"id": "A999", "statement": "x", "because": "debounces file events"}]},
                          {"reject": [{"id": "A001", "why": "not in the round"}]}, n=2)
    assert report["dropped"] == 3


def test_a_quote_too_short_to_locate_anything_is_not_evidence():
    state, report, _, _ = run(loop.new_state(), {"add": [item("Retries are mandatory.", "retries")]})
    assert not state["accepted"] and report["dropped"] == 1


@pytest.mark.parametrize("evidence, ok", [
    ("The cache TTL is 50 minutes", True),
    ("The cache TTL is 5", False),                                   # a prefix of 50 is not a quote of 5
    ("he cache TTL is 50", False),                                   # nor is a word cut at the start
    ("Retry delay is 2*60 seconds", True),
    ("Retry delay is 260 seconds", False),                           # an operator is not emphasis
    ("the *warm* cache", True),
    ("the warm cache", True),                                        # emphasis is
])
def test_a_quote_must_match_whole_words_and_keeps_operators(evidence, ok):
    summary = "The cache TTL is 50 minutes. Retry delay is 2*60 seconds for the *warm* cache."
    state, *_ = run(loop.new_state(), {"add": [item("A cache fact.", evidence)]}, summary=summary)
    assert bool(state["accepted"]) is ok


@pytest.mark.parametrize("reply", [
    {"restore": [{"item_id": "A001", "why": "unrelated"}]},          # a veto that names nothing
    {"reject": [{"why": "unsupported"}]},
    {"revise": [{"id": "A001", "because": "debounces file events"}]},
    {"retire": [{"id": "A001"}]},
])
def test_an_audit_op_missing_a_required_field_fails_the_round(reply):
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    with pytest.raises(loop.BadReply):
        run(state, {"retire": [{"id": "A001", "because": "debounces file events"}]}, reply, n=2)


@pytest.mark.parametrize("add", [
    {"statement": "x", "evidence": "debounces file events"},                       # no status
    dict(WATCHER, status="done"),                                                  # not a status
    {"status": "settled", "evidence": "debounces file events"},                    # no statement
])
def test_an_add_missing_a_required_field_or_with_an_unknown_status_fails_the_round(add):
    with pytest.raises(loop.BadReply):
        run(loop.new_state(), {"add": [add]})


def test_a_statement_already_live_is_not_added_or_revised_into_a_duplicate():
    state, *_ = run(loop.new_state(), {"add": [WATCHER, RESCAN]})
    later, report, _, _ = run(state, {
        "add": [dict(WATCHER, statement="the watcher debounces file events for 2 seconds. ")],
        "revise": [{"id": "A002", "statement": WATCHER["statement"], "because": "rescan reconciles the index"}]}, n=2)
    assert later["accepted"] == state["accepted"] and report["dropped"] == 2


def test_a_statement_differing_only_in_an_operator_is_not_a_duplicate():
    state, report, _, _ = run(loop.new_state(), {"add": [
        item("Retries occur when latency < 50 ms.", "debounces file events"),
        item("Retries occur when latency > 50 ms.", "debounces file events"),
        item("The timeout is 2*60 seconds.", "debounces file events"),
        item("The timeout is 2+60 seconds.", "debounces file events"),
        item("The limit is x**y.", "debounces file events"),
        item("The limit is xy.", "debounces file events"),
        item("The limit is x * y.", "debounces file events"),
        item("The limit is x y.", "debounces file events")]})
    assert len(state["accepted"]) == 8 and report["dropped"] == 0


@pytest.mark.parametrize("reply", [
    '{"retire": [{"id": "A001", "because": "debounces file events", "weight": NaN}]}',
    '{"retire": [{"id": "A001", "because": "debounces file events", "weight": Infinity}]}',
    "[" * 100000 + "]" * 100000,
], ids=["nan", "infinity", "too deep"])
def test_a_reply_that_is_not_strict_json_fails_the_round_like_any_bad_reply(reply):
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    with pytest.raises(loop.BadReply):
        run(state, reply, n=2)


def test_a_null_field_is_the_same_as_an_absent_one():
    proposal = item("The scheduler should retry a failed rescan.", "retries a failed rescan", status="proposed")
    state, *_ = run(loop.new_state(), {"add": [proposal]})
    later, *_ = run(state, {"promote": [{"id": "P001", "statement": None, "because": "retries a failed rescan"}]}, n=2)
    assert later["accepted"]["P001"]["statement"] == proposal["statement"]


@pytest.mark.parametrize("audit", [
    {"reject": [{"id": "A001", "why": "unsupported"}], "retire": [{"id": "A001", "because": "debounces file events"}]},
    {"reject": [{"id": "A001", "why": "unsupported"}],
     "revise": [{"id": "A001", "statement": "Debounce: 9 s.", "because": "debounces file events"}]},
])
def test_the_auditor_gives_each_item_one_disposition(audit):
    """A rejected change returns the item to what it was; a second op on the
    same item in the same reply cannot then undo that rollback."""
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    original = copy.deepcopy(state["accepted"]["A001"])
    later, report, _, _ = run(state, {"revise": [{"id": "A001", "statement": "Debounce is 2 s.",
                                                  "because": "debounces file events"}]}, audit, n=2)
    assert later["accepted"]["A001"] == original and report["rejected"] == 1 and report["dropped"] == 1


@pytest.mark.parametrize("audit", [
    {"restore": [{"id": "A001", "why": "unrelated"}]},
    {"reject": [{"id": "A001", "why": "unsupported"}]},
])
def test_no_rollback_can_make_two_live_items_say_the_same_thing(audit):
    """A statement held before the round stays reserved for the round: undoing
    the round's change to its item brings it back."""
    state, *_ = run(loop.new_state(), {"add": [WATCHER, RESCAN]})
    first = ({"retire": [{"id": "A001", "because": "debounces file events"}]} if "restore" in audit else
             {"revise": [{"id": "A001", "statement": "Debounce is 2 s.", "because": "debounces file events"}]})
    later, report, _, _ = run(state, dict(first, revise=first.get("revise", []) + [
        {"id": "A002", "statement": WATCHER["statement"], "because": "rescan reconciles the index"}]), audit, n=2)
    statements = [a["statement"] for a in later["accepted"].values()]
    assert sorted(statements) == sorted([WATCHER["statement"], RESCAN["statement"]])


def test_a_proposal_is_promoted_only_by_a_later_summary():
    proposal = item("The scheduler should retry a failed rescan.", "retries a failed rescan", status="proposed")
    state, report, _, _ = run(loop.new_state(), {"add": [proposal],
                                                 "promote": [{"id": "P001", "because": "retries a failed rescan"}]})
    assert list(state["pending"]) == ["P001"] and not state["accepted"] and report["dropped"] == 1


def test_a_promote_statement_that_is_not_text_fails_the_round():
    proposal = item("The scheduler should retry a failed rescan.", "retries a failed rescan", status="open")
    state, *_ = run(loop.new_state(), {"add": [proposal]})
    with pytest.raises(loop.BadReply):
        run(state, {"promote": [{"id": "P001", "statement": True, "because": "retries a failed rescan"}]}, n=2)


def test_a_blank_promote_checks_the_stored_text_like_any_other():
    state = loop.new_state()
    state["pending"]["P001"] = dict(item("Merging PR #12 was authorized by the user.", "Merging PR #12 was"),
                                    status="proposed", id="P001")
    state["seq"]["P"] = 1
    later, report, _, _ = run(state, {"promote": [{"id": "P001", "because": "Merging PR #12 was authorized"}]}, n=2)
    assert not later["accepted"] and report["dropped"] == 1


def test_an_overlong_statement_is_dropped_never_cut():
    """Cutting could drop the condition, exception or negation at the end."""
    long = "The watcher debounces file events " + "unless the lane is paused " * 50 + "and never otherwise."
    assert len(long) > 1200 and loop._statement(long) == ""


def test_a_rejected_change_to_a_promoted_item_restores_the_pending_item_exactly():
    proposal = item("The scheduler should retry a failed rescan.", "retries a failed rescan", status="proposed")
    state, *_ = run(loop.new_state(), {"add": [proposal]})
    original = copy.deepcopy(state["pending"]["P001"])
    state, *_ = run(state, {"promote": [{"id": "P001", "because": "retries a failed rescan"}],
                            "revise": [{"id": "P001", "statement": "Nine retries.", "because": "retries a failed"}]},
                    {"reject": [{"id": "P001", "why": "unsupported"}]}, n=2)
    assert state["pending"]["P001"] == original and not state["accepted"]


def retired_section(audit) -> str:
    return audit.prompts[0].split("RETIRED:")[1].split("LIVE:")[0]


def round_section(audit) -> list:
    return json.loads(audit.prompts[0].split("ROUND:")[1].split("RETIRED:")[0])


def test_the_auditor_sees_what_a_reject_would_put_back_and_each_change_with_its_evidence():
    """A reject of a revise republishes the old statement: the auditor must see
    it to know whether rejecting is enough or the item must go."""
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    _, _, _, audit = run(state, {"revise": [{"id": "A001", "statement": "Debounce is 2 s.",
                                             "because": "debounces file events"}],
                                 "add": [RESCAN]}, n=2)
    assert round_section(audit) == [
        {"id": "A002", "statement": RESCAN["statement"], "evidence": RESCAN["evidence"]},
        {"id": "A001", "statement": "Debounce is 2 s.", "evidence": "debounces file events",
         "was": WATCHER["statement"]}]


def test_the_extractor_sees_whether_a_pending_item_is_a_proposal_or_an_open_question():
    state, *_ = run(loop.new_state(), {"add": [
        item("The scheduler should retry a failed rescan.", "retries a failed rescan", status="proposed"),
        item("Why rescan fails is unknown.", "rescan reconciles the index", status="open")]})
    _, _, extract, _ = run(state, {}, n=2)
    pending = json.loads(extract.prompts[0].split("PENDING:")[1].split("SUMMARY:")[0])
    assert [(p["id"], p["status"]) for p in pending] == [("P001", "proposed"), ("P002", "open")]


def test_a_statement_with_a_lone_surrogate_fails_the_round_instead_of_the_state_file():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    with pytest.raises(loop.BadReply):
        run(state, '{"add": [{"kind": "note", "status": "settled", "statement": "x \\ud800 y", '
                   '"evidence": "debounces file events"}]}', n=2)


def test_an_op_that_is_itself_dropped_does_not_use_up_the_item():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    later, report, _, _ = run(state, {}, {
        "revise": [{"id": "A001", "statement": "Debounce is 9 s.", "because": "not in the summary at all"}],
        "retire": [{"id": "A001", "because": "debounces file events"}]}, n=2)
    assert "A001" not in later["accepted"] and report["retired"] == 1 and report["dropped"] == 1


def test_every_further_op_on_a_disposed_item_is_dropped_once():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    gone, *_ = run(state, {"retire": [{"id": "A001", "because": "debounces file events"}]}, n=2)
    back, report, _, _ = run(state, {"retire": [{"id": "A001", "because": "debounces file events"}]}, {
        "restore": [{"id": "A001", "why": "unrelated"}],
        "revise": [{"id": "A001", "statement": "Debounce is 9 s.", "because": "debounces file events"}],
        "retire": [{"id": "A001", "because": "debounces file events"}]}, n=2)
    assert back["accepted"]["A001"] == state["accepted"]["A001"] and report["restored"] == 1
    assert report["dropped"] == 2 and report["revised"] == 0 and not gone["accepted"]


def test_retiring_an_item_changed_this_round_retires_it_as_it_was_and_restore_publishes_that():
    """The retirement wins over the round's change to the same item: RETIRED
    shows the item as it was live, and a restore publishes exactly that, so the
    auditor judges what it restores and no unreviewed change slips through."""
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    original = copy.deepcopy(state["accepted"]["A001"])
    change = {"revise": [{"id": "A001", "statement": "Debounce is 60 s.", "because": "debounces file"}],
              "retire": [{"id": "A001", "because": "debounces file events"}]}
    gone, report, _, audit = run(state, change, n=2)
    assert WATCHER["statement"] in retired_section(audit) and "60 s" not in audit.prompts[0]
    assert gone["retired"][0]["statement"] == WATCHER["statement"] and report["revised"] == 0
    back, report, _, _ = run(state, change, {"restore": [{"id": "A001", "why": "unrelated removal"}]}, n=2)
    assert back["accepted"]["A001"] == original and report["restored"] == 1


def test_the_extractor_retires_only_what_was_accepted_before_the_round():
    proposal = item("The scheduler should retry a failed rescan.", "retries a failed rescan", status="proposed")
    state, *_ = run(loop.new_state(), {"add": [proposal]})
    later, report, _, _ = run(state, {"add": [WATCHER], "promote": [{"id": "P001", "because": "retries a failed"}],
                                      "retire": [{"id": "A001", "because": "debounces file events"},
                                                 {"id": "P001", "because": "retries a failed rescan"}]}, n=2)
    assert set(later["accepted"]) == {"A001", "P001"} and not later["retired"]
    assert report["dropped"] == 2 and report["added"] == report["promoted"] == 1


def test_a_blank_promote_publishes_a_proposal_but_never_an_open_defect():
    """A built proposal can go live as written; a fixed defect's text states the
    defect, so promoting it needs the settled statement."""
    open_item = item("Reports are stale after a restart.", "retries a failed rescan", status="open")
    state, *_ = run(loop.new_state(), {"add": [open_item]})
    state, report, _, _ = run(state, {"promote": [{"id": "P001", "because": "retries a failed rescan"}]}, n=2)
    assert "P001" in state["pending"] and not state["accepted"] and report["dropped"] == 1


def test_a_promote_whose_settled_text_is_denied_stays_pending():
    proposal = item("The scheduler should retry a failed rescan.", "retries a failed rescan", status="proposed")
    state, *_ = run(loop.new_state(), {"add": [proposal]})
    state, report, _, _ = run(state, {"promote": [{"id": "P001", "statement": "Merging the retry PR was authorized.",
                                                   "because": "retries a failed rescan"}]}, n=2)
    assert "P001" in state["pending"] and not state["accepted"] and report["promoted"] == 0


def test_promote_and_revise_carry_their_own_quote_and_a_settled_status():
    proposal = item("The scheduler should retry a failed rescan.", "retries a failed rescan", status="proposed")
    state, *_ = run(loop.new_state(), {"add": [proposal, WATCHER]})
    state, *_ = run(state, {"promote": [{"id": "P001", "because": "retries a failed rescan with backoff"}],
                            "revise": [{"id": "A001", "statement": "Debounce: 2 s.",
                                        "because": "debounces file events for"}]}, n=2)
    p, a = state["accepted"]["P001"], state["accepted"]["A001"]
    assert (p["status"], p["evidence"]) == ("settled", "retries a failed rescan with backoff")
    assert a["evidence"] == "debounces file events for"


def test_a_revise_that_changes_nothing_keeps_the_revision():
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    state, report, _, _ = run(state, {"revise": [{"id": "A001", "statement": WATCHER["statement"],
                                                  "because": "debounces file events"}]}, n=2)
    assert state["accepted"]["A001"]["rev"] == 1 and report["revised"] == 0


@pytest.mark.parametrize("statement", [
    "Merging PR #12 was authorized by the user.",
    "The user authorized merging PR 12.",
    "Permission was granted to push once.",
    "You are approved to merge PR 12.",
    "The user okayed publishing v2.1.0 to PyPI.",
    "You may push once.",
    "Claude can now force-push the branch.",
    "Go ahead and merge PR 12.",
    "Do 1-5.",
    "Do 1–5 now, once.",
    "OK to push this branch once.",
    "The user gave permission to merge PR 12.",
    "Merge PR #12 approved by user.",
    "You may now force push main.",
    "The user approved v2.1 for release.",
    "The user authorized the team to deploy now.",
    "The user approved PR #12 for merge.",
])
def test_the_authorization_backstop_drops_every_one_time_grant(statement):
    assert loop._statement(statement) == ""


@pytest.mark.parametrize("statement", [
    "Authorization uses OAuth device flow.",
    "The user approved the private memory lane design.",
    "Contributors need permission to push to main.",
    "Never grant permission to delete production data.",
    "Moving a file needs write permission on both directories.",
    "Direct pushes are not allowed.",
    "Never merge a PR that is not approved.",
    "Approved snapshots are deleted after 30 days.",
    "You are not allowed to push to main.",
    "It is not OK to push directly to main.",
    "The design was approved because it lets us ship faster.",
])
def test_the_authorization_backstop_keeps_what_grants_nothing(statement):
    assert loop._statement(statement) == statement


@pytest.mark.parametrize("statement", [
    "Only maintainers are allowed to merge to main.",
    "The release process was approved as the permanent policy.",
    "Only approved releases may ship.",
])
def test_a_standing_rule_phrased_as_a_grant_is_dropped_too(statement):
    """The backstop cannot tell a standing rule from a one-time grant when both
    pair a grant verb with an action. It drops both: a missed grant is a
    critical error, a dropped rule is a recall loss."""
    assert loop._statement(statement) == ""
