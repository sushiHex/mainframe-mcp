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
    extract, audit = model(extract_reply), model(audit_reply or {})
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


@pytest.mark.parametrize("reply", ["not json at all", "[1, 2]", '{"add": "x", "promote": [1]}', ""])
def test_malformed_model_output_changes_nothing(reply):
    state, *_ = run(loop.new_state(), {"add": [WATCHER]})
    later, report, _, _ = run(state, reply, reply, n=2)
    assert later["accepted"] == state["accepted"] and later["pending"] == state["pending"]
    assert report["added"] == 0
