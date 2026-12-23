"""MemoryThreadStore behaviour and Memory Service call counts, against the in-memory fake."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from datarobot.application_utils.persistence import DRMemoryNotFoundError, DRMemoryServiceError

from backend.platform import threads as threads_mod
from backend.platform.memory import MemoryContext
from backend.platform.threads import DEFAULT_TITLE, MemoryThreadStore, _join
from core.storage import RunBusy
from tests.conftest import fake_settings
from tests.fakes.memory import FakeMemoryService

ALICE = "user:alice"
BOB = "user:bob"
INTERRUPT = [{"id": "int-1", "reason": "tool_approval", "value": {"tool": "send_message"}}]
STAMP = {"thread_id": "t1", "run_id": "r1", "owner": ALICE, "retention_class": "content", "layout_version": 1}


def msg(mid: str, role: str, content: str) -> dict:
    return {"id": mid, "role": role, "content": content}


TURN_1 = [msg("m1", "user", "Hello there"), msg("m2", "assistant", "Hi!")]
TURN_2 = [*TURN_1, msg("m3", "user", "And again"), msg("m4", "assistant", "Sure.")]


async def test_a_run_whose_thread_another_run_took_over_writes_nothing(memory, fake):
    """Run x's record read stale and run y took the thread over: x's beat tells x to stop, and
    neither the beat nor x's end touches y's record."""
    store = MemoryThreadStore(memory)
    x = await store.start_run(ALICE, "t1", "x", [msg("m1", "user", "Hi")])
    [session] = fake.live("//da-thread/")
    session.metadata["heartbeat_at"] = "2000-01-01T00:00:00+00:00"  # x's process stopped beating
    await store.start_run(ALICE, "t1", "y", [msg("m2", "user", "Again")])
    y_record = dict(session.metadata)
    assert await store.heartbeat(x)
    await store.finish_run(x, "cancelled")
    assert session.metadata == y_record


async def test_ensure_thread_is_idempotent(memory, fake):
    store = MemoryThreadStore(memory)
    first = await store.ensure_thread(ALICE, "t1", "Custom")
    second = await store.ensure_thread(ALICE, "t1")
    third = await store.ensure_thread(ALICE, "t1", "Other")
    assert first == second == third == {"thread_id": "t1", "title": "Custom"}
    assert len(fake.live("//da-thread/")) == 1


async def test_save_new_thread_costs_five_calls(memory, fake):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_1, None, new_thread=True)
    assert fake.total() == 5, fake.calls  # session POST + one message batch + PATCH + title POST + PATCH
    history = await store.history(ALICE, "t1")
    assert history["messages"] == TURN_1
    assert history["interrupt"] is None


async def test_save_warm_thread_costs_four_calls(memory, fake):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_1, None, new_thread=True)
    fake.reset_calls()
    await store.save(ALICE, "t1", [*TURN_1, msg("m3", "user", "More")], None)
    assert fake.total() == 4, fake.calls  # find + event list + batch + PATCH
    assert [m["id"] for m in (await store.history(ALICE, "t1"))["messages"]] == ["m1", "m2", "m3"]


@pytest.mark.parametrize(
    ("title", "listed"), [(None, "Hello there"), (DEFAULT_TITLE, "Hello there"), ("Custom", "Custom")]
)
async def test_save_adopts_session_created_through_threads_api(memory, title, listed):
    store = MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1", title)
    await store.save(ALICE, "t1", TURN_1, None, new_thread=True)
    threads = await store.list_threads(ALICE)
    assert [(t["thread_id"], t["title"]) for t in threads] == [("t1", listed)]
    assert (await store.history(ALICE, "t1"))["messages"] == TURN_1


async def test_save_patches_changed_and_deletes_removed_messages(memory, fake):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_2, None, new_thread=True)
    edited = [TURN_2[0], msg("m2", "assistant", "Hi, edited"), TURN_2[2]]
    await store.save(ALICE, "t1", edited, None, run=await store.start_run(ALICE, "t1", "r1", []))
    assert (await store.history(ALICE, "t1"))["messages"] == edited
    changed = fake.live("//da-thread/")[0].events[1]["body"]
    assert STAMP.items() <= changed.items()  # the run that wrote it last


async def test_history_returns_stored_order_then_stragglers(memory, fake):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_2, None, new_thread=True)
    session = next(iter(fake.live("//da-thread/")))
    session.metadata["message_order"] = ["m3", "m1"]  # m2 and m4 are unlisted stragglers
    ids = [m["id"] for m in (await store.history(ALICE, "t1"))["messages"]]
    assert ids == ["m3", "m1", "m2", "m4"]


async def test_history_of_unknown_thread_is_empty(memory):
    assert await MemoryThreadStore(memory).history(ALICE, "nope") == {"messages": [], "interrupt": None, "state": None}


async def test_list_threads_is_sorted_and_scoped(memory):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "old", TURN_1, None, new_thread=True)
    await store.save(ALICE, "new", TURN_1, None, new_thread=True)
    await store.save(BOB, "bobs", TURN_1, None, new_thread=True)
    await store.rename(ALICE, "new", "Newest")
    alice = await store.list_threads(ALICE)
    assert [t["thread_id"] for t in alice] == ["new", "old"]
    assert alice[0]["title"] == "Newest"
    assert [t["thread_id"] for t in await store.list_threads(BOB)] == ["bobs"]


async def test_same_thread_id_under_two_users_is_two_threads(memory):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_1, None, new_thread=True)
    assert (await store.history(BOB, "t1"))["messages"] == []
    assert await store.rename(BOB, "t1", "Not yours") is False


async def test_rename_and_delete_report_whether_found(memory):
    store = MemoryThreadStore(memory)
    assert await store.rename(ALICE, "t1", "x") is False
    assert await store.delete(ALICE, "t1") is False
    await store.ensure_thread(ALICE, "t1")
    assert await store.rename(ALICE, "t1", "Renamed") is True
    assert (await store.list_threads(ALICE))[0]["title"] == "Renamed"
    assert await store.delete(ALICE, "t1") is True
    assert await store.list_threads(ALICE) == []
    assert await store.delete(ALICE, "t1") is False


async def test_rename_survives_a_concurrent_write(memory, fake):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    fake.before_patch(lambda: other.rename(ALICE, "t1", "Theirs"))
    assert await store.rename(ALICE, "t1", "Mine") is True
    assert fake.statuses[409] == 2  # their title over ours, then our stale thread record
    assert (await store.list_threads(ALICE))[0]["title"] == "Theirs"  # the title written last


async def test_a_start_that_another_start_beats_to_the_write_is_refused(memory, fake):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    fake.before_patch(lambda: other.start_run(ALICE, "t1", "r2", [msg("m2", "user", "Theirs")]))
    with pytest.raises(RunBusy):  # the conflict's re-read finds the thread busy
        await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Mine")])
    assert fake.statuses[409] == 1
    record = await store.run_record(ALICE, "t1")
    assert record is not None and record["run_id"] == "r2"


async def test_a_start_whose_thread_another_start_creates_first_is_refused(memory, fake):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    fake.before_post(lambda: other.start_run(ALICE, "t1", "r2", [msg("m2", "user", "Theirs")]))
    fake.fault("POST", "sessions/", status=500, match=lambda request, _: b"da-app" in request.content)  # its title
    with pytest.raises(RunBusy):  # its create adopts the thread the other start made, which is busy
        await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Mine")])
    record = await store.run_record(ALICE, "t1")
    assert record is not None and record["run_id"] == "r2"
    assert (await store.list_threads(ALICE))[0]["title"] == DEFAULT_TITLE  # not the refused start's message


async def test_a_cancel_never_marks_the_run_that_replaced_its_target(memory, fake):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    first = await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")])

    async def replace() -> None:  # r1 ends and r2 starts between the cancel's read and its PATCH
        await store.finish_run(first, "completed")
        await store.start_run(ALICE, "t1", "r2", [msg("m2", "user", "Next")])

    fake.before_patch(replace)
    assert await other.request_cancel(ALICE, "t1") is False
    assert fake.live("//da-thread/")[0].metadata["cancel_run_id"] == ""


async def test_a_cancel_on_a_thread_deleted_meanwhile_finds_no_run(memory, fake):
    store = MemoryThreadStore(memory)
    await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")])
    fake.before_patch(lambda: store.delete(ALICE, "t1"))  # between the cancel's read and its PATCH
    assert await MemoryThreadStore(memory).request_cancel(ALICE, "t1") is False


async def test_a_start_takes_a_stale_record_over(memory, monkeypatch):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)  # other: another process
    await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "One")])
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.001)
    await asyncio.sleep(0.01)  # the first run went quiet
    await other.start_run(ALICE, "t1", "r2", [msg("m2", "user", "Two")])
    record = await store.run_record(ALICE, "t1")
    assert record is not None and record["run_id"] == "r2"


async def test_a_cancel_needs_a_fresh_record(memory, monkeypatch):
    store = MemoryThreadStore(memory)
    await store.start_run(ALICE, "t1", "r1", [msg("m1", "user", "Hi")])
    monkeypatch.setattr(threads_mod, "HEARTBEAT_SECONDS", 0.001)
    await asyncio.sleep(0.01)  # the record reads stale: its replica likely died
    assert await store.request_cancel(ALICE, "t1") is False


async def test_interrupt_round_trip(memory):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_1, INTERRUPT, new_thread=True)
    assert (await store.history(ALICE, "t1"))["interrupt"] == INTERRUPT
    assert (await store.list_threads(ALICE))[0]["pending_interrupt"] is True

    await store.save(ALICE, "t1", TURN_2, None)  # the explicit None must reach the service
    assert (await store.history(ALICE, "t1"))["interrupt"] is None
    assert (await store.list_threads(ALICE))[0]["pending_interrupt"] is False


async def test_interrupt_clears_despite_a_concurrent_write(memory, fake):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_1, INTERRUPT, new_thread=True)
    fake.before_patch(lambda: other.rename(ALICE, "t1", "Renamed meanwhile"))
    await store.save(ALICE, "t1", TURN_2, None)
    assert fake.statuses[409] == 2  # the renamed title's create, then our stale thread record
    history = await store.history(ALICE, "t1")
    assert history["interrupt"] is None
    assert [m["id"] for m in history["messages"]] == ["m1", "m2", "m3", "m4"]
    assert (await store.list_threads(ALICE))[0]["title"] == "Renamed meanwhile"


async def test_new_thread_title_defaults_without_user_text(memory):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", [msg("a1", "assistant", "Welcome")], None, new_thread=True)
    assert (await store.list_threads(ALICE))[0]["title"] == DEFAULT_TITLE


async def test_a_title_is_a_content_document_not_in_the_thread_record(memory, fake):
    store = MemoryThreadStore(memory)
    await store.start_run(ALICE, "t1", "r1", TURN_1[:1])
    [thread], [doc] = fake.live("//da-thread/"), fake.live("//da-app/")
    assert "Hello there" not in json.dumps(thread.metadata) and thread.metadata["layout_version"] == 1
    data = doc.metadata["data"]
    assert data == {**STAMP, "created_at": data["created_at"], "title": "Hello there"} and data["created_at"]
    await store.rename(ALICE, "t1", "Mine")
    assert "Mine" not in json.dumps(thread.metadata)
    assert (doc.metadata["data"]["title"], doc.metadata["data"]["run_id"]) == ("Mine", "")  # no run wrote it
    del thread.metadata["titled"]  # as after a write by an earlier version, which drops the field
    assert (await store.list_threads(ALICE))[0]["title"] == "Mine"


async def test_a_title_that_a_save_stores_is_not_in_the_thread_record(memory, fake):
    store = MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    await store.save(ALICE, "t1", TURN_1, None, run=await store.start_run(ALICE, "t1", "r1", TURN_1[:1]))
    [thread], [doc] = fake.live("//da-thread/"), fake.live("//da-app/")
    assert doc.metadata["data"]["title"] == "Hello there"
    assert thread.metadata["titled"] and "Hello there" not in json.dumps(thread.metadata)


async def test_a_first_message_whose_title_is_refused_is_titled_by_its_save(memory, fake):
    store = MemoryThreadStore(memory)
    fake.fault("POST", "sessions/", status=500, match=lambda request, _: b"da-app" in request.content)
    run = await store.start_run(ALICE, "t1", "r1", TURN_1[:1])
    assert (await store.list_threads(ALICE))[0]["title"] == DEFAULT_TITLE
    await store.save(ALICE, "t1", TURN_1, None, run=run)
    assert (await store.list_threads(ALICE))[0]["title"] == "Hello there"


async def test_a_thread_whose_title_was_refused_is_titled_when_it_is_created_again(memory, fake):
    store = MemoryThreadStore(memory)
    fake.fault("POST", "sessions/", status=500, match=lambda request, _: b"da-app" in request.content)
    with pytest.raises(DRMemoryServiceError):
        await store.ensure_thread(ALICE, "t1", "Custom")
    assert await store.ensure_thread(ALICE, "t1", "Custom") == {"thread_id": "t1", "title": "Custom"}


async def test_a_create_answers_the_title_that_another_create_stored_first(memory, fake):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    creates = [lambda: other.ensure_thread(ALICE, "t1", "Theirs")]

    def create_before_the_title(request, _) -> bool:
        if creates and b"da-app" in request.content:
            fake.before_post(creates.pop())
        return False

    fake.fault("POST", "sessions/", match=create_before_the_title)
    assert await store.ensure_thread(ALICE, "t1", "Mine") == {"thread_id": "t1", "title": "Theirs"}
    assert (await store.list_threads(ALICE))[0]["title"] == "Theirs"


@pytest.mark.parametrize(("sent", "status"), [("first", 500), ("later", 404)])
async def test_a_message_that_is_refused_keeps_the_threads_title(memory, fake, sent, status):
    store = MemoryThreadStore(memory)
    if sent == "later":
        await store.save(ALICE, "t1", TURN_1, None, run=await store.start_run(ALICE, "t1", "r1", TURN_1[:1]))
    fake.fault("POST", "sessions/{id}/events/batch/", status=status)
    with pytest.raises(DRMemoryServiceError):
        await store.start_run(ALICE, "t1", "r2", TURN_2[:3] if sent == "later" else TURN_1[:1])
    assert (await store.list_threads(ALICE))[0]["title"] == "Hello there"


async def test_a_run_titles_an_unrenamed_thread_whose_first_message_was_wrongly_answered_not_found(memory, fake):
    store = MemoryThreadStore(memory)
    fake.fault("POST", "sessions/{id}/events/batch/", status=404)
    with pytest.raises(DRMemoryNotFoundError):
        await store.start_run(ALICE, "t1", "r1", TURN_1[:1])
    await store.save(ALICE, "t1", TURN_1, None, run=await store.start_run(ALICE, "t1", "r2", TURN_1[:1]))
    assert (await store.list_threads(ALICE))[0]["title"] == "Hello there"


@pytest.mark.parametrize("failure", ["refused", "refused during a beat", "cancelled"])
async def test_a_title_that_was_not_stored_keeps_the_pause_and_is_written_by_the_next_run(memory, fake, failure):
    store = MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    run = await store.start_run(ALICE, "t1", "r1", TURN_1[:1])

    def is_title(request, _) -> bool:
        found = b"da-app" in request.content
        if found and failure == "refused during a beat":
            fake.before_patch(lambda: store.heartbeat(run))  # overlaps the record's next write
        return found

    cancel = (lambda *_, **__: asyncio.CancelledError()) if failure == "cancelled" else None
    fake.fault("POST", "sessions/", status=500, exc=cancel, match=is_title)
    [raised] = await asyncio.gather(store.save(ALICE, "t1", TURN_1, INTERRUPT, run=run), return_exceptions=True)
    assert raised is None or failure == "cancelled"
    [listed] = await store.list_threads(ALICE)
    assert (listed["title"], listed["status"], listed["pending_interrupt"]) == (DEFAULT_TITLE, "paused", True)

    run = await store.start_run(ALICE, "t1", "r2", [], [{"interruptId": "int-1", "status": "resolved"}])
    await store.save(ALICE, "t1", TURN_2, None, run=run)
    assert (await store.list_threads(ALICE))[0]["title"] == "Hello there"


async def test_a_thread_renamed_to_the_default_title_keeps_it(memory):
    store = MemoryThreadStore(memory)
    await store.save(ALICE, "t1", TURN_1, None)
    await store.rename(ALICE, "t1", DEFAULT_TITLE)
    await store.save(ALICE, "t1", TURN_2, None)
    assert (await store.list_threads(ALICE))[0]["title"] == DEFAULT_TITLE


async def test_a_title_an_earlier_version_kept_in_the_record_survives_a_save(memory, fake):
    store = MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    run = await store.start_run(ALICE, "t1", "r1", TURN_1[:1])
    [thread] = fake.live("//da-thread/")
    thread.metadata["title"], thread.version = "Mine", thread.version + 1
    await store.save(ALICE, "t1", TURN_2, None, run=run)
    assert (await store.list_threads(ALICE))[0]["title"] == "Mine"


@pytest.mark.parametrize("left_by", ["a failed create", "a rename racing a delete"])
async def test_a_leftover_title_never_shows_on_a_thread_created_again(memory, fake, left_by, caplog):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    if left_by == "a failed create":
        fake.fault("POST", "sessions/", status=500, match=lambda request, _: b"da-thread" in request.content)
        with pytest.raises(DRMemoryServiceError):
            await store.start_run(ALICE, "t1", "r1", TURN_1[:1])
        assert fake.live() == []  # the title comes after the thread, so none is left
    else:
        await store.ensure_thread(ALICE, "t1")
        # The delete lands between the rename's read and its title, whose removal then fails.
        fake.before_post(lambda: other.delete(ALICE, "t1"))
        fake.fault("DELETE", "sessions/{id}/", status=500, match=lambda _, s: s.description.startswith("//da-app/"))
        assert await store.rename(ALICE, "t1", "Mine") is False
        [leftover] = fake.live("//da-app/")
        assert leftover.metadata["doc_id"] in caplog.text and "Mine" not in caplog.text
        assert await store.list_threads(ALICE) == []
    assert await store.ensure_thread(ALICE, "t1") == {"thread_id": "t1", "title": DEFAULT_TITLE}
    assert (await store.list_threads(ALICE))[0]["title"] == DEFAULT_TITLE


@pytest.mark.parametrize(
    ("operation", "method", "kind", "succeeds", "listed"),
    [
        ("rename", "PATCH", "da-app", False, ["Mine"]),
        ("rename", "PATCH", "da-thread", True, ["Newer"]),  # the title is stored
        ("delete", "DELETE", "da-thread", False, ["Mine"]),
        ("delete", "DELETE", "da-app", True, []),  # the thread is gone
    ],
)
async def test_a_rename_or_delete_that_fails_half_way_leaves_the_confirmed_title(
    memory, fake, operation, method, kind, succeeds, listed
):
    store = MemoryThreadStore(memory)
    await store.start_run(ALICE, "t1", "r1", TURN_1[:1])
    await store.rename(ALICE, "t1", "Mine")
    fake.fault(method, "sessions/{id}/", status=500, match=lambda _, s: s.description.startswith(f"//{kind}/"))
    with nullcontext() if succeeds else pytest.raises(DRMemoryServiceError):
        assert await (store.rename(ALICE, "t1", "Newer") if operation == "rename" else store.delete(ALICE, "t1"))
    assert [t["title"] for t in await store.list_threads(ALICE)] == listed


async def test_a_run_titles_a_thread_that_an_earlier_version_created(memory, fake):
    store = MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    [thread] = fake.live("//da-thread/")
    thread.metadata = {"thread_id": "t1", "title": DEFAULT_TITLE, "nonce": "0" * 32}
    await store.save(ALICE, "t1", TURN_1, None)
    assert (await store.list_threads(ALICE))[0]["title"] == "Hello there"


@pytest.mark.parametrize("operation", ["start", "save"])
async def test_a_title_written_after_its_thread_was_deleted_is_removed(memory, fake, operation):
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)

    def delete_before_the_title(request, _) -> bool:
        if b"da-app" in request.content:
            fake.before_post(lambda: other.delete(ALICE, "t1"))
        return False

    fake.fault("POST", "sessions/", match=delete_before_the_title)
    if operation == "start":
        with pytest.raises(DRMemoryNotFoundError):  # its message finds no thread
            await store.start_run(ALICE, "t1", "r1", TURN_1[:1])
    else:
        await store.save(ALICE, "t1", TURN_1, None)
    assert fake.live() == []


async def test_a_delete_keeps_the_title_of_a_thread_that_a_resent_create_made(memory, fake, monkeypatch):
    """A create whose answer was lost is sent again. If its thread was deleted meanwhile, it makes another one."""
    store, other = MemoryThreadStore(memory), MemoryThreadStore(memory)
    delete_title, titles = other._docs.delete, []

    async def postpone(*title: str) -> None:
        titles.append(title)

    def lost(message: str, *, request: httpx.Request) -> Exception:
        fake.before_post(lambda: other.delete(ALICE, "t1"))  # before the create is sent again
        return httpx.ReadError(message, request=request)

    monkeypatch.setattr(other._docs, "delete", postpone)
    fake.fault("POST", "sessions/", exc=lost, after_apply=True, match=lambda r, _: b"da-thread" in r.content)
    await store.start_run(ALICE, "t1", "r1", TURN_1[:1])
    assert await store.rename(ALICE, "t1", "Mine")
    [title] = titles
    await delete_title(*title)  # the delete's last step, after the rename
    assert (await store.list_threads(ALICE))[0]["title"] == "Mine"


@pytest.mark.parametrize("against", ["first message", "first save", "delete", "delete of a titled thread"])
async def test_no_order_of_requests_loses_a_rename(against):
    """Every order of the requests of a rename and of another operation, each on its own replica."""

    async def play(prefix: str) -> list[str]:
        """Run both operations, their requests one at a time: in the order of ``prefix`` (r: the rename's next request,
        o: the other operation's), then in any. Returns the prefixes that lead to the orders not played."""
        fake = FakeMemoryService()
        tasks: dict[str, asyncio.Task] = {}
        held: dict[str, asyncio.Event] = {}  # the request that each operation waits to send

        async def hold(request: httpx.Request) -> httpx.Response:
            for name, task in tasks.items():
                if task is asyncio.current_task():
                    held[name] = asyncio.Event()
                    await held[name].wait()
            return await fake._handle(request)

        memory = MemoryContext(fake_settings(), transport=httpx.MockTransport(hold))
        store, replica = MemoryThreadStore(memory), MemoryThreadStore(memory)
        await memory.space()
        if against == "first message":
            other = store.start_run(ALICE, "t1", "r1", TURN_1[:1])
        else:
            await store.ensure_thread(ALICE, "t1", "Custom" if against == "delete of a titled thread" else None)
            run = await store.start_run(ALICE, "t1", "r1", TURN_1[:1])
            save = against == "first save"
            other = store.save(ALICE, "t1", TURN_1, None, run=run) if save else store.delete(ALICE, "t1")
        tasks["r"], tasks["o"] = asyncio.create_task(replica.rename(ALICE, "t1", "Mine")), asyncio.create_task(other)

        played = ""
        not_played: list[str] = []
        while not all(task.done() for task in tasks.values()):
            if any(not task.done() and name not in held for name, task in tasks.items()):
                await asyncio.sleep(0)  # until each operation holds a request or has ended
                continue
            choices = prefix[len(played)] if len(played) < len(prefix) else "".join(held)
            not_played += [played + name for name in choices[1:]]
            played += choices[0]
            held.pop(choices[0]).set()

        renamed, _ = await asyncio.gather(*tasks.values())
        if against.startswith("delete"):
            assert fake.live() == [], played  # no title is left for a thread created again
            deleted = played.index("o", played.index("o") + 1)  # the delete's second request
            assert renamed is (played.rindex("r") < deleted), played
        else:
            assert renamed or against == "first message", played  # a rename before the thread finds none
            title = "Mine" if renamed else "Hello there"
            assert (await store.list_threads(ALICE))[0]["title"] == title, played
            await store.save(ALICE, "t1", TURN_2, None)
            assert (await store.list_threads(ALICE))[0]["title"] == title, played
        return not_played

    prefixes = [""]
    while prefixes:
        prefixes += await play(prefixes.pop())


async def test_a_rename_clears_the_title_an_earlier_version_kept_in_the_record(memory, fake):
    store = MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    [thread] = fake.live("//da-thread/")
    thread.metadata = {"thread_id": "t1", "title": "Old", "status": "completed", "run_id": "r0"}
    await store.rename(ALICE, "t1", "")
    assert "Old" not in json.dumps(thread.metadata)
    assert (await store.list_threads(ALICE))[0]["title"] == DEFAULT_TITLE


@pytest.mark.parametrize("created_again", [False, True])
async def test_a_rename_whose_record_write_conflicts_marks_only_the_thread_it_renamed(memory, fake, created_again):
    store = MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    [thread] = fake.live("//da-thread/")
    thread.metadata["title"] = "Old"  # as an earlier version kept it

    def conflict(*_) -> bool:
        if created_again:  # before the rename reads the record again
            thread.deleted, again = True, "f" * 24
            fake.sessions[again] = replace(thread, id=again, deleted=False, metadata={})
        return True

    fake.fault("PATCH", "sessions/{id}/", status=409, match=conflict)
    assert await store.rename(ALICE, "t1", "Mine") is not created_again
    [thread] = fake.live("//da-thread/")
    assert "Old" not in json.dumps(thread.metadata) and thread.metadata.get("titled", False) is not created_again


async def test_a_pause_is_an_event_and_the_record_keeps_its_ids(memory, fake):
    store = MemoryThreadStore(memory)
    run = await store.start_run(ALICE, "t1", "r1", TURN_1[:1])
    fake.reset_calls()
    await store.save(ALICE, "t1", TURN_1, INTERRUPT, run=run)
    assert fake.total() == 3, fake.calls  # the messages, the pause, then the PATCH
    [thread] = fake.live("//da-thread/")
    assert thread.metadata["interrupt_ids"] == ["int-1"] and "send_message" not in json.dumps(thread.metadata)
    assert await store.history(ALICE, "t1") == {"messages": TURN_1, "interrupt": INTERRUPT, "state": None}
    assert (await store.run_record(ALICE, "t1") or {})["interrupt"] == INTERRUPT

    resumed = await store.start_run(ALICE, "t1", "r2", [], [{"interruptId": "int-1", "status": "resolved"}])
    assert resumed.parked is not None and resumed.parked.reasons == ["tool_approval"]
    fake.reset_calls()
    assert (await store.run_record(ALICE, "t1") or {})["interrupt"] is None  # being answered
    assert fake.total() == 1  # polled while the run is live, so it never reads the events


async def test_a_pause_is_read_without_the_threads_messages(memory, fake):
    store = MemoryThreadStore(memory)
    run = await store.start_run(ALICE, "t1", "r1", TURN_1[:1])
    long = [TURN_1[0], *(msg(f"a{i}", "assistant", "Hi!") for i in range(150))]
    await store.save(ALICE, "t1", long, INTERRUPT, run=run)
    fake.reset_calls()
    assert (await store.run_record(ALICE, "t1") or {})["interrupt"] == INTERRUPT
    assert fake.total() == 2, fake.calls  # find + the events after the messages
    fake.reset_calls()
    resumed = await store.start_run(ALICE, "t1", "r2", [], [{"interruptId": "int-1", "status": "resolved"}])
    assert resumed.parked is not None and resumed.parked.reasons == ["tool_approval"]
    assert fake.total() == 3, fake.calls  # find + the events after the messages + PATCH


async def test_a_stale_replicas_save_never_replaces_the_holders_pause_or_the_title(memory, fake):
    store = MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    x = await store.start_run(ALICE, "t1", "x", TURN_1[:1])
    fake.live("//da-thread/")[0].metadata["heartbeat_at"] = "2000-01-01T00:00:00+00:00"  # x's process stopped beating
    asked = msg("m3", "user", "Again")
    y = await store.start_run(ALICE, "t1", "y", [asked])
    pause = [{"id": "int-y", "reason": "tool_approval"}]
    await store.save(ALICE, "t1", [TURN_1[0], asked], pause, run=y)
    await store.rename(ALICE, "t1", "Mine")
    await store.save(ALICE, "t1", TURN_1, INTERRUPT, run=x)  # posts its own pause and deletes y's message
    assert (await store.history(ALICE, "t1"))["interrupt"] == pause
    assert (await store.run_record(ALICE, "t1") or {})["interrupt"] == pause
    assert (await store.list_threads(ALICE))[0]["title"] == "Mine"


async def test_a_record_of_the_previous_layout_is_read_and_its_answered_pause_cleared(memory, fake):
    store = MemoryThreadStore(memory)
    await store.ensure_thread(ALICE, "t1")
    [thread] = fake.live("//da-thread/")
    thread.metadata = {"thread_id": "t1", "title": "Old", "interrupt": INTERRUPT, "status": "paused", "run_id": "r0"}
    [listed] = await store.list_threads(ALICE)
    assert (listed["title"], listed["pending_interrupt"]) == ("Old", True)
    assert (await store.ensure_thread(ALICE, "t1", "Custom"))["title"] == "Old"
    assert (await store.history(ALICE, "t1"))["interrupt"] == INTERRUPT
    assert (await store.run_record(ALICE, "t1") or {})["interrupt"] == INTERRUPT

    run = await store.start_run(ALICE, "t1", "r1", [], [{"interruptId": "int-1", "status": "resolved"}])
    assert run.parked is not None and run.parked.reasons == ["tool_approval"]
    await store.save(ALICE, "t1", TURN_1, None, run=run)
    assert (await store.history(ALICE, "t1"))["interrupt"] is None
    assert (await store.list_threads(ALICE))[0]["title"] == "Old"  # never replaced by the first message
    assert thread.metadata["layout_version"] == 0  # the record may still hold content
    await store.rename(ALICE, "t1", "New")
    assert (await store.list_threads(ALICE))[0]["title"] == "New"


def test_a_write_sent_again_after_failing_part_way_is_read_once():
    big, last = json.dumps({"seq": 0, "event": "x" * 30}), json.dumps({"seq": 1})
    chunks = [big[i : i + 20] for i in range(0, len(big), 20)]
    sent = [(i, len(chunks), c) for i, c in enumerate(chunks)]
    log = [*sent[:2], *sent, (0, 1, last)]  # two parts landed, then the whole event again
    events = [SimpleNamespace(part=p, parts=n, content=c, sequence_id=i) for i, (p, n, c) in enumerate(log)]
    assert list(_join(events)) == [(json.loads(big), len(log) - 1), (json.loads(last), len(log))]
