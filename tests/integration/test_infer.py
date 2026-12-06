"""S4 acceptance (design §12): add(infer=true) — the extractor proposes, each fact is resolved
against its related memories of exactly the same scope, the batch commits in one transaction, a
retry with the same key calls no model, every model-made change records provider:model."""

import uuid
from typing import Any

import pytest

from lite_mem.engine import MemoryEngine
from lite_mem.extract import LlmExtractor
from lite_mem.resolve import LlmResolver, Resolution
from lite_mem.stores.base import Store
from lite_mem.testing import (
    FakeEmbedder,
    FakeLLM,
    Handler,
    RuleExtractor,
    update_when,
    user_lines,
)
from lite_mem.types import Memory, Message, Scope
from tests.conftest import Clock, count_rows, current, tx_class

ADA = Scope(user_id="ada")
BOB = Scope(user_id="bob")


def _engine(store: Store, clock: Clock, resolve: Handler) -> tuple[MemoryEngine, FakeLLM]:
    llm = FakeLLM(extract=user_lines, resolve=resolve)
    engine = MemoryEngine(
        store, "app", FakeEmbedder(), extractor=LlmExtractor(llm), resolver=LlmResolver(llm),
        clock=clock,
    )  # fmt: skip
    return engine, llm


def _say(engine: MemoryEngine, scope: Scope, *texts: str, **kw: Any) -> Any:
    return engine.add([Message("user", t) for t in texts], scope, **kw)


def test_beijing_then_shanghai_supersedes(store: Store, clock: Clock) -> None:
    engine, llm = _engine(store, clock, update_when("搬"))
    [first] = _say(engine, ADA, "我住北京")
    assert (first.op, first.produced_by) == ("ADD", "fake:fake-model")
    then = clock.now
    clock.tick()
    [moved] = _say(engine, ADA, "我搬到上海了")
    assert (moved.op, moved.replaced, moved.produced_by) == (
        "SUPERSEDE",
        first.memory_id,
        "fake:fake-model",
    )
    assert current(engine) == ["我搬到上海了"]
    assert [m.content for m in engine.list_memories(ADA, as_of=then)] == ["我住北京"]
    assert [h.op for h in engine.history(first.memory_id)] == ["ADD", "SUPERSEDE"]
    resolve_calls = [p for r, p in llm.calls if r == "resolve"]
    assert [e["fact"] for e in resolve_calls[0]["EXISTING"]] == ["我住北京"]


def test_a_duplicate_is_not_written_again(store: Store, clock: Clock) -> None:
    engine, _ = _engine(
        store, clock, lambda p: {"action": "NOOP", "target_id": None, "reason": "same"}
    )
    _say(engine, ADA, "我喜欢绿茶")  # nothing related yet: added without asking
    assert _say(engine, ADA, "我喜欢绿茶") == []
    assert current(engine) == ["我喜欢绿茶"]


def test_a_fact_already_stored_word_for_word_asks_no_model(store: Store, clock: Clock) -> None:
    """The same text up to case and spacing is a duplicate whether this batch or an earlier one
    said it: no resolve call (whose ADD would store it twice), nothing written, like a NOOP."""
    engine, llm = _engine(
        store, clock, lambda p: {"action": "ADD", "target_id": None, "reason": "new"}
    )
    _say(engine, ADA, "Lives in Shanghai")
    assert _say(engine, ADA, " lives in  shanghai") == []
    assert [role for role, _ in llm.calls if role == "resolve"] == []
    assert count_rows(store, "memories") == 1 and current(engine) == ["Lives in Shanghai"]


def test_a_fact_said_twice_in_one_batch_is_resolved_once(store: Store, clock: Clock) -> None:
    engine, llm = _engine(
        store, clock, lambda p: {"action": "ADD", "target_id": None, "reason": "new"}
    )
    _say(engine, ADA, "Lives in Shanghai")
    [event] = _say(engine, ADA, "Works as a nurse", "works as a  NURSE")
    assert (event.op, event.content) == ("ADD", "Works as a nurse")
    assert [p["NEW"] for role, p in llm.calls if role == "resolve"] == ["Works as a nurse"]
    assert count_rows(store, "memories") == 2


def test_a_target_outside_the_candidates_is_added_instead(store: Store, clock: Clock) -> None:
    engine, _ = _engine(  # one candidate: "m0" is the only one
        store, clock, lambda p: {"action": "UPDATE", "target_id": "m7", "reason": "r"}
    )
    _say(engine, ADA, "Lives in Berlin")
    [e] = _say(engine, ADA, "Lives in Paris")
    assert e.op == "ADD" and current(engine) == ["Lives in Berlin", "Lives in Paris"]


def test_delete_retires_the_old_fact_and_keeps_the_new_one(store: Store, clock: Clock) -> None:
    def no_more(payload: dict[str, Any]) -> dict[str, Any]:
        return {"action": "DELETE", "target_id": payload["EXISTING"][0]["id"], "reason": "gone"}

    engine, _ = _engine(store, clock, no_more)
    _say(engine, ADA, "Has a cat")
    events = _say(engine, ADA, "No longer has a cat")
    assert [e.op for e in events] == ["DELETE", "ADD"]
    assert events[0].reason == "gone" and events[0].produced_by == "fake:fake-model"
    assert current(engine) == ["No longer has a cat"]


def test_related_memories_come_from_exactly_this_scope(store: Store, clock: Clock) -> None:
    engine, llm = _engine(store, clock, update_when("搬"))
    _say(engine, BOB, "我住北京")
    _say(engine, Scope(), "公司在北京")  # shared: visible to Ada, but not hers to supersede
    _say(engine, ADA, "我搬到上海了")
    assert [p for r, p in llm.calls if r == "resolve"] == []  # nothing of hers to compare with
    assert current(engine, BOB) == ["我住北京"]


def test_a_retry_with_the_same_key_calls_no_model(store: Store, clock: Clock) -> None:
    engine, llm = _engine(store, clock, update_when("搬"))
    first = _say(engine, ADA, "我住北京", idempotency_key="episode-1")
    calls = len(llm.calls)
    assert _say(engine, ADA, "我住北京", idempotency_key="episode-1") == first
    assert len(llm.calls) == calls and current(engine) == ["我住北京"]


def test_the_batch_is_one_transaction(
    store: Store, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _ = _engine(store, clock, update_when("搬"))
    _say(engine, ADA, "我住北京")
    tx = tx_class(store)
    original, calls = tx.insert_memory, {"n": 0}

    def flaky(self: Any, *args: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("disk full")
        original(self, *args)

    monkeypatch.setattr(tx, "insert_memory", flaky)
    with pytest.raises(RuntimeError):
        _say(engine, ADA, "我搬到上海了", "我喜欢绿茶")  # a supersede, then a failing add
    monkeypatch.undo()
    assert current(engine) == ["我住北京"]  # the supersede rolled back with it


def test_a_target_changed_meanwhile_is_added_instead(store: Store, clock: Clock) -> None:
    """The memory the resolver chose was retired between the lookup and the write."""
    holder: dict[str, MemoryEngine] = {}

    def update_then_retire(payload: dict[str, Any]) -> dict[str, Any]:
        [berlin] = holder["engine"].list_memories(ADA)  # the only candidate (id 0)
        holder["engine"].delete(berlin.id)  # a concurrent change, as the model thinks
        return {"action": "UPDATE", "target_id": "m0", "reason": "moved"}

    engine, _ = _engine(store, clock, update_then_retire)
    holder["engine"] = engine
    _say(engine, ADA, "Lives in Berlin")
    [e] = _say(engine, ADA, "Lives in Paris")
    assert e.op == "ADD" and current(engine) == ["Lives in Paris"]


def test_without_an_extractor_infer_is_a_config_error(engine: MemoryEngine) -> None:
    from lite_mem.errors import ConfigError

    with pytest.raises(ConfigError, match="extractor"):
        _say(engine, ADA, "x")


@pytest.mark.ollama
def test_a_real_round_trip_with_local_models(store: Store, clock: Clock) -> None:
    """qwen3:8b extracts and resolves, bge-m3 embeds — all on the local Ollama."""
    from lite_mem.config import EmbeddingConfig, LLMConfig
    from lite_mem.embedding import build_embedder
    from lite_mem.llm import LiteModelLLM

    llm = LiteModelLLM.build(LLMConfig())
    engine = MemoryEngine(
        store, "real", build_embedder(EmbeddingConfig()), extractor=LlmExtractor(llm),
        resolver=LlmResolver(llm), clock=clock,
    )  # fmt: skip
    first = engine.add([Message("user", "你好，我叫小王，我住在北京，平时喜欢喝绿茶。")], ADA)
    assert first and all(e.produced_by and e.produced_by.startswith("openai:qwen3") for e in first)
    clock.tick()
    engine.add([Message("user", "跟你说一下，我上个月搬到上海了。")], ADA)
    said = " ".join(current(engine))
    # the model may answer in either language (measured in S5): assert the structure only
    assert "北京" not in said and "Beijing" not in said  # superseded
    assert "上海" in said or "Shanghai" in said
    assert "绿茶" in said or "green tea" in said.lower()  # unrelated facts stay


def test_facts_of_one_batch_are_resolved_against_each_other(store: Store, clock: Clock) -> None:
    """One message, two wordings of one change: the second sees the first (pending in the batch)
    and is a duplicate of it, not a second current fact (seen with qwen3:8b)."""

    def resolve(payload: dict[str, Any]) -> dict[str, Any]:
        existing = payload["EXISTING"]
        if "上海" in payload["NEW"]:
            shanghai = [e for e in existing if "上海" in e["fact"]]
            if shanghai:
                return {"action": "NOOP", "target_id": None, "reason": "same move"}
            beijing = [e for e in existing if "北京" in e["fact"]]
            if beijing:
                return {"action": "UPDATE", "target_id": beijing[0]["id"], "reason": "moved"}
        return {"action": "ADD", "target_id": None, "reason": "new"}

    engine, _ = _engine(store, clock, resolve)
    _say(engine, ADA, "住在北京")
    events = _say(engine, ADA, "住在上海", "上个月搬到上海")
    assert [e.op for e in events] == ["SUPERSEDE"]
    assert current(engine) == ["住在上海"]


def test_a_later_fact_can_replace_an_earlier_one_of_its_batch(store: Store, clock: Clock) -> None:
    """The later wording wins and inherits what the earlier one replaced."""

    def resolve(payload: dict[str, Any]) -> dict[str, Any]:
        existing = payload["EXISTING"]
        pending = [e for e in existing if e["fact"] == "搬到上海"]
        if payload["NEW"] == "上个月搬到了上海浦东" and pending:
            return {"action": "UPDATE", "target_id": pending[0]["id"], "reason": "more precise"}
        beijing = [e for e in existing if "北京" in e["fact"]]
        if beijing:
            return {"action": "UPDATE", "target_id": beijing[0]["id"], "reason": "moved"}
        return {"action": "ADD", "target_id": None, "reason": "new"}

    engine, _ = _engine(store, clock, resolve)
    [first] = _say(engine, ADA, "住在北京")
    [event] = _say(engine, ADA, "搬到上海", "上个月搬到了上海浦东")
    assert (event.op, event.content, event.replaced) == (
        "SUPERSEDE",
        "上个月搬到了上海浦东",
        first.memory_id,
    )
    assert current(engine) == ["上个月搬到了上海浦东"]


def test_a_resolver_cannot_reach_another_users_memory(store: Store, clock: Clock) -> None:
    """Whatever a resolver answers, only its candidates can be superseded or deleted. The LLM
    resolver names candidates by position; any other `Resolver` may return any id."""
    holder: dict[str, uuid.UUID] = {}

    class AimAtBob:
        def resolve(self, new: str, related: list[Memory]) -> Resolution:
            if not related:
                return Resolution("ADD", None, "nothing related", None)
            return Resolution("UPDATE", holder["bob"], "wrong user", None)

    engine = MemoryEngine(
        store, "app", FakeEmbedder(), extractor=RuleExtractor(), resolver=AimAtBob(), clock=clock
    )
    [bobs] = _say(engine, BOB, "Lives in Berlin")
    holder["bob"] = bobs.memory_id
    _say(engine, ADA, "Lives in Rome")  # nothing of hers yet: resolved without asking
    [event] = _say(engine, ADA, "Lives in Paris")
    assert event.op == "ADD" and "not among the candidates" in (event.reason or "")
    assert current(engine, BOB) == ["Lives in Berlin"]  # untouched


def test_an_update_keeps_the_part_of_a_compound_fact_that_still_holds(
    store: Store, clock: Clock
) -> None:
    """S6 acceptance run: superseding "lives in Wellington and works as a nurse" by a move lost
    the job. The resolver names what still holds; code keeps it as its own memory."""
    engine, _ = _engine(store, clock, update_when("moved", remainder="works as a nurse"))
    [first] = _say(engine, ADA, "lives in Wellington and works as a nurse")
    events = _say(engine, ADA, "moved to Auckland")
    assert current(engine) == ["moved to Auckland", "works as a nurse"]
    by_op = {e.op: e for e in events}
    assert by_op["SUPERSEDE"].replaced == first.memory_id
    kept = by_op["ADD"]
    assert kept.content == "works as a nurse" and kept.produced_by == "fake:fake-model"
    assert str(first.memory_id) in (kept.reason or "")


def test_a_remainder_is_screened_like_any_derived_fact(store: Store, clock: Clock) -> None:
    engine, _ = _engine(store, clock, update_when("moved", remainder="her PIN is 482915"))
    _say(engine, ADA, "lives in Wellington")
    _say(engine, ADA, "moved to Auckland")
    assert current(engine) == ["moved to Auckland"]


def _moves(target: str, remainder: str) -> Handler:
    """A `resolve` handler: a new fact containing "moved" replaces the memory containing `target`
    and names `remainder` as what still holds; anything else is added."""

    def decide(payload: dict[str, Any]) -> dict[str, Any]:
        hit = [e["id"] for e in payload["EXISTING"] if target in e["fact"]]
        if "moved" in payload["NEW"] and hit:
            return {"action": "UPDATE", "target_id": hit[0], "reason": "moved",
                    "remainder": remainder}  # fmt: skip
        return {"action": "ADD", "target_id": None, "reason": "new", "remainder": None}

    return decide


def test_a_remainder_must_restate_part_of_the_old_fact(store: Store, clock: Clock) -> None:
    """Found by the S9 manual run (real qwen3): an atomic "Lives in Wellington" was superseded
    with a remainder "Works as a nurse" — a fact it never said, already stored on its own, so it
    was stored twice. Code decides: a remainder must share most of its words with the old fact,
    and must not repeat a memory the scope already holds."""
    engine, _ = _engine(store, clock, _moves("Wellington", "plays the violin"))
    _say(engine, ADA, "lives in Wellington")
    events = _say(engine, ADA, "moved to Auckland")
    assert [e.op for e in events] == ["SUPERSEDE"]  # no remainder: Wellington never said it
    assert current(engine) == ["moved to Auckland"]


def test_a_fact_that_says_one_thing_has_no_remainder(store: Store, clock: Clock) -> None:
    """Real qwen3:8b, 2026-11-20: "works part-time at a cafe as a barista", then quitting it, came
    back with the remainder "works part-time as a barista" (6 of 8 runs even with the prompt
    saying not to): the changed fact, shortened. Code decides: only a compound fact (joined by
    "and", a comma, "和" …) has parts that can outlive a change."""
    engine, _ = _engine(store, clock, _moves("cafe", "works part-time as a barista"))
    _say(engine, ADA, "works part-time at a cafe as a barista")
    events = _say(engine, ADA, "moved on from the cafe job")
    assert [e.op for e in events] == ["SUPERSEDE"]
    assert current(engine) == ["moved on from the cafe job"]


def test_a_remainder_this_batch_already_added_is_not_stored_again(
    store: Store, clock: Clock
) -> None:
    """Real qwen3:8b, 2026-11-20 (2 of 6 runs): "I sold the Corolla, I cycle to work now" was
    extracted as "Sells Corolla" (added) and a change of commute, whose remainder of "Drives a
    Toyota Corolla to work" was "Sells Corolla" again: stored twice."""
    engine, _ = _engine(store, clock, _moves("Corolla", "Sells Corolla"))
    _say(engine, ADA, "lives in Christchurch and drives a Toyota Corolla to work")
    events = _say(engine, ADA, "sells Corolla", "moved to cycling to work")
    assert [e.op for e in events] == ["ADD", "SUPERSEDE"]
    assert sorted(current(engine)) == ["moved to cycling to work", "sells Corolla"]


def test_a_fact_a_remainder_of_this_batch_already_says_is_not_stored_again(
    store: Store, clock: Clock
) -> None:
    engine, _ = _engine(store, clock, _moves("Corolla", "Sells Corolla"))
    _say(engine, ADA, "lives in Christchurch and drives a Toyota Corolla to work")
    events = _say(engine, ADA, "moved to cycling to work", "sells Corolla")
    assert [e.op for e in events] == ["SUPERSEDE", "ADD"]
    assert sorted(current(engine)) == ["Sells Corolla", "moved to cycling to work"]


def test_a_later_fact_of_the_batch_can_change_a_remainder(store: Store, clock: Clock) -> None:
    """A remainder is one of the batch's facts: "moved to Auckland, quit nursing" said at once
    leaves neither Wellington nor the nursing job current."""

    def decide(payload: dict[str, Any]) -> dict[str, Any]:
        def hit(fact: str) -> str | None:
            return next((e["id"] for e in payload["EXISTING"] if e["fact"] == fact), None)

        compound = "lives in Wellington and works as a nurse"
        if "moved" in payload["NEW"] and hit(compound) is not None:
            return {"action": "UPDATE", "target_id": hit(compound), "reason": "moved",
                    "remainder": "works as a nurse"}  # fmt: skip
        if "quit" in payload["NEW"] and hit("works as a nurse") is not None:  # the remainder
            return {"action": "UPDATE", "target_id": hit("works as a nurse"), "reason": "quit",
                    "remainder": None}  # fmt: skip
        return {"action": "ADD", "target_id": None, "reason": "new", "remainder": None}

    engine, _ = _engine(store, clock, decide)
    _say(engine, ADA, "lives in Wellington and works as a nurse")
    _say(engine, ADA, "moved to Auckland", "quit nursing")
    assert sorted(current(engine)) == ["moved to Auckland", "quit nursing"]


def test_a_memory_whose_batch_replacement_was_deleted_can_be_replaced_again(
    store: Store, clock: Clock
) -> None:
    """Codex, 2026-11-20: after a batch fact that replaced a stored memory is DELETEd by a later
    one, a third fact aimed at the stored memory was redirected to the removed fact's id."""

    def decide(payload: dict[str, Any]) -> dict[str, Any]:
        def hit(fact: str) -> str | None:
            return next((e["id"] for e in payload["EXISTING"] if e["fact"] == fact), None)

        new, home = payload["NEW"], hit("lives in Wellington")
        if new == "moved to Auckland" and home is not None:
            return {"action": "UPDATE", "target_id": home, "reason": "moved"}
        if new == "Auckland fell through" and hit("moved to Auckland") is not None:
            return {"action": "DELETE", "target_id": hit("moved to Auckland"), "reason": "off"}
        if new == "moved to Sydney" and home is not None:
            return {"action": "UPDATE", "target_id": home, "reason": "moved"}
        return {"action": "ADD", "target_id": None, "reason": "new"}

    engine, _ = _engine(store, clock, decide)
    [home] = _say(engine, ADA, "lives in Wellington")
    events = _say(engine, ADA, "moved to Auckland", "Auckland fell through", "moved to Sydney")
    sydney = next(e for e in events if e.content == "moved to Sydney")
    assert (sydney.op, sydney.replaced) == ("SUPERSEDE", home.memory_id)
    assert sorted(current(engine)) == ["Auckland fell through", "moved to Sydney"]


def test_a_memory_the_batch_replaces_is_no_longer_a_candidate(store: Store, clock: Clock) -> None:
    """qwen3:8b, 2026-11-20 (3 of 3 runs, the eval's xiaowang): "搬到上海了…现在做数据分析师"
    replaced "住在北京" with "住在上海"; the next fact was shown both cities, called them a
    conflict and DELETEd "住在上海": Shanghai lost, Beijing kept. A memory this batch replaces is
    not shown again: later facts see what replaced it."""
    shown: list[list[str]] = []

    def decide(payload: dict[str, Any]) -> dict[str, Any]:
        facts = {e["fact"]: e["id"] for e in payload["EXISTING"]}
        shown.append(sorted(facts))
        if payload["NEW"] == "lives in Shanghai" and "lives in Beijing" in facts:
            return {"action": "UPDATE", "target_id": facts["lives in Beijing"], "reason": "moved"}
        if {"lives in Beijing", "lives in Shanghai"} <= facts.keys():  # what qwen3 did
            return {"action": "DELETE", "target_id": facts["lives in Shanghai"], "reason": "x"}
        return {"action": "ADD", "target_id": None, "reason": "new"}

    engine, _ = _engine(store, clock, decide)
    _say(engine, ADA, "lives in Beijing")
    _say(engine, ADA, "lives in Shanghai", "works as a data analyst")
    assert sorted(current(engine)) == ["lives in Shanghai", "works as a data analyst"]
    assert shown[-1] == ["lives in Shanghai"]


def test_a_remainder_already_held_is_not_stored_again(store: Store, clock: Clock) -> None:
    engine, _ = _engine(store, clock, _moves("Wellington", "works as a nurse"))
    _say(engine, ADA, "lives in Wellington and works as a nurse")
    _say(engine, ADA, "works as a nurse")  # also said on its own (the resolver adds it)
    events = _say(engine, ADA, "moved to Auckland")
    assert [e.op for e in events] == ["SUPERSEDE"]
    assert current(engine) == ["moved to Auckland", "works as a nurse"]
