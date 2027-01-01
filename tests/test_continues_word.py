"""One word sent in two finals ("No", then "n"): the API's mark reaches the agent.

LiveKit puts a space between two finals, so the plugin cannot join them. It asks
for `continues_word` and hands the mark on in SpeechData.metadata; the README
shows how an agent uses it. That example is run here as it stands in the README.
"""

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from livekit.agents import Agent, llm, stt
from livekit.agents.stt import SpeechEventType

from livekit.plugins.voxist import VoxistSTT

README = Path(__file__).parent.parent / "README.md"


async def events_for(*messages, **options):
    """What the plugin emits for these API messages, without a connection."""
    plugin = VoxistSTT(api_key="k", base_url="ws://127.0.0.1:9/ws", **options)
    stream = plugin.stream()
    try:
        sent = []
        stream._event_ch = SimpleNamespace(send_nowait=sent.append, close=lambda: None)
        for message in messages:
            await stream._process_result(message)
        return sent
    finally:
        stream._task.cancel()
        await asyncio.gather(stream._task, return_exceptions=True)
        await plugin.aclose()


def metadata(events, kind=SpeechEventType.FINAL_TRANSCRIPT):
    return [e.alternatives[0].metadata for e in events if e.type == kind]


class TestTheMarkIsHandedOn:
    async def test_only_on_the_final_that_goes_on_with_the_word(self):
        events = await events_for(
            {"type": "final", "text": " No"},
            {"type": "final", "text": "n", "continues_word": True},
            {"type": "final", "text": " merci"},
        )
        assert metadata(events) == [None, {"continues_word": True}, None]
        finals = [e for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]
        texts = [e.alternatives[0].text for e in finals]
        assert texts == ["No", "n", "merci"]

    async def test_on_a_partial(self):
        events = await events_for(
            {"type": "final", "text": " No"},
            {"type": "partial", "text": "n, mer", "continues_word": True},
            {"type": "partial", "text": " mer"},
        )
        assert metadata(events, SpeechEventType.INTERIM_TRANSCRIPT) == [
            {"continues_word": True},
            None,
        ]

    @pytest.mark.parametrize("value", [False, None, "true", 1, "", [], {"a": 1}])
    async def test_nothing_but_true_counts(self, value):
        events = await events_for({"type": "final", "text": "n", "continues_word": value})
        assert metadata(events) == [None]

    async def test_with_speaker_turns_only_on_the_first(self):
        def turn(speaker, text, start, end):
            return {"speaker": speaker, "formatted_text": text, "start": start, "end": end}

        events = await events_for(
            {
                "type": "final",
                "text": "n merci",
                "continues_word": True,
                "utterances": [turn("S1", "n", 1.0, 1.2), turn("S2", "merci", 1.3, 2.0)],
            },
            diarize=True,
        )
        assert metadata(events) == [{"continues_word": True}, None]


def example_agent():
    """The agent class of the README example, run as written."""
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), re.S)
    (code,) = [b for b in blocks if "continues_word" in b]
    scope: dict = {}
    exec(compile(code, "README.md", "exec"), scope)
    (agent,) = [
        v for v in scope.values() if isinstance(v, type) and issubclass(v, Agent) and v is not Agent
    ]
    return agent()


def final(text, mark=False):
    return stt.SpeechEvent(
        type=SpeechEventType.FINAL_TRANSCRIPT,
        alternatives=[
            stt.SpeechData(
                language="fr", text=text, metadata={"continues_word": True} if mark else None
            )
        ],
    )


class TestTheReadmeExample:
    async def turn(self, agent, monkeypatch, finals, message):
        """LiveKit hands the finals through stt_node, then the joined message."""

        async def default_node(_agent, _audio, _settings):
            for event in finals:
                yield event

        monkeypatch.setattr(Agent.default, "stt_node", default_node)
        passed = [e async for e in agent.stt_node(None, None)]
        assert passed == finals
        new_message = llm.ChatMessage(role="user", content=[message])
        await agent.on_user_turn_completed(llm.ChatContext.empty(), new_message)
        return new_message.text_content

    async def test_a_torn_word_is_put_together(self, monkeypatch):
        text = await self.turn(
            example_agent(),
            monkeypatch,
            [final("Alors no"), final("n", True), final("merci")],
            "Alors no n merci",
        )
        assert text == "Alors non merci"

    async def test_without_a_mark_nothing_changes(self, monkeypatch):
        text = await self.turn(
            example_agent(), monkeypatch, [final("No"), final("n")], "No n"
        )
        assert text == "No n"

    async def test_a_marked_piece_alone_in_its_turn_stays(self, monkeypatch):
        agent = example_agent()
        assert await self.turn(agent, monkeypatch, [final("No")], "No") == "No"
        assert await self.turn(agent, monkeypatch, [final("n", True)], "n") == "n"

    async def test_finals_of_a_dropped_turn_do_not_leak_in(self, monkeypatch):
        text = await self.turn(
            example_agent(),
            monkeypatch,
            [final("euh"), final("No"), final("n", True)],
            "No n",
        )
        assert text == "Non"

    async def test_a_final_of_the_next_turn_does_not_stop_it(self, monkeypatch):
        """A final can arrive after the turn ended, before the agent's hook runs."""
        agent = example_agent()
        early = [final("No"), final("n", True), final("je vou")]
        assert await self.turn(agent, monkeypatch, early, "No n") == "Non"
        # ... and the next turn still has it.
        rest = [final("drai", True)]
        assert await self.turn(agent, monkeypatch, rest, "je vou drai") == "je voudrai"

    async def test_finals_are_used_once(self, monkeypatch):
        """The same words later, without a mark, are not joined by an old mark."""
        agent = example_agent()
        assert await self.turn(agent, monkeypatch, [final("No"), final("n", True)], "No n") == "Non"
        assert await self.turn(agent, monkeypatch, [final("No"), final("n")], "No n") == "No n"

    async def test_the_list_of_finals_is_bounded(self, monkeypatch):
        """A session whose turns never reach the hook must not grow for ever."""
        agent = example_agent()
        await self.turn(agent, monkeypatch, [final("euh")] * 5000, "autre chose")
        assert len(agent._finals) <= 100
        assert await self.turn(agent, monkeypatch, [final("No"), final("n", True)], "No n") == "Non"

    async def test_a_message_that_does_not_match_is_left_alone(self, monkeypatch):
        text = await self.turn(
            example_agent(), monkeypatch, [final("No"), final("n", True)], "autre chose"
        )
        assert text == "autre chose"
