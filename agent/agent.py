"""Custom tournament agent entry point.

Uses ``WerewolfAgent`` (with cross-day memory, vote analysis, and role-specific
strategies) for Werewolf, and delegates other games (such as Pokémon VGC
doubles draft) to ``examples.llm_agent.LLMAgent`` backed by the same configured
LLM provider (Gemini by default via ``GEMINI_API_KEY``).
"""

from __future__ import annotations

from dotenv import load_dotenv

from agent.providers import LLMProvider, provider_from_env
from agent.werewolf import WerewolfAgent
from altruagent import DecisionContext, GameState


class TournamentAgent:
    """Per-match router selecting the specialized agent for the assigned game."""

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider
        self._werewolf: WerewolfAgent | None = None
        self._general = None

    def choose_action(self, state: GameState, context: DecisionContext):
        return self._delegate(context).choose_action(state, context)

    def choose_message(self, state: GameState, context: DecisionContext):
        delegate = self._delegate(context)
        if hasattr(delegate, "choose_message"):
            return delegate.choose_message(state, context)
        raise AttributeError(f"{type(delegate).__name__} has no choose_message")

    def on_action_result(self, result: dict, context: DecisionContext) -> None:
        delegate = self._delegate(context)
        on_result = getattr(delegate, "on_action_result", None)
        if callable(on_result):
            on_result(result, context)

    def _delegate(self, context: DecisionContext):
        if (context.game_type or "").lower() == "werewolf":
            if self._werewolf is None:
                self._werewolf = WerewolfAgent(self._provider)
            return self._werewolf
        if self._general is None:
            from examples.llm_agent import LLMAgent

            self._general = LLMAgent(self._provider)
        return self._general


def create_agent() -> TournamentAgent:
    load_dotenv()
    return TournamentAgent(provider_from_env())
