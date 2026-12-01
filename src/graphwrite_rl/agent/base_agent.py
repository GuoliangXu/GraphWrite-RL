"""Agent implementations:
    - Agent (abstract): common interface.
    - LLMAgent: real LLM-based agent (Qwen2.5-7B-Instruct).
    - ScriptedAgent: feeds pre-defined actions (for testing/SFT data generation).

Also provides a `rollout` helper that runs one full episode.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Iterable, Optional

from graphwrite_rl.agent.prompt import SYSTEM_PROMPT, format_state_for_prompt
from graphwrite_rl.environment.actions import Action, ActionType, parse_action
from graphwrite_rl.environment.base_environment import BaseGraphEnvironment, Trajectory


# ============================================================
# Abstract
# ============================================================

class Agent(ABC):
    """An agent decides on a single action given the env state."""

    @abstractmethod
    def act(self, state: dict) -> Optional[Action]:
        """Return next action; None if parse fails."""
        ...


# ============================================================
# Scripted agent (for testing / SFT data)
# ============================================================

class ScriptedAgent(Agent):
    """Replays a fixed sequence of actions (as raw JSON strings or Action objects).

    If the script runs out, returns an empty `answer` action to terminate.
    """

    def __init__(self, script: Iterable):
        self._script = list(script)
        self._idx = 0

    def act(self, state: dict) -> Optional[Action]:
        if self._idx >= len(self._script):
            return Action(type=ActionType.ANSWER, args={"text": "", "citations": []})
        item = self._script[self._idx]
        self._idx += 1
        if isinstance(item, Action):
            return item
        if isinstance(item, str):
            return parse_action(item)
        if isinstance(item, dict):
            # Use Action.from_dict to avoid fragile repr()-based JSON conversion
            # that breaks on strings containing quotes.
            return Action.from_dict(item)
        return None


# ============================================================
# LLM agent
# ============================================================

class LLMAgent(Agent):
    """Wraps a HuggingFace transformers LLM as a GraphWrite-RL agent.

    Notes:
        - Uses chat template if available (Qwen2.5-Instruct supports it).
        - Generation uses temperature for RL exploration; set to 0 for greedy.
    """

    def __init__(
        self,
        model,                       # HF AutoModelForCausalLM
        tokenizer,                   # HF AutoTokenizer
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 1.0,
        do_sample: bool = True,
        system_prompt: str = SYSTEM_PROMPT,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample
        self.system_prompt = system_prompt

    _dbg_n = 0          # RL_DEBUG_ROLLOUT: how many act() calls have been dumped so far

    def act(self, state: dict) -> Optional[Action]:
        prompt = self._build_prompt(state)
        response = self._generate(prompt)
        action = self._extract_action(response)
        import os
        if os.environ.get("RL_DEBUG_ROLLOUT") and LLMAgent._dbg_n < 8:
            LLMAgent._dbg_n += 1
            import logging
            logging.getLogger(__name__).info(
                "[RL_DEBUG act#%d] step=%s prompt_tail=%r raw=%r parsed=%s",
                LLMAgent._dbg_n, state.get("step"), prompt[-220:], response[:200],
                (action.to_dict() if action else None))
        return action

    # --- helpers ---

    def _build_prompt(self, state: dict) -> str:
        user_msg = format_state_for_prompt(state)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_msg},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _generate(self, prompt: str) -> str:
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if self.do_sample:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p
        else:
            # Checkpoints may carry sampling defaults in generation_config. Greedy eval
            # should not inherit those; otherwise repeat evals can drift at JSON-action
            # tie points.
            gen_kwargs.update({"temperature": 1.0, "top_p": 1.0, "top_k": 50})
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                **gen_kwargs,
            )
        # Decode only the newly generated tokens
        return self.tokenizer.decode(
            out[0, inputs["input_ids"].shape[-1]:],
            skip_special_tokens=False,
        )

    @staticmethod
    def _extract_action(response: str) -> Optional[Action]:
        """Pull the first <|action|>...<|/action|> block; parse it."""
        m = re.search(r"<\|action\|>(.*?)<\|/action\|>", response, re.DOTALL)
        if m:
            return parse_action(m.group(1))
        # Fallback: maybe the LLM just emitted bare JSON
        return parse_action(response)


# ============================================================
# Rollout helper
# ============================================================

def rollout(
    agent: Agent,
    env: BaseGraphEnvironment,
    *,
    enabled_actions: Optional[set[ActionType]] = None,
    invalid_action_handling: str = "force_answer",
) -> Trajectory:
    """Run one full episode.

    Args:
        agent: agent that produces actions.
        env: initialized graph-text environment.
        enabled_actions: If provided, agent must only emit these action types.
            (Used for phased curriculum.) Disallowed actions are rejected.
        invalid_action_handling:
            'force_answer'  - on parse fail or disallowed action, emit empty answer
            'skip'          - emit a `think` filler and continue
            'raise'         - raise an exception

    Returns:
        Completed Trajectory.
    """
    while not env.is_done():
        state = env.get_state()
        action = agent.act(state)

        if action is None or (
            enabled_actions is not None and action.type not in enabled_actions
        ):
            action = _handle_invalid(invalid_action_handling)

        env.step(action)

    return env.get_trajectory()


def _handle_invalid(strategy: str) -> Action:
    if strategy == "force_answer":
        return Action(type=ActionType.ANSWER, args={"text": "", "citations": []})
    if strategy == "skip":
        return Action(type=ActionType.THINK, args={"content": "(parse error)"})
    if strategy == "raise":
        raise RuntimeError("Invalid action; strategy=raise")
    raise ValueError(f"Unknown strategy: {strategy}")
