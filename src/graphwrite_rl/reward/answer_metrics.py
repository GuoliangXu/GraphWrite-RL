"""Reward computation.

    R(τ) = 0  if format_invalid(τ)

otherwise:

    R_total = R_answer + λ_recall·Recall@5 + λ_process·min(Σρ(e), rho_cap)
              + λ_cf·Σu(e) + R_consistency - λ_cost·overhead
              - λ_unsupported·#{unsupported added edges}
              - λ_shortcut·1[answer correct without attested repair]

In local real-IE repair training, R_answer is gated by attested reachability:

    R_answer = λ_answer · F1 · 1[reach_attested(q -> a*)]

so a correct answer without a KG repair path earns no answer reward. Counterfactual
u(e) is supplied externally from the CF cache; in the current smoke/small-RL path
that cache is typically empty, so this term is effectively zero.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from graphwrite_rl.environment.actions import ActionType
from graphwrite_rl.environment.base_environment import Trajectory


# Reward-term weights (canonical defaults). Ablations flip RewardWeights, not code.
# These module constants stay importable for back-compat / tests.
LAMBDA_ANSWER: float = 1.0       # F1 (answer correctness) weight
LAMBDA_R: float = 0.3            # Recall@5 weight
LAMBDA_P: float = 0.3            # connectivity process reward rho(e) weight (KG-repair engine)
LAMBDA_U: float = 0.3            # counterfactual u(e) weight (DEMOTED out of training; ablation/eval only)
LAMBDA_C: float = 0.2           # overhead/length cost penalty weight
LAMBDA_CONSISTENCY: float = 0.0  # drift-consistency reward weight — NOT IMPLEMENTED (placeholder, keep 0)
LAMBDA_UNSUP: float = 0.1        # penalty per UNSUPPORTED added edge (deters KG fabrication; review B3)
LAMBDA_SHORTCUT: float = 0.0     # explicit shortcut penalty; default OFF for backward-compatible runs
RHO_CAP: float = 0.5            # cap on Sum rho(e) so one good bridge saturates (anti edge-spam; review B2)
T_SOFT: int = 10
T_MAX: int = 16


Triple = tuple[str, str, str]
EdgeUtilityCache = dict[Triple, float]


@dataclass
class RewardWeights:
    """Centralized reward-term weights. All ablations flip these, not code.

        R = w.answer·F1 + w.recall·Recall@5 + w.process·Σρ(e)
            + w.counterfactual·Σu(e) + w.consistency·C(τ) − w.cost·overhead

    Notes:
        - consistency term C(τ) is NOT implemented (drift-consistency reward); kept 0.
          (Training-time KG perturbation is a DATA augmentation in rollout, not this term.)
        - The PPO/KL coefficient is SEPARATE and intentionally not here (verl
          actor.kl_loss_coef / algorithm.kl_ctrl.kl_coef; ppo_loss.BETA_KL).
        - Function default keeps counterfactual=LAMBDA_U (0.3) for testability of the math;
          the TRAINING config sets lambda_counterfactual=0.0 (replay u demoted out of training).
    """
    answer: float = LAMBDA_ANSWER
    recall: float = LAMBDA_R
    process: float = LAMBDA_P
    counterfactual: float = LAMBDA_U
    consistency: float = LAMBDA_CONSISTENCY
    cost: float = LAMBDA_C
    unsupported: float = LAMBDA_UNSUP        # B3: penalty per unsupported added edge
    shortcut: float = LAMBDA_SHORTCUT        # optional anti-shortcut term (explicitly enabled per run)
    rho_cap: float = RHO_CAP                 # B2: cap on Sum rho(e)

    @classmethod
    def from_config(cls, cfg: object) -> "RewardWeights":
        """Read reward_model.lambda_* from a nested dict / object config; defaults otherwise."""
        def g(path: str, default: float) -> float:
            node = cfg
            for k in path.split("."):
                if node is None:
                    return default
                node = node.get(k) if isinstance(node, dict) else getattr(node, k, None)
            return default if node is None else float(node)
        return cls(
            answer=g("reward_model.lambda_answer", LAMBDA_ANSWER),
            recall=g("reward_model.lambda_recall", LAMBDA_R),
            process=g("reward_model.lambda_process", LAMBDA_P),
            counterfactual=g("reward_model.lambda_counterfactual", LAMBDA_U),
            consistency=g("reward_model.lambda_consistency", LAMBDA_CONSISTENCY),
            cost=g("reward_model.lambda_cost", LAMBDA_C),
            unsupported=g("reward_model.lambda_unsupported", LAMBDA_UNSUP),
            shortcut=g("reward_model.lambda_shortcut", LAMBDA_SHORTCUT),
            rho_cap=g("reward_model.rho_cap", RHO_CAP),
        )


DEFAULT_WEIGHTS = RewardWeights()


# ============================================================
# Public API
# ============================================================

def compute_reward(
    trajectory: Trajectory,
    counterfactual_utilities: Optional[EdgeUtilityCache] = None,
    process_utilities: Optional[EdgeUtilityCache] = None,
    weights: Optional[RewardWeights] = None,
) -> float:
    """Compute scalar R(τ) (0 if format-invalid). See RewardWeights for the formula.

    Back-compat: with weights=None and both utility dicts None,
        R = F1 + 0.3·Recall − 0.2·overhead   (unchanged from before centralization).
    """
    return compute_reward_components(
        trajectory, counterfactual_utilities, process_utilities, weights,
    )["R_total"]


_COMPONENT_KEYS = (
    "R_answer", "R_recall", "R_process", "R_counterfactual", "R_consistency",
    "R_cost", "R_unsupported", "R_shortcut", "R_total", "f1", "recall", "overhead",
    "n_added", "rho_sum", "shortcut",
)


def compute_reward_components(
    trajectory: Trajectory,
    counterfactual_utilities: Optional[EdgeUtilityCache] = None,
    process_utilities: Optional[EdgeUtilityCache] = None,
    weights: Optional[RewardWeights] = None,
    answer_gate: float = 1.0,
    n_unsupported: int = 0,
    shortcut: bool = False,
) -> dict:
    """Per-term reward breakdown for logging / ablation.

    answer_gate (B1): multiplies R_answer; the trainer passes 1[reach_attested(q->a*)] so a CORRECT
        answer that did NOT repair (shortcut / memory) earns 0 answer reward -> reward optimizes
        repair, not F1. Default 1.0 keeps the un-gated behavior for tests / non-repair contexts.
    n_unsupported (B3): #added edges with no provenance support; penalized to deter KG fabrication.
    shortcut: answer-correct but no attested repair path, matching repair_eval lenient shortcut.
        Weight defaults to 0.0 so older runs are unchanged; set lambda_shortcut > 0 for the
        anti-shortcut intervention.
    Sum rho(e) is capped at w.rho_cap (B2) so one good bridge saturates (anti edge-spam).

    Keys: R_answer, R_recall, R_process, R_counterfactual, R_consistency, R_cost, R_unsupported,
          R_shortcut, R_total, and raw f1/recall/overhead/n_added/rho_sum.
    """
    w = weights or DEFAULT_WEIGHTS
    if not format_valid(trajectory):
        return {k: 0.0 for k in _COMPONENT_KEYS}

    f1 = compute_f1(trajectory.final_answer or "", trajectory.gold_answer)
    recall = compute_recall_at_k(_collect_retrieved(trajectory, top_k=5), trajectory.gold_facts)
    added = trajectory.added_edges()
    cf_sum = sum(counterfactual_utilities.get(e, 0.0) for e in added) if counterfactual_utilities else 0.0
    proc_sum = sum(process_utilities.get(e, 0.0) for e in added) if process_utilities else 0.0
    proc_eff = min(proc_sum, w.rho_cap) if w.rho_cap and w.rho_cap > 0 else proc_sum  # B2 cap
    overhead = max(0.0, (trajectory.num_actions() - T_SOFT) / T_MAX)

    r_answer = w.answer * f1 * max(0.0, min(1.0, answer_gate))    # B1: gate F1 on repair
    r_recall = w.recall * recall
    r_process = w.process * proc_eff
    r_cf = w.counterfactual * cf_sum
    r_consistency = w.consistency * 0.0          # C(τ) not implemented (placeholder)
    r_cost = -w.cost * overhead
    r_unsupported = -w.unsupported * max(0, int(n_unsupported))   # B3: deter fabrication
    r_shortcut = -w.shortcut * (1.0 if shortcut else 0.0)
    return {
        "R_answer": r_answer, "R_recall": r_recall, "R_process": r_process,
        "R_counterfactual": r_cf, "R_consistency": r_consistency, "R_cost": r_cost,
        "R_unsupported": r_unsupported, "R_shortcut": r_shortcut,
        "R_total": (r_answer + r_recall + r_process + r_cf + r_consistency
                    + r_cost + r_unsupported + r_shortcut),
        "f1": f1, "recall": recall, "overhead": overhead, "n_added": float(len(added)),
        "rho_sum": proc_sum,         # RAW Sum rho(e) (unweighted, UNCAPPED; R_process uses capped)
        "shortcut": 1.0 if shortcut else 0.0,
    }


def compute_outcome_only_reward(trajectory: Trajectory) -> float:
    """Outcome-only reward (F1 + λ_r·Recall), used by CF replay to avoid circularity.

    Same formula as `compute_reward` but with cf_sum=0 and no overhead penalty
    (CF replay only cares about marginal outcome difference, not efficiency).
    """
    if not format_valid(trajectory):
        return 0.0
    f1 = compute_f1(trajectory.final_answer or "", trajectory.gold_answer)
    retrieved = _collect_retrieved(trajectory, top_k=5)
    recall = compute_recall_at_k(retrieved, trajectory.gold_facts)
    return f1 + LAMBDA_R * recall


# ============================================================
# Format check
# ============================================================

def format_valid(trajectory: Trajectory) -> bool:
    """Verify the trajectory has a well-formed structure.

    Rules:
      1. Has at least one action.
      2. Has exactly one `answer` action and it's the last.
      3. (Implicit: all actions parsed OK — they wouldn't be in the trajectory otherwise.)
    """
    if not trajectory.steps:
        return False

    answer_steps = [s for s in trajectory.steps if s.action.type == ActionType.ANSWER]
    if len(answer_steps) != 1:
        return False
    if trajectory.steps[-1].action.type != ActionType.ANSWER:
        return False
    if not trajectory.final_answer:
        return False
    return True


# ============================================================
# F1 (token-level)
# ============================================================

def _normalize_answer(text: str) -> str:
    """SQuAD-style normalization: lowercase, strip articles, strip punct, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = " ".join(text.split())
    return text


def compute_f1(predicted: str, gold: str) -> float:
    """Official token-level Counter-F1 between two strings after SQuAD-style normalization."""
    pred_tokens = _normalize_answer(predicted).split()
    gold_tokens = _normalize_answer(gold).split()

    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(predicted: str, gold: str) -> bool:
    return _normalize_answer(predicted) == _normalize_answer(gold)


# ============================================================
# Recall@k
# ============================================================

def compute_recall_at_k(retrieved: list, gold_facts: list[str]) -> float:
    """Fraction of gold_facts covered by retrieved content (token-overlap > 50%).

    Args:
        retrieved: List of retrieved triples or strings.
        gold_facts: List of gold supporting fact strings.

    Returns:
        Recall in [0, 1].
    """
    if not gold_facts:
        return 1.0  # vacuous: no facts to retrieve

    retrieved_strs = [_to_str(r) for r in retrieved]
    hits = sum(1 for f in gold_facts if any(_token_overlap(f, r) > 0.5 for r in retrieved_strs))
    return hits / len(gold_facts)


def _to_str(item) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, (tuple, list)):
        return " ".join(str(x) for x in item)
    return str(item)


def _token_overlap(a: str, b: str) -> float:
    """|A ∩ B| / |A|, where A, B are token sets after normalization."""
    a_tokens = set(_normalize_answer(a).split())
    b_tokens = set(_normalize_answer(b).split())
    if not a_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens)


# ============================================================
# Internal: collect retrieved passages from trajectory
# ============================================================

def _collect_retrieved(trajectory: Trajectory, top_k: int = 5) -> list:
    """Aggregate top-k retrieved content across all retrieve_* actions."""
    retrieval_types = {
        ActionType.RETRIEVE_NODE,
        ActionType.RETRIEVE_EDGE,
        ActionType.EXPAND_SUBGRAPH,
    }
    all_results: list = []
    for step in trajectory.steps:
        if step.action.type in retrieval_types:
            results = step.observation.get("results", [])
            all_results.extend(results[:top_k])
    return all_results
