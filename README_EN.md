# TCG-AI: Trading Card Game Balance System with PPO Self-Play and LLM Guardrails

English | [中文](README.md)

This repository implements a two-lane trading card game simulation environment (`DuelEnv`) coupled with Proximal Policy Optimization (PPO) self-play, counterfactual deck search, and Large Language Model (LLM)-assisted card tuning under deterministic rule guardrails. It also includes a local FastAPI + WebSocket console for match replay, custom deck testing, and win-rate inspection.

---

## Overview & Key Components

The system combines RL policy/deck evaluation with rule-checked LLM card adjustments across three factions (`Red`, `Blue`, `Green`), plus `Neutral` and dual-faction cards (241 cards total, 14 legal keyword tags, strict 30-card / max 3-copy decks).

| Module | File | Role |
| :--- | :--- | :--- |
| **Game Environment** | [`sandbox.py`](sandbox.py) | Two-lane combat rules (`DuelEnv`), `(3, 13, 20)` state tensor encoding (hand/board features, spell stats, ramp/keyword flags, faction one-hot), and strict hard-rule action masking (`get_action_mask`). |
| **PPO Agent & Zero-Sum GAE** | [`agent.py`](agent.py) | Masked Actor-Critic network (`CardNet`, masking invalid action logits to `-1e8`), legacy `(3, 13, 8)` checkpoint column-padding loader (`load_cardnet_compatible`), and alternating-turn zero-sum GAE (`compute_zero_sum_gae`) for cross-turn credit assignment. |
| **Deck Evolution & Curve Rules** | [`deck_builder_ppo.py`](deck_builder_ppo.py) | Counterfactual neural utility probing, faction mana-curve constraints (`FACTION_CURVE_RULES`, `_repair_deck_curve`, `_is_valid_swap`), and paired Common Random Numbers (CRN) match verification before accepting deck mutations. |
| **LLM Auto-Balancer & Guardrails** | [`auto_balancer_deepseek.py`](auto_balancer_deepseek.py) | Injects telemetry and active 30-card rosters into LLM prompts, then enforces deterministic guardrails (`_apply_candidates`): weak-faction nerf blocking (`_is_protected_weak_card`, `_is_nerf_for_weak_faction`), legal tag whitelist, ±1 per-round step cap, 0-cost `TEMP_MANA` deficit prevention, and Tabu cooldown with deadlock-prevention aspiration. |
| **Multi-Faction Trainer** | [`train_brawl.py`](train_brawl.py) | Balanced cyclic round-robin self-play across all faction matchups with rollout truncation bootstrapping and `--eval-only` frozen-policy evaluation mode. |
| **Pipeline Orchestrator** | [`pipeline_orchestrator.py`](pipeline_orchestrator.py) | Dual-loop controller coordinating expansion generation, deck evolution, multi-faction telemetry, severity-based circuit breaking, LLM rebalancing, 3,000-episode frozen verification, and chart export. |
| **Unit Tests** | [`tests/test_core_logic.py`](tests/test_core_logic.py), [`tests/test_auto_balancer.py`](tests/test_auto_balancer.py) | 13 automated unit tests covering spell masks, `DEGRADE`/`FORTIFY` mechanics, zero-sum GAE sign flips, checkpoint compatibility, curve repair, and LLM guardrail/Tabu edge cases. |

---

## Game Rules Summary

1. **Two-Lane Combat**: Left and right lanes, each with separate attack and defense zones.
2. **Summoning Sickness & Rush**: Attackers wait one turn unless they have `RUSH`.
3. **Breakthrough Scoring**: At turn end, ready attackers strike enemy shields and defenders in the same lane; unblocked surplus damage scores 1 point (first to 7 points wins).
4. **Deck & Turn-Order Rules**: 30 cards per deck, max 3 copies per card; first player (`P0`) starts with 3 cards, second player (`P1`) starts with 4 cards plus a 0-cost Coin (`TEMP_MANA_1`); mana increases synchronously each turn up to 10.
5. **Faction Archetypes**:
   - **Red**: Aggro, `RUSH`, `DEGRADE`, sacrifice removal.
   - **Blue**: Defense, `FORTIFY`, shield spells, support buffs.
   - **Green**: Mana ramp (`RAMP_1`, `DEATH_MANA_1`) and high-cost late-game minions.

---

## Experimental Results

### 1. Two-Faction Calibration (Red vs Blue, 1,000 Episodes)

| Stage | Card Pool | Red Win Rate | Blue Win Rate | Deviation (\|WR - 50%\|) | Avg Steps |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline** | `cards_config_baseline.json` | 18.4% (184/1000) | 81.6% (816/1000) | 31.6% | 56.5 |
| **Tuned** | `cards_config_tuned.json` | 48.7% (487/1000) | 51.3% (513/1000) | **1.3%** | 52.4 |

<p align="center">
  <img src="figure_comparison.png" alt="Two-faction baseline vs tuned comparison (labels in Chinese)" width="92%">
</p>

### 2. Three-Faction 241-Card Pool Frozen Evaluation (3,000 Episodes, `--eval-only`)

Evaluated under a balanced round-robin schedule (2,000 matches per faction, 800 bidirectional games per cross-faction pair, 200 mirror matches per faction; average episode length: **75.25 steps**):

| Faction | Matches | Wins | Overall Win Rate | Deviation from 50% |
| :--- | :---: | :---: | :---: | :---: |
| **Red** | 2,000 | 976 | **48.80%** | 1.20% |
| **Blue** | 2,000 | 1,008 | **50.40%** | 0.40% |
| **Green** | 2,000 | 1,016 | **50.80%** | 0.80% |
| **Summary** | **3,000 games** | — | **Max dev: 1.20%** (target <= 5.0%) | **Spread: 2.00%** |

**Cross-Faction Pairwise Win-Rate Matrix (800 bidirectional games per pair)**:

| Row \ Col | Red | Blue | Green |
| :--- | :---: | :---: | :---: |
| **Red** | 50.0% *(mirror)* | **52.0%** (416/800) | **45.0%** (360/800) |
| **Blue** | **48.0%** (384/800) | 50.0% *(mirror)* | **53.0%** (424/800) |
| **Green** | **55.0%** (440/800) | **47.0%** (376/800) | 50.0% *(mirror)* |

Max pairwise deviation is **5.00%** (within the <= 8.0% target). Full deck-search logs are archived in [`ppo_introspection_report.md`](ppo_introspection_report.md).

<p align="center">
  <img src="figure_brawl_comparison.png" alt="Three-faction convergence R0 to R2 and pairwise matrix (labels in Chinese)" width="96%">
</p>

*(Note: Chart axis labels in the exported PNG figures are currently in Chinese.)*

---

## Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Unit Tests (No API Key Required)

```bash
python -m unittest discover -s tests -v
```

### Run Frozen-Policy Evaluation or Single-Match Replay

```bash
# Multi-faction frozen evaluation (300 episodes quick check; default 3000)
python train_brawl.py --cards cards_config.json --decks decks_config.json --episodes 300 --eval-only

# Step-by-step terminal match replay
python eval_play.py --cards cards_config.json --decks decks_config.json --p0 Red --p1 Blue
```

### Launch Local Web Console

```bash
python -m uvicorn web_app.main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` for PVE / AI-vs-AI match visualization, custom deck building, and win-rate dashboards.

### Run End-to-End Balance Pipeline (Requires `DEEPSEEK_API_KEY`)

```bash
# Quick dry run without printing new cards
python pipeline_orchestrator.py --skip-print --skip-art --dry-run --max-outer-iterations 2
```

---

## Current Status & Known Limitations

- **First-Player Advantage**: Although bidirectional faction win rates converged to `48.8%–50.8%` across 3,000 frozen games, splitting by turn order shows an overall first-player (`P0`) win rate of **54.97%** (`1,649 / 3,000`; `55.5%` across 600 mirror matches). Adjusting second-player compensation to reduce turn-order deviation within `±2%` is still in progress.
- **Hardcoded Mana-Curve Constraints**: Delayed-payoff archetypes (such as Green ramp) are still under-valued by short-horizon PPO probing and require explicit curve floors in `deck_builder_ppo.py` (`FACTION_CURVE_RULES`). Exploring how to replace manual constraints with adaptive, relaxable LLM-derived constraints is the primary motivation for follow-up research.
- **Excluded Artifacts**: Trained weights (`*.pth`) and local API credentials (`.env`, `llm_config.json`) are excluded via `.gitignore`.

---

## License

MIT License — see [`LICENSE`](LICENSE).
