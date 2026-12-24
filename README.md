# Humanoid Jab: Curriculum RL in MuJoCo MJX

Training a simulated humanoid to throw a jab with PPO, using a three-stage curriculum. Final project for EEC 289A (UC Davis).

![Stage 3: reach-and-return cycle](media/stage3_reach.gif)

## Overview

The humanoid is the MuJoCo MJX test humanoid (17 bodies), adapted from the MuJoCo MJX tutorial that trains it to stand. I extended the environment so the reward can track the positions of several body parts, then trained it in stages, with each stage starting from the previous stage's policy.

- **Simulator:** MuJoCo MJX (JAX), via Brax
- **Algorithm:** PPO (`brax.training.agents.ppo`)
- **Scale:** 3,072 parallel environments on a single Colab GPU; each stage trains in about 4–7 minutes

## Curriculum

![The three curriculum stages](media/curriculum.jpg)

| Stage | Goal | Steps | Key reward terms |
| --- | --- | --- | --- |
| 1. Stand | Stay upright with feet in place | 10M | Foot position targets; forward reward off |
| 2. Reach | Extend the left hand to a fixed point in front | 40M | Right-foot anchor; left-hand target |
| 3. Reach and return | Alternate the left hand between a reach target and a rest position near the head | 20M | Reach–rest cycle; pelvis and right-foot anchors |

## Reward design

Each step's reward is

```
reward = alive bonus + forward reward + position terms + reach terms − control cost
```

- **Position terms:** a list of `(body, target, weight)` entries. Each adds `−weight × distance(body, target)`. The target can be a fixed point or another body (for example, the right hand tracking the head).
- **Reach–rest cycle (stage 3):** a two-state machine. The hand is rewarded for approaching the current target (reach point or rest position). When it arrives within a threshold, it gets a bonus of +6 and the target switches. A cosine-similarity term rewards hand velocity pointing toward the current target.
- **Observations** include the current target and the cycle state, so the policy knows which way to move.

## Results and failure analysis

The policy learns to stand, reach, and cycle the hand between the reach and rest positions. In stage 3 it holds a guard near the head and extends the arm about every 1.5–2 seconds early in the rollout. Later in the rollout the extensions shrink to small movements near the guard. Two behaviors fell short of a real jab:

1. **A slow oscillation instead of a snap.** The cosine-similarity term rewards the *direction* of the hand's motion but not its *speed*, and the control cost penalizes effort. Nothing in the reward values speed, so slow motion is optimal. The reward underspecified what makes a punch a punch.
2. **The whole body moving toward the target.** Instead of extending only the arm, the humanoid moved its whole body. In stage 2 it reaches the far target by lunging: it leans forward and spreads its feet. Anchoring the pelvis and right foot in stage 3 reduced this but did not eliminate it. Two likely causes:
   - Stages 2 and 3 leave the forward-velocity reward at its default weight (1.25), which rewards moving the center of mass forward.
   - The reach targets (x = 1.0 m in stage 2, 0.7 m in stage 3) are near or beyond arm's length from the shoulder, so leaning or stepping is the easiest way to reach them.

## What I would try next

- Set the forward-velocity reward to zero in stages 2 and 3.
- Move reach targets within arm's length.
- Reward the hand's speed along the punch direction at extension, so a fast strike scores higher than a slow one.
- Penalize pelvis velocity directly instead of only its position.

## Repository contents

- `notebooks/`: the training notebook (environment, training, rollouts, rendering)
- `checkpoints/`: trained policies for each stage
- `videos/`: rendered rollouts for each stage
- `media/`: the GIF and images used in this README

## Running it

1. Open the notebook in Google Colab with a GPU runtime.
2. Run the setup cells to install MuJoCo, MJX and Brax.
3. Run each stage's cells in order. Each stage loads the previous stage's checkpoint.

Pushing checkpoints back to GitHub from Colab requires a `GITHUB_TOKEN` stored in Colab's secrets. Training and rendering do not.
