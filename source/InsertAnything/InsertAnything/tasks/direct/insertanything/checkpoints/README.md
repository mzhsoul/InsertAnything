---
license: bsd-3-clause
library_name: rl-games
tags:
  - isaac-lab
  - reinforcement-learning
  - robotics
  - peg-in-hole
  - contact-rich-manipulation
  - tactile-sensing
  - sim-to-real
  - insertanything
---

# InsertAnything Checkpoints

Pretrained RL-Games policies for the single-hole precision-insertion environments released with **[InsertAnything: Generalizable Contact-Rich Precision Insertion from Simulation to Reality](https://arxiv.org/abs/2609.24511)**.

The policies were trained entirely in Isaac Lab. They use deployable robot observations together with the three-axis sum of normal and friction forces on both fingertips in the `panda_hand` frame for contact-aware motion correction. The files are intended for evaluation, visualization, and reproducibility checks with the accompanying InsertAnything codebase.

## Released files

| Checkpoint | Isaac Lab task | Observation dim | Configuration | SHA256 |
| --- | --- | ---: | --- | --- |
| `InsertAnything-LHole-III-Direct-v0.pth` | `InsertAnything-LHole-III-Direct-v0` | 26 | L-shape, Tol. III, bilateral fingertip force, state-independent policy standard deviation | `72499d0d35afe41c86d6321aacec1a49dcc5995f55dd208efa43ab038696ffc1` |
| `InsertAnything-HexagonHole-III-Direct-v0.pth` | `InsertAnything-HexagonHole-III-Direct-v0` | 26 | Hexagon, Tol. III, bilateral fingertip force, state-independent policy standard deviation | `9a0323c08a1b644953038466b4fb4421fb26c2e7930d8964d9f0937c198dae50` |

The checkpoint and task names must match because geometry, observation construction, symmetry handling, and control settings are defined by the registered Isaac Lab task.

## Download

Install the Hugging Face CLI and download the files from the root of the InsertAnything repository:

```bash
python -m pip install -U huggingface_hub

hf download tOMRmA/InsertAnything-checkpoints InsertAnything-LHole-III-Direct-v0.pth \
  --repo-type model \
  --local-dir source/InsertAnything/InsertAnything/tasks/direct/insertanything/checkpoints

hf download tOMRmA/InsertAnything-checkpoints InsertAnything-HexagonHole-III-Direct-v0.pth \
  --repo-type model \
  --local-dir source/InsertAnything/InsertAnything/tasks/direct/insertanything/checkpoints
```

## Evaluation

Install the InsertAnything extension and its Isaac Lab dependencies before running these commands.

### L-shape Tol. III

```bash
python scripts/rl_games/play.py \
  --task InsertAnything-LHole-III-Direct-v0 \
  --num_envs 128 \
  --headless \
  --seed 0 \
  --max_episodes 3 \
  --checkpoint source/InsertAnything/InsertAnything/tasks/direct/insertanything/checkpoints/InsertAnything-LHole-III-Direct-v0.pth
```

With Isaac Sim 5.0, seed 0, and 128 environments, the episode success rates were 81.25%, 84.38%, and 75.78% (309/384 trials, 80.47% overall).

### Hexagon Tol. III

```bash
python scripts/rl_games/play.py \
  --task InsertAnything-HexagonHole-III-Direct-v0 \
  --num_envs 128 \
  --headless \
  --seed 0 \
  --max_episodes 3 \
  --checkpoint source/InsertAnything/InsertAnything/tasks/direct/insertanything/checkpoints/InsertAnything-HexagonHole-III-Direct-v0.pth
```

Under the same protocol, the episode success rates were 92.97%, 93.75%, and 92.97% (358/384 trials, 93.23% overall).

Results can vary with the simulator version, hardware, and random seed.

## Integrity check

```bash
sha256sum source/InsertAnything/InsertAnything/tasks/direct/insertanything/checkpoints/*.pth
```

Compare the returned hashes with the table above before evaluation.

## License

The checkpoints are released under the BSD 3-Clause license.
