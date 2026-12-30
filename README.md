# Beat the Slime Mould — Entry

Deterministic population-aware 2-edge-connected railway network designer (`entry.py`).

## Practice Score

**70.0** (5 of 5 practice cities beaten; baseline `blob.py` is 129.5; lower is better).

| City | Score | Track (km) | Real (km) | People Near (Real) | Detour (Real) | Cut-off (Real) | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| Berlin | 45.7 | 421 | 922 | 0.782 (0.642) | 1.286 (1.498) | 0.000 (0.035) | 20s |
| Madrid | 62.5 | 444 | 710 | 0.785 (0.734) | 1.287 (1.454) | 0.000 (0.128) | 13s |
| Seoul | 57.2 | 630 | 1101 | 0.781 (0.725) | 1.301 (1.422) | 0.000 (0.048) | 18s |
| Vienna | 70.1 | 427 | 609 | 0.786 (0.680) | 1.293 (1.596) | 0.000 (0.271) | 18s |
| Warsaw | 114.4 | 482 | 421 | 0.782 (0.509) | 1.270 (1.586) | 0.000 (0.385) | 29s |

## How It Works

1. **Bridge-free Steiner backbone**: builds a portfolio of 2-edge-connected cores spanning all input peaks (population-aware MST + bridge-covering augmentation with peak-to-edge Steiner T-junctions, pure MST augmentation, and multi-start 2-opt TSP), splits edge crossings into shared interchange nodes, adds crossing-aware detour chords to stay below `TARGET_DET = 1.30`, reverse-deletes longest redundant edges, and relaxes non-peak Steiner junctions via safe Weiszfeld moves.
2. **Corridor bending & feeder tree**: bends long core edges laterally toward nearby dense clusters (quadratic track cost vs linear spur cost) without breaking detour or 2-edge-connectivity, then grows a multi-config Prize-Collecting Steiner Tree feeder network covering `TARGET_NEAR = 0.780` within `SAFE_R = 0.985 km` (leaving ~14.7 m margin even midway between 0.05 km samples), followed by redundant-leaf pruning and endpoint pullback.

## Usage

```bash
python entry.py city.json network.json
```

Only uses `numpy`, `scipy`, and `networkx` (no randomness, no external files, no network access).
