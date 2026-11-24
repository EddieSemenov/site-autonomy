# Route demo results (Isaac Sim 6.2, 23 Nov 2026)

Setup: stock NVIDIA Spot flat-terrain policy, pure pursuit (1.0 m lookahead, 1.0 m/s; 0.4 m and 0.3 m/s within 1.5 m of a viewpoint), 23 viewpoints, nominal route 95.4 m. One unmapped 3.8 to 5.8 m barrier per seed, placed across the route. Forward raycast fan (13 rays, ±60°, 2.5 m). Detour = A* from Spot to the first clear route point past the blockage. Ground-truth pose, noiseless sensing.

| run | barrier at (site m) | status | viewpoints ≤ 0.3 m | detours | extra distance | time |
|---|---|---|---|---|---|---|
| clean | none | completed | 22/23 | 0 | -0.6 m | 148 s |
| seed 1 | (5.1, 1.0) | completed | 22/23 | 1 | 3.0 m | 157 s |
| seed 2 | (8.7, 17.9) | completed | 21/23 | 1 | 6.2 m | 164 s |
| seed 3 | (11.5, 1.0) | completed | 21/23 | 2 | 3.0 m | 158 s |
| seed 4 | (11.5, 1.0) | completed | 21/23 | 2 | 2.3 m | 157 s |
| seed 5 | (8.4, 11.4) | completed | 21/23 | 2 | 2.7 m | 155 s |
| seed 6 | (12.0, 15.8) | completed | 22/23 | 1 | 3.1 m | 155 s |
| seed 7 | (16.9, 1.1) | completed | 21/23 | 2 | 6.4 m | 167 s |
| seed 8 | (11.0, 1.0) | completed | 20/23 | 1 | 1.8 m | 158 s |

Across 8 barrier seeds: 8/8 completed, 0 falls, 0 stuck, barrier detected every time. Coverage 91.9% mean (87 to 96%). Extra distance 3.6 m mean (max 6.4 m). Time +7% over the clean run. Planning 0.1 to 0.3 s per mission.

Earlier controller comparison (seed 1): 1.0 m lookahead everywhere gave 13/23 viewpoints in 105 s; slowing near viewpoints gave 22/23 in 157 s.

## Failure modes

1. Viewpoint 14 (135° corner) missed in every run at 0.40 to 0.43 m. Corner geometry vs the controller, not the barrier. Fix: approach sharp-corner viewpoints along a short straight, or slow further only there.
2. Barrier on or next to a viewpoint (seeds 3, 4, 7, 8 at viewpoints 7 and 8; seed 2 at 16; seed 5 at 12): the detour goes round it and the viewpoint is skipped (0.5 to 1.2 m away). Fix: when a viewpoint becomes blocked, swap in a free viewpoint on another side of the same column (the fallback already used in replan.py and mission_demo.py).
3. Seed 8 viewpoint 20 missed at 0.304 m: a tolerance-edge case.
4. Seed 7 max cross-track 0.79 m: detour round a barrier sitting on a corner viewpoint.

## What this doesn't prove

Ground-truth pose, perfect sensing, one static obstacle present from the start, flat slab, one floor.
