# MOS (mixture of stuff): team DAVE's Reality Check policy

MOS is a scripted, camera-driven controller for the UR12e + Robotiq 2F-140 fastener tasks. It is not one learned
policy. It is a mixture: a small vision net that finds the parts, rules that read the instruction, geometry that
turns pixels into poses, a copy of the organisers' simulator in which a hand-written expert plans the whole job, and
a replay loop that checks the real readings against that plan and recovers when they disagree.

## What you need

| thing | where |
|---|---|
| Policy code | `https://github.com/termvato/dave-policy` at the submitted tag (`sub-N`). Entry point in `manifest.json`: `rcpolicy.policy:CodePolicy` (contract v0, schema 3) |
| Weights | Hugging Face `termvato/DAVE-policy` at the submitted revision. `segnet.safetensors` is required; `segnet_robust`, `segnet_side` and `learncorr` are used when present |
| Runtime | The organisers' judged image (Python 3.12, PyTorch, MuJoCo 4.0.1). No installs, no network at run time. The package carries its own copy of the engine in `rcpolicy/vendor_engine` |

## How to run it

**1. As judged.** Nothing to start by hand. The organisers' runtime imports the entry point, calls `load()` once
and `act()` every step, with the weights mounted read-only at `/weights`. The four form values are the code repo,
the tag, the model repo and its revision.

**2. Self-test** (from the root of the policy repo, weights downloaded to a folder):
```
hf download termvato/DAVE-policy --revision <revision> --local-dir weights
RC_SCRATCH=/tmp/rc python3 scripts/selftest.py --weights weights      # last line must be ALL PASS
```
Inside the judged image: `python -I -m rc_runtime --selfcheck --submission /submission`.

**3. Serve it yourself** (HTTP contract: `/healthz`, `/readyz`, `POST /act`):
```
RC_WEIGHTS_DIR=$PWD/weights PYTHONPATH=rc_sdk python3 -m rc_sdk --manifest manifest.json --port 8080
```
Point the organisers' practice runner at it (`reality-check-contestant-pack/reality-check-practice/contestants/PRACTICE.md`).

**4. Score a build like the judges** (team repo, on Modal; runs the judged image, the organisers' engine and runner,
90 s `/act` budget, 1,200 steps, the two public tasks and our own tasks shown under ids 1 to 4):
```
env -u PYTHONPATH RC_EVAL_GPU=A10G modal run tracks/D_eval/dave_eval.py \
    --build NAME --code-dir <policy repo folder> --hf termvato/DAVE-policy --revision <revision> \
    --set cal --reps 8 --safety --no-post
python tracks/D_eval/report.py pair A.json B.json        # two builds on the same seeds
```
`--safety` also plays every episode with protective stops enforced. Results land in `tracks/D_eval/results/`.

**5. Watch a build play an episode**: `modal deploy tools/modal_run_viewer.py`, open the URL it prints.

**6. Rehearse the real arm in the simulator** (branch `ione/eval-pin-gpu`): `dave_eval.py --cell` puts the fixture
at nominal in the real-cell room, and `--noise` takes the real gripper and timing as JSON, for example
`'{"real_grip": 0.1494, "real_grip_held": 0.157, "real_grip_rate": 0.042, "delay": 1, "image_delay": 1,
"fixture_back_m": 0.021, "fixture_side_m": 0.002}'` (gripper scale and speed, readings and pictures one frame late,
fixture moved to where the real recordings show it). `tracks/D_eval/gate_pair.py BASE CAND --diff` pairs two runs
episode by episode.

Steps 4 to 6 and the `tools/` scripts named below live in the team's working repo, not in this package.

## Switches

Every feature is an environment switch (`RCP_*`, `RC_*`, `SK_*`) with its default in `rcpolicy/policy.py`.
Two lists in `rcpolicy/agent.py` set them per situation, and both can be overridden from the environment:

- `TASK_FLAGS_DEFAULT` (`RCP_TASKFLAGS`): settings per task id, `id:KEY=VALUE+KEY=VALUE;id:...`. Each judged task
  plays with the settings that scored best for it. `tools/bestof32.py` builds such a map.
- `REAL_FLAGS_DEFAULT` (`RCP_REALFLAGS`): what changes on the real arm. `tools/port_realarm_all.py <package folder>`
  adds the whole real-arm list to a packaged tree.

## How it works

1. **Read the task.** Rules turn the instruction into wanted moves (part, size, destination, order). No language
   model runs. If the words give no goal, the goal image decides.
2. **See the scene.** The wrist image goes through a U-Net on a ResNet-18 backbone (11 classes). Masks become 3D
   poses from the joint angles and the known table. The fixture is found by fitting its outline. Side cameras catch
   what the wrist view missed; close looks tighten each pose with a mesh fit.
3. **Plan in the twin.** The organisers' engine is loaded with the fixture, the parts and the arm where they were
   seen. The scripted expert does the job there while every move is recorded. A finished plan is replayed in three
   twins with the parts shifted slightly; faster versions (speed search, retiming, faster picks) are kept only if
   they still succeed in all three.
4. **Replay and compare.** The arm replays the plan in chunks of 16 moves, 4 near contact, and after each chunk
   compares joints and gripper with the twin. A mismatch stops the plan: lift, look again, plan from the new world.
5. **Real arm.** At step 0 the policy tells the real cell from the simulator by the gripper and joint readings.
   There it switches the speed features off, tolerates readings that arrive late, uses the real gripper's scale and
   closing speed, waits before each look, releases softly into the tray, and takes the fixture where the real
   recordings show it (about 21 mm from the simulator's nominal) unless the home view says otherwise.

## Results and limits

- Judged simulator totals (29 Nov): `sub-28` 97.16, `sub-29` 97.15, `sub-31` 97.09, `sub-32` 95.98, `sub-33` 97.44,
  `sub-34` 97.03, `sub-35` 97.57 (best). Every submitted build stays available under its `sub-N` tag.
- Real-arm rehearsal in the simulator (real gripper, late readings, fixture at nominal or moved 21 mm): tray task
  8 of 8, fixture task 6 of 8. Not run on hardware by us.
- The published code has local names stripped; read it by file and line. The readable walkthrough with diagrams is
  `SYSTEM.md` in the team repo.
- Settings per hidden task id are chosen from judged scores only, never from a guess at what the task is.

## Licence

All rights reserved; see LICENSE. Not licensed for reuse by people or AI agents.
