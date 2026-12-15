<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/title_dark.png">
    <img src="docs/img/title_light.png" width="620" alt="Live Imitation: Robot Learning in Minutes">
  </picture>
</p>

<p align="center">
  <a href="https://aneeshers.github.io">Aneesh Muppidi</a><sup>*</sup> &nbsp;&nbsp;
  <a href="https://ankile.com">Lars Ankile</a> &nbsp;&nbsp;
  <a href="https://johnyao93.github.io">John Hua Yao</a>
  <br>
  <a href="https://ajaysridhar.com">Ajay Sridhar</a> &nbsp;&nbsp;
  <a href="https://jwbkim.github.io">Ji Woong Kim</a> &nbsp;&nbsp;
  <a href="https://ai.stanford.edu/~cbfinn/">Chelsea Finn</a>
  <br><br>
  <img src="docs/img/stanford_logo.svg" height="26" alt="Stanford logo"> &nbsp;Stanford University
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://irislab.stanford.edu"><img src="docs/img/iris_logo.png" height="42" alt="IRIS Lab"></a>
  <br>
  <sub><sup>*</sup>Correspondence to <a href="mailto:aneeshm@stanford.edu">aneeshm@stanford.edu</a></sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.16126"><img src="https://img.shields.io/badge/arXiv-2612.16126-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://aneeshers.github.io/live-imitation/"><img src="https://img.shields.io/badge/Website-2c6fad?style=flat-square" alt="Project website"></a>
  <a href="docs/TUTORIAL.md"><img src="https://img.shields.io/badge/Tutorial-3d4f73?style=flat-square" alt="Tutorial"></a>
  <a href="https://aneeshers.github.io/live-imitation/#minutes"><img src="https://img.shields.io/badge/Video-3d4f73?style=flat-square" alt="Video"></a>
</p>

<p align="center">
  <img src="docs/img/reel_bow_arrow.gif" width="49%" alt="Shooting an arrow with live imitation: human demonstrations, then interventions, then the policy alone, with the session timeline below">
  <img src="docs/img/reel_match_striking.gif" width="49%" alt="Striking a match with live imitation: the online episodes of one session with resets and evaluations cut, with the session timeline below">
  <br>
  <sub>Shooting an arrow (left) and striking a match (right) with live imitation, each learned in one session. The bar
  below each clip is the session, colored by who moved the arms. The match clip cuts the resets and evaluations between
  online episodes.</sub>
</p>

<p align="center">
  <a href="docs/TUTORIAL.md">Tutorial</a> &nbsp;|&nbsp;
  <a href="TIPS.md">Tips</a> &nbsp;|&nbsp;
  <a href="docs/KERNELS.md">Kernels</a>
</p>

Live imitation teaches a real robot a new manipulation task while you teach it. You demonstrate by moving the arms by
hand, a diffusion policy trains live on a GPU machine, and the robot always runs the latest weights. When the policy
goes wrong, you step on a foot pedal and correct it by hand. A task goes from nothing to the robot doing it alone
within one session.

The data rule is human-gated DAgger ([HG-DAgger](https://arxiv.org/abs/1810.02890), Kelly et al., 2019); what is new is
the speed. While it serves the robot, the learner trains at 6,800 to 7,700 examples per second on two GPUs and answers
each policy query in a median of 11.8 ms, so the deployed weights are a median of 115 ms old when you take over and a
correction shows up in the policy within the same session.

> [!NOTE]
> **Using live imitation as a baseline?** Read [TIPS.md](TIPS.md) first and follow it. The hands-free replays,
> consistent and varied demonstrations, enough episodes for the normalization, and smooth motion decide whether the
> method works. A run that does not follow it is not a valid reproduction of live imitation.

## Wall-clock time, not samples

Sample-efficient methods look fast when success is plotted against online samples. Plotted against wall-clock time
from power-on, the same curve is stretched by the machinery these methods add to learn as much as possible from each
sample, such as offline stages, extra compute per sample and retraining rounds, so a reliable policy still takes hours
or even days.

<p align="center">
  <img src="docs/img/anim_wallclock.gif" width="90%" alt="A success curve against online samples rises quickly. Against wall-clock time from power-on, offline stages shift it right, extra compute per sample stretches it, and retraining rounds add idle gaps">
</p>

Across nine real-world bimanual tasks, live imitation, with optional RL, reaches 88 to 100% success on seven tasks in
17 to 40 minutes of robot power-on, and 63 to 69% on the two hardest tasks within an hour. Against Online HG-DAgger,
EXPO-FT and HIL-SERL on four tasks, it reaches high success on three of them before any baseline begins online
learning. On all four, it reaches the best baseline's final success in 2.9 to 6.5 times less wall-clock time, and at
the same online learning time it is 12 to 25 points above the best baseline.

<p align="center">
  <img src="docs/img/anim_results.gif" width="100%" alt="Success against minutes from power-on and against online minutes on four tasks, for live imitation and three baselines">
</p>

## How a session goes

After 10 successful demonstrations by hand, the learner fixes its normalization and starts training. Once the loss in
the robot window is below 1, the policy starts the episodes. When it goes wrong, you press a pedal, the arms float, and
you finish the task by hand. Only the human steps of successful episodes are trained on, so end every correction in a
success. Two intervention styles work best:

- the policy starts, and you take over and finish the task;
- you start, hand over to the policy, and take over again to finish.

Replays are for kinesthetic teaching: after each demonstration the robot offers to repeat it hands-free, so the policy
also sees the motion without your hands in the camera views. The method also works with teleoperation, such as leader
arms, and then the replays can be skipped. For kinesthetic teaching on ALOHA-style arms, see also
[FlashAloha](https://github.com/JohnYao93/flash-aloha).

<p align="center">
  <img src="docs/img/window_replay.gif" width="49%" alt="The robot window: matching the scene to the overlay, then a hands-free replay">
  <img src="docs/img/window_takeover.gif" width="49%" alt="The robot window: a takeover from the policy and a hand-back">
  <br>
  <sub>The robot window during a replay (left) and a takeover and hand-back (right).</sub>
</p>

<p align="center">
  <img src="docs/img/window_training.jpg" width="70%" alt="The robot window while the learner trains, with the BC loss in the status line">
  <br>
  <sub>The robot window while the learner trains: updates, loss and inference time in the status line.</sub>
</p>

## Implementations

The robot side is the same for all of them; only the learner changes.

| Method | File |
|---|---|
| Live imitation, custom CUDA kernels | `learner/live_imitation.py` |
| Live imitation, stock JAX | `learner/live_imitation_stock.py` |
| Live imitation + critic ([IDQL](https://arxiv.org/abs/2304.10573)) | `learner/idql.py` |
| Live imitation + frozen residual (RL on top of a frozen policy) | `learner/residual.py` |

**The custom kernels train about 2.7x faster than stock JAX, and about 3x faster while also serving the robot.** They are written for two NVIDIA
A40s, and with agentic coding porting them to other GPUs should be quick: [docs/KERNELS.md](docs/KERNELS.md) explains
how. If you would rather not, use the **stock JAX implementation**, which runs on any two GPUs that JAX supports.

## Getting started

The robot computer (Linux with a display) drives the arms, cameras and foot pedal. The learner runs on a GPU machine
with two GPUs: the robot computer itself, a workstation, or a slurm node. [docs/TUTORIAL.md](docs/TUTORIAL.md) walks
through a full session on our rig: installation, every command, each window, and what to do when something goes wrong.

```bash
pip install -r requirements-robot.txt                                       # robot computer
pip install -r requirements-learner.txt && bash learner/fast/build.sh 5 4   # GPU machine, once

python setup_task.py --task configs/tasks/my_task.json               # set the reset pose and the cameras
bash scripts/launch.sh live_imitation my_task_01 my_task 12345678    # method, run name, task, slurm job id
tmux attach -t li_my_task_01                                         # learner, tunnel and robot windows
```

To use another robot, replace the classes in `hardware/` ([tutorial](docs/TUTORIAL.md), section 1). To use another
cluster, edit `scripts/cluster.env`.

<details>
<summary>Code layout</summary>

```
hardware/   the arms, cameras and foot pedal                                      <- your robot
actor.py    the control loop and robot window on the robot computer
wire.py     the messages between the robot computer and the learner
episode.py  the episode format, written on the robot computer and read by the learner
safety.py   the joint, speed and acceleration limits, checked on both sides
learner/    the learner server, one file per method, the networks and the policy
scripts/    launch.sh and learner.sh, and cluster.env with your cluster settings  <- your cluster
configs/    rig.json (your hardware), policy.json (control settings), tasks/
```

</details>

## Use of LLMs

We used LLMs to assist with cleaning up the code and with code generation. Please contact
[aneeshm@stanford.edu](mailto:aneeshm@stanford.edu) with any questions about the code.
