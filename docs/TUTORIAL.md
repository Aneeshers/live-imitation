# Tutorial: one live imitation session

This tutorial goes through one live imitation session, from an empty task file to a policy that does the task on its
own, and explains what you see on the way. It uses our rig: two Trossen WidowX AI arms, three USB cameras (`external`,
`wrist` and `wrist_left`), a USB foot switch with three pedals, and a slurm GPU node with two NVIDIA A40s. The
screenshots and clips are from recorded sessions of our `block_release` task: stack the blue block on the green one
and let go. They were taken with development builds of this code. We cropped away a settings line that the current
robot window no longer shows, and kept only frames whose text matches the current code.

Unless a step says otherwise, run every command on the robot computer, from the repository root.

## Words used here

| Word | Meaning |
|---|---|
| robot computer | The Linux computer the arms, cameras and pedal plug into. It runs `setup_task.py`, `launch.sh` and the actor. |
| actor | `actor.py`: the control loop and the robot window, on the robot computer. |
| GPU machine | The computer with two GPUs that runs the learner. In our setup, a slurm node. It can also be the robot computer. |
| learner | `learner/server.py` with one method file: it stores the episodes, trains the policy and answers requests for actions. |
| step, tick | One control cycle: 50 ms at 20 Hz. Every step of an episode records the camera images, the joint positions and the targets sent to the arms. |
| joint positions | 14 numbers: joints 0 to 6 are the first arm in `rig.json` (6 is its jaw), 7 to 13 the second. The jaws are in meters, the other joints in radians. |
| chunk | The 5 future joint-position targets the policy predicts from one observation. The robot executes 4 of them. |
| episode | One attempt at the task, from the pedal press that starts it to the press that ends it as a success or a failure. |
| human step, policy step | Who moved the arms at that step. The action of a human step is the joint positions measured at the next step, whatever moved the arms. |
| committed episode | An episode the learner has received and that you did not discard. The actor sends an episode when the next one starts, so until then you can still discard it. |
| replay | The robot repeating the targets of a human demonstration by itself, with nobody touching it. |
| automatic normalization | The mean and standard deviation of each joint, computed once from the first 10 successful human demonstrations, and used to scale the policy's inputs and outputs for the whole run. |
| update, block | An update is one gradient step on a batch of 960 training rows (a training row is a human step of a committed success, or a step of an accepted replay, with its next 5 actions). The learner trains in blocks of 5 updates and takes in new episodes between blocks. |
| BC loss | The policy's training loss: how well the denoising network predicts the noise added to the normalized chunks. It starts around 4 and falls as the policy learns; we start the policy once it is below 1. |
| LEFT, MIDDLE, RIGHT | The three pedals, from left to right. Keys 1, 2 and 3 in the robot window do the same. "Double MIDDLE" is two MIDDLE presses within half a second. |
| float | The arm motors only compensate for gravity, so you can move the arms by hand and the jaws open and close freely. |

## 1. Before you start

**Robot computer.** It runs Linux with a desktop, since the robot window is a window on its screen. It needs Python
3.10 or newer, `tmux` and an SSH client. Install the Python packages with

```bash
pip install -r requirements-robot.txt
```

If you install them in a virtual environment, activate it before running `setup_task.py`, and set `ROBOT_PYTHON` in
`scripts/cluster.env` (below) to its `python`.

- **Arms.** Each arm connects over Ethernet and has a fixed IP address (ours are `192.168.1.5` and `192.168.1.4`).
  Give a network port of the robot computer an address on the same subnet. The driver is `trossen-arm` 1.10.0, from
  the requirements; set up the arms with Trossen's own instructions first.
- **Cameras.** Any USB camera that Linux reads through V4L2 (Video4Linux). Ours run at 640 x 480 and 30 frames per
  second.
- **Foot pedal.** A USB foot switch that reports itself as a keyboard. The actor reads it directly as an input device,
  so your user needs read and write access to its `/dev/input/event*` file: add yourself to the `input` group (`sudo
  usermod -aG input $USER`, then log out and in again), or add a udev rule for the device. `evtest` (`sudo apt install
  evtest`) lists the input devices and shows the key code of each pedal. If you replug the pedal and the actor reports
  that it cannot open it, the permission is gone: fix it again, for example with `sudo setfacl -m u:$USER:rw
  /dev/input/eventN` (the `acl` package).

**GPU machine.** It needs two NVIDIA GPUs (we use two A40s with 48 GB each), a CUDA 12 driver and Python 3.8 to 3.11.
Install the packages on the GPU machine with

```bash
pip install -r requirements-learner.txt
```

For `live_imitation.py`, build the custom kernels once, on the GPU machine:

```bash
bash learner/fast/build.sh 5 4     # chunk length and executed targets, from configs/policy.json
```

The build needs `nvcc` from the CUDA 12 toolkit and a CUTLASS checkout. Set `CUTLASS_DIR` to one, or `build.sh` clones
it, which needs internet access; on cluster nodes without it, clone CUTLASS on the login node first. (CUTLASS is
NVIDIA's library of CUDA matrix-multiply templates; the kernels are built from it.) The kernels are built for A40-class
GPUs (compute capability 8.6) and assume 3 cameras and 14 joints. [KERNELS.md](KERNELS.md) explains how to port them.
The stock JAX learner needs no build.

**A slurm job.** Slurm is the job scheduler of many GPU clusters. On a cluster, hold the two GPUs with a job that does
nothing, and the learner runs inside it. Ours was:

```bash
sbatch --gres=gpu:a40:2 --cpus-per-task=16 --mem=64G --time=5-00:00:00 --wrap 'sleep infinity'   # on the login node
```

The learner uses several CPU threads to gather training batches and keeps all images in memory, so do not go much
below 16 CPUs and 64 GB. The repository must be visible on the GPU node, on a shared file system or as a copy, and
`scripts/cluster.env` must exist there too.

**SSH.** `launch.sh` runs on the robot computer and uses SSH twice: `ssh LOGIN` to find the job's node and start the
learner there with `srun`, and `ssh NODE` for the tunnel to the learner's port. Both must work without a password
(an SSH key). If the GPU nodes can only be reached through the login node, add this to `~/.ssh/config` on the robot
computer, with your own node names:

```
Host gpu-node-*
    ProxyJump login.cluster.edu
```

**Configuration.** Three files describe your setup. `configs/rig.json` describes the robot:

```json
{
  "arms": {"left": {"ip": "192.168.1.5"}, "right": {"ip": "192.168.1.4"}},
  "cameras": {
    "external":   {"device": "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:5:1.0-video-index0", "width": 640, "height": 480, "fps": 30},
    "wrist":      {"device": "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:6.1.3:1.0-video-index0", "width": 640, "height": 480, "fps": 30},
    "wrist_left": {"device": "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:2:1.0-video-index0", "width": 640, "height": 480, "fps": 30}
  },
  "pedals": {"device": "/dev/input/by-id/usb-PCsensor_FootSwitch-event-kbd", "keys": {"2": "left", "3": "middle", "4": "right"}}
}
```

- `arms`: one entry per arm. Their order sets the joint numbers: the first arm is joints 0 to 6.
- `cameras`: use the `/dev/v4l/by-path/...` names (`ls /dev/v4l/by-path/`). They name the USB port, so they stay the
  same when a camera is replugged into the same port. The order of the cameras is the order in which the policy gets
  their images, and the order of the views in the robot window.
- `pedals`: the foot switch's input device, and the key code each pedal sends, as `evtest` shows it, mapped to LEFT,
  MIDDLE and RIGHT. Ours sends the codes of the keys 1, 2 and 3, which are 2, 3 and 4. The actor takes the device for
  itself, so pedal presses reach no other program.

`configs/policy.json` holds the control settings: 20 Hz control, chunks of 5 targets of which 4 are executed, the
speed and acceleration limits, the reset speed, and how long the arms hold after an episode ends (1 s). These and the
camera list become part of a run: the learner refuses a robot whose settings differ from the ones the run started with.

`scripts/cluster.env` holds the settings of your cluster. Copy `scripts/cluster.env.example` to it and fill it in:

```bash
LOGIN=login.cluster.edu                          # host that runs squeue / srun (slurm launches only)
REMOTE_DIR=/shared/you/live-imitation            # this repo as the GPU nodes see it
LEARNER_PYTHON=/shared/you/envs/jax/bin/python   # a node-local copy starts much faster than one on NFS
LEARNER_SETUP=''                                 # e.g. 'export LD_LIBRARY_PATH=/path/to/cudnn/lib:$LD_LIBRARY_PATH'
ROBOT_PYTHON=python3                             # python on the robot computer
RUNS=runs                                        # run directories, relative to the repo on the learner side
PORT=8299
```

**Another robot.** The actor talks to the hardware only through three classes in `hardware/`. To use other arms,
cameras or pedals, write classes with the same methods:

| Class | Method | What it does |
|---|---|---|
| `Arms` | `read()` | the measured joint positions and velocities, 7 per arm (6 joints and the jaw), and their time |
| | `float()` | gravity compensation only, so a person can move the arms |
| | `hold(q=None)` | hold `q`, or the current pose |
| | `target(q, goal_time)` | a new position target, reached in `goal_time` seconds; called at every tick |
| | `move(q, speed)` | move to `q` and return when the arms are there (to the reset pose); the actor calls it from a thread |
| | `heartbeat()` | called at every tick; without it the arms stop with an error |
| | `brake()`, `close()` | stop the motors, and release the connection |
| `Cameras` | `read()` | the latest frame of each camera: the stacked 128 x 128 crops for the policy and the full views for the window |
| `Pedals` | `poll()` | the set of pedals pressed since the last call, out of `left`, `middle` and `right` |

`Cameras.read()` raises `CameraLost` and `Pedals.poll()` raises `PedalLost` while a device is missing; the actor then
goes to FAULT (section 7). The stock JAX learner takes any number of cameras and joints; the custom kernels of
`live_imitation.py` assume 3 cameras and 14 joints.

## 2. Set up a task

A task is one JSON file in `configs/tasks/`, with the reset pose and the camera settings. This tutorial's task is
`block_release`; use your own name in its place. Nothing else may be
using the arms or cameras while you set it up.

```bash
python setup_task.py --task configs/tasks/block_release.json           # reset pose, then cameras
python setup_task.py --task configs/tasks/block_release.json reset     # only the reset pose
python setup_task.py --task configs/tasks/block_release.json cameras   # only the cameras
```

The file is created if it does not exist, and each step replaces only its own part of it.

**Reset pose.** The arms float (gravity compensated, jaws free) and the window shows every camera. Guide both arms to
the pose every episode will start from and press LEFT (or 1). The arms hold the pose they were in at the press, and it
is saved as `reset` once they have settled there. If they do not settle within 8 s, the window says so, the arms float
again, and you capture again. Pick a pose from which the whole task is reachable.

**Cameras.** Automatic exposure and white balance (and autofocus, on cameras that have it) are switched off, and the
current values are the starting point. The window shows one camera at a time: on the left the full frame with the
crop square in green, on the right the 128 x 128 image the policy gets.

| Key | |
|---|---|
| TAB | next camera |
| arrows | move the crop square (SHIFT: 5x faster) |
| + / - | resize the crop square |
| R | rotate the frame 90 degrees clockwise |
| E / D | exposure up / down (steps of 1.25x) |
| G / F | gain up / down |
| W / Q | white balance up / down |
| X / Z | focus up / down (cameras with autofocus) |
| S | save the crop, rotation and controls of every camera to the task file |
| ESC | quit |

The text under the images says `not saved` after every change until you press S. The crop should hold everything
the task needs and little else. ESC turns the arm motors off: support the arms before you press it.

The result looks like this:

```json
{
  "reset": {"left": [0.049, 1.070, 0.137, 0.776, 0.768, 0.127, 0.035], "right": [1.066, 1.076, 0.657, -0.685, -0.182, -2.435, 0.031]},
  "cameras": {
    "external": {"crop": [256, 8, 256], "rotate": 0, "controls": {"exposure_absolute": 141, "gain": 6, "white_balance_temperature": 3400, "...": "..."}},
    "...": {}
  }
}
```

## 3. Launch

Start a slurm job first (section 1), and note its job id. Then, on the robot computer:

```bash
bash scripts/launch.sh live_imitation block_release_06 block_release 12345678
tmux attach -t li_block_release_06
```

`launch.sh` takes four arguments: the method (a file in `learner/`), a name for the run, the task (a file in
`configs/tasks/`) and the slurm job id. A run is one session of training with its own episodes, normalization and
checkpoints; a new name starts a new run, and the name of an existing run resumes it (section 8). `launch.sh` writes a
private token to `runs/.RUN.token`, which the learner asks for before it accepts a connection, and opens the tmux
session `li_RUN` with three windows. `tmux attach` shows them; switch between them with Ctrl-b and the window number.

| Window | What runs there |
|---|---|
| `learner` | `ssh LOGIN`, then `srun --jobid=JOB --overlap ... scripts/learner.sh METHOD --run RUNS/RUN` on the GPU node; the token goes over stdin |
| `tunnel` | `ssh -N -L 127.0.0.1:PORT:127.0.0.1:PORT NODE`: the robot computer's port `PORT` now reaches the learner |
| `actor` | `actor.py --task configs/tasks/TASK.json --learner 127.0.0.1:PORT` on the robot computer |

Without a job id, the learner runs on the robot computer itself, which then needs the two GPUs, and there is no
`tunnel` window.

Arguments for the learner and the actor go in the variables `LEARNER_ARGS` and `ACTOR_ARGS`, in front of the command:

```bash
LEARNER_ARGS="--autonorm 8" ACTOR_ARGS="--smoothing c1 --goal-time 3" \
    bash scripts/launch.sh live_imitation block_release_07 block_release 12345678
```

The learner arguments are `--autonorm N` (the number of demonstrations that set the normalization, section 5) and the
method's own options (`python -m learner.live_imitation --help` on the GPU machine). The actor arguments set how
smooth the motion is:

- `--smoothing` is how each chunk is smoothed before the arms get it. The actor sends it with every request and the
  learner applies it, once. `poly3` fits it with a cubic curve that starts
  at the last target sent, `poly2` with a quadratic one, which is smoother, and `c1` with a cubic that also starts at
  the current velocity, so consecutive chunks join without a kink. The default is `poly2`.
- `--goal-time` is how many ticks the arm's controller takes to reach each target. Higher values give softer motion
  that lags the targets more. The default is 2.

The defaults were the smoothest on our robot.

**Without slurm.** If the learner runs on a GPU workstation that you can reach with SSH, start the three parts
yourself, each in its own terminal:

```bash
# robot computer: make a token that only you can read, and copy it to the workstation
mkdir -p runs; ssh gpu-workstation mkdir -p live-imitation/runs
(umask 077; head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n' > runs/.my_run.token)
scp runs/.my_run.token gpu-workstation:live-imitation/runs/

# GPU workstation, from the repository root (it reads LEARNER_PYTHON from scripts/cluster.env)
bash scripts/learner.sh live_imitation --run runs/my_run --port 8299 < runs/.my_run.token

# robot computer, once the learner prints "listening on": the tunnel, which keeps running
ssh -N -L 127.0.0.1:8299:127.0.0.1:8299 gpu-workstation

# robot computer, in another terminal: the actor
LI_TOKEN=$(cat runs/.my_run.token) python3 actor.py --task configs/tasks/block_release.json --learner 127.0.0.1:8299
```

**The robot window.** The actor starts only once the learner window prints

```
listening on 127.0.0.1:8299, run runs/block_release_06
```

which can take a minute on the first launch on a node. The robot window, titled `live imitation`, then opens in IDLE
with `learner: waiting for 10 successful demos | episodes 0`. The arms are switched off in IDLE, so support them and
press LEFT: they move to the reset pose (MOVING) and the window goes to READY.

![The robot window in IDLE](img/window_idle.jpg)

*IDLE, right after the actor connected. Top row: the full camera frames. Second row: the 128 x 128 crops the policy
gets, in `rig.json` order. Yellow: what each pedal does in this phase. Below it: the phase and the next start, the
last message (empty here), the learner state with the number of episodes it has, and the training updates, loss and
inference latency.*

The robot window is always in one of these phases. Its yellow line says what each pedal does there.

| Phase | What is happening | Pedals |
|---|---|---|
| IDLE | The actor just started, or the arms were switched off. | LEFT: move to the reset pose. Q: quit |
| MOVING | The arms move to the reset pose. | |
| READY | The arms hold the reset pose; set up the scene. | LEFT: start an episode. RIGHT: switch the next start between HUMAN and POLICY. Double MIDDLE: discard the last episode. Q: quit |
| HUMAN | The arms float and you move them. | LEFT: success. MIDDLE: failure. RIGHT: hand over to the policy (once the learner trains) |
| PRIMING | The arms hold while the first chunk of the policy is on its way. | RIGHT: take over. LEFT: success. MIDDLE: failure |
| POLICY | The policy moves the arms. | RIGHT: take over. LEFT: success. MIDDLE: failure |
| SETTLE | After a takeover, the arms hold until they are still, then float (HUMAN). | LEFT: success. MIDDLE: failure |
| STOPPED | The episode ended; the arms hold for a second, then move to the reset pose. | |
| OFFER | After a successful demonstration made entirely by hand: the robot offers to replay it. | LEFT: replay it. RIGHT: skip. Double MIDDLE: discard the demonstration |
| REPLAY | The robot replays the demonstration by itself. | any pedal: stop it |
| REVIEW | The replay ended. | LEFT: keep it as a demonstration. MIDDLE: reject it. After a stopped replay, any pedal: move to the reset pose |
| FAULT | A camera or the pedal dropped out (section 7). | LEFT, once everything is back: move to the reset pose |


## 4. The first 10 demonstrations and replay offers

At READY, LEFT starts an episode. Before the learner trains, every episode starts HUMAN: the arms float and you guide
them by hand. LEFT ends it as a success, MIDDLE as a failure (the window says `episode N: success` or
`episode N: truncated`, which means a failure). The arms then hold for a second (STOPPED) and move back to the reset
pose.

Training starts once the learner has 10 successful demonstrations made entirely by hand, each at least 10 steps (half
a second) long. Failures and accepted replays do not count toward the 10, and the 10th demonstration counts once the
learner has received it, which happens when the next episode starts.

![The robot window during a demonstration](img/window_human.jpg)

*HUMAN, during episode 5 of the run. The learner has 3 episodes so far; the status line shows dashes until it
trains.*

An episode is sent to the learner when the next one starts, so a double MIDDLE at READY can still discard it. The
actor window prints `[actor] episode uploaded: ... MB in ... s` for each one.

**Replay offers.** Replays are there for kinesthetic teaching. When you guide the arms by hand, your hands are in the
camera views in every demonstration, but not when the policy runs. A hands-free replay is the same motion without
hands in view, and training on demonstrations with and without hands makes the policy do better at test time.

After a successful demonstration made entirely by hand, the arms return to the reset pose and the window shows OFFER.
Each camera view now has the first frame of that demonstration blended over it at half strength. Put the scene back
to match the overlay, then press LEFT: the robot replays the demonstration's commands with nobody touching it. RIGHT
skips the replay and keeps the demonstration; a double MIDDLE discards the demonstration.

![OFFER with the overlay](img/window_offer.jpg)

*OFFER. The faded block in each view is where the block was when the demonstration started; the operator is sliding
the real block onto it.*

During REPLAY any pedal stops the arms: the window goes to REVIEW with `replay stopped: not kept. Any pedal: reset`, and
the next pedal sends the arms back to the reset pose. When a replay runs to the end the window goes to REVIEW with
`replay done. LEFT: keep it as a demo | MIDDLE: reject`: LEFT keeps it as another demonstration, recorded with the
robot's own commands, and MIDDLE rejects it (`replay not kept`). Keep a replay only if it did the task. Either way the
arms go back to the reset pose. A replay that would exceed the acceleration limit from the current pose is refused
before it starts (`replay refused: acceleration ...x the limit`).

![Matching the scene, then a hands-free replay](img/window_replay.gif)

*OFFER, then the hands-free replay of episode 11 (8 s). Watch the overlay in the raw views while the scene is matched,
then the message `hands-free replay of episode 11` while the arms move by themselves.*

![REVIEW after a replay](img/window_review.jpg)

*REVIEW after a replay that ran to the end, with the block stacked. The overlay of the demonstration's first frame
is still on in the raw views. LEFT keeps the replay.*

Only demonstrations made entirely by hand are offered. Episodes the policy took part in are never replayed. A kept
replay is training data, but it does not count toward the 10 demonstrations of the next step, since it repeats its
demonstration's trajectory. Until training starts, RIGHT at READY only answers
`the policy starts after 10 successful demos`.

Before you try to learn a new task, check that a hands-free replay of a demonstration still does the task. A replay
and the policy both send position targets, and under load or contact the arm stops short of a target it was guided
to by hand; if the replay misses, the policy will miss the same way ([TIPS.md](../TIPS.md) has what helps).

The learner does not depend on kinesthetic teaching: a human row stores the next measured joint positions, whatever
moved the arms. With teleoperation (for example leader arms, adapted into `hardware/`) your hands are not in view and
you can skip the replay offers with RIGHT at OFFER. For kinesthetic teaching on ALOHA-style arms, see also
[FlashAloha](https://github.com/JohnYao93/flash-aloha).

## 5. Automatic normalization

When the learner has 10 successful human demonstrations (replays excluded) with at least 10 steps each, it computes the
mean and standard deviation of the joint positions and actions of their human steps, writes them to
`runs/RUN/norm.json`, builds the policy and starts training. This is what the learner window printed in the run above:

```
listening on 127.0.0.1:8299, run runs/block_release_06
autonorm: joint 0 moved little in these demos (std 0.0965): using 0.100
autonorm: joint 7 moved little in these demos (std 0.0716): using 0.100
autonorm: joint 11 moved little in these demos (std 0.0766): using 0.100
automatic normalization from 10 episodes
training
blocks=50 loss=4.023 rows=1540 samples_per_s=8281 updates=250
blocks=100 loss=2.827 rows=1648 samples_per_s=8207 updates=500
blocks=150 loss=1.807 rows=1754 samples_per_s=7840 updates=750
blocks=200 loss=0.9829 rows=1960 samples_per_s=7977 updates=1000
blocks=250 loss=0.8246 rows=2060 samples_per_s=5874 updates=1250
blocks=300 loss=0.4795 rows=2151 samples_per_s=6693 updates=1500
```

An `autonorm: joint N moved little` line means that joint's standard deviation in these episodes was below the floor
(0.1 rad, or 5 mm for a jaw), and the floor is used instead. Without it, a joint that hardly moved in the first
demonstrations but moves later would sit far outside the range the policy can produce. Here joints 0 and 7 are the
base rotations of the two arms and 11 is the fifth joint of the second arm; this task barely uses them. If a joint
the task does need is listed, the demonstrations did not cover the task. The normalization is fixed for the run and
cannot be changed later, so quit (Q) and start a new run, with a new name, more varied demonstrations, and if you
like a larger number (`LEARNER_ARGS="--autonorm N"`). The new run starts from no episodes.

The training lines come every 50 blocks of 5 updates: `updates` is the number of gradient steps, `loss` the BC loss,
`rows` the number of human steps in committed successful episodes (the training data), and `samples_per_s` the training
speed.

![READY after training started](img/window_training.jpg)

*READY once the learner trains: `learner: training`, and RIGHT now switches the next start between HUMAN and POLICY
(here POLICY). This frame is from later in a run, after some policy episodes, so the inference latency is filled in
as well. The status line shows the training updates and loss once a second from the moment training starts, so you
can wait for a loss under 1 before the first POLICY start.*

10 is a safe default. For the shortest wall-clock time, as in our experiments, lower it to 7 or 8
(`LEARNER_ARGS="--autonorm 7"`); with fewer demonstrations the statistics depend more on how consistent you are, so
learning can be less stable if you demonstrate the task differently each time. Consistent demonstrations, the same
strategy every time, are also one of the largest factors in how quickly the policy learns.

## 6. The policy runs

Press RIGHT at READY so that `next start` reads POLICY, then LEFT. The arms hold (PRIMING) while the actor asks for
the first chunk, then the policy moves them (POLICY). It runs at 20 Hz on chunks of 5 targets, executes 4 of them,
and asks for the next chunk one tick before the current one runs out. Every chunk is checked against the joint limits,
the speed limit and the acceleration limit before the arms get it.

![PRIMING](img/window_priming.jpg)

*PRIMING, for a tenth of a second here: the arms hold while the first chunk is on its way. If the last episode is
still being uploaded, PRIMING waits for it to finish first, since the upload shares the tunnel with inference.*

![POLICY](img/window_policy.jpg)

*POLICY. The operator's hand stays near the arm, ready to take over. The status line shows the updates and loss of
the weights in use and the inference round trip (median and maximum over the last 200 requests).*

![A policy-only success from the policy's cameras](img/policy_rollout.gif)

*What the policy saw in an episode it finished alone: the three 128 x 128 crops at real speed. The blue bar means the
policy is in control.*

**Take over.** As soon as the policy goes wrong, press RIGHT. The arms hold until they are still (SETTLE), then float,
and the window is in HUMAN with the message `takeover`. Correct or finish the task by hand. RIGHT hands control back:
PRIMING, then POLICY from wherever you left the arms. LEFT or MIDDLE ends the episode at any point, also during
SETTLE. A HUMAN start can hand over the same way, once the learner trains.

![SETTLE after a takeover](img/window_settle.jpg)

*SETTLE right after RIGHT: the message is already `takeover` and the arms hold for a moment before they float. The
operator's hand is on the arm.*

![Takeover and hand-back in the robot window](img/window_takeover.gif)

*Takeover and hand-back (8 s): POLICY, RIGHT, HUMAN with the message `takeover` while the operator corrects the arm,
RIGHT, and the policy finishes the task.*

![Takeover and hand-back from the policy's cameras](img/policy_takeover.gif)

*8 s of an episode with a correction, from the policy's cameras: blue (policy), green (human), blue again.*

Only successful episodes are learned from, and only their human parts: your demonstrations, kept replays, and the
corrections you make after a takeover. What the policy did itself is recorded but not trained on.

**Lines you will see.** The arms always end up in SETTLE and then HUMAN, like a takeover, when the policy cannot
continue. The message line says why:

| Message | Meaning |
|---|---|
| `takeover` | you pressed RIGHT |
| `inference late: no chunk 150 ms after the request` | the next chunk did not arrive in time: the request goes out one tick (50 ms) before the queue runs out, and the arms hold the last target for at most 2 more ticks (`prefetch_grace`). Look at GPU0 load and the tunnel |
| `chunk rejected: acceleration 1.30x the limit` or `chunk rejected: outside the joint limits` | a chunk failed the actor's checks |
| `first chunk rejected: no reply in 2 s` | the first request of an episode got no answer |

The actor window prints a line for every request slower than half a tick (25 ms):

```
[actor] slow inference 1200001: 110 ms (wire 110 ms, learner 106 ms )
[actor] reply 700036 dropped, it came after the takeover (wire 8 ms, learner 5 ms )
```

`wire` is the round trip measured on the robot computer, from sending the request to receiving the chunk, and `learner`
is the part of it the learner spent on the request; the rest is the tunnel. A request id is the episode number times
100000 plus the step, so `1200001` is the first request of episode 12. The first request of an episode has 2 s, so a
slow one there is harmless. A dropped reply belongs to a request that was in flight when you took over, and is harmless
too.

## 7. Faults

When a camera delivers no frame for 0.2 s, or the foot pedal disconnects, the window goes to FAULT. The episode in
progress (HUMAN, PRIMING, POLICY, SETTLE or REPLAY) is discarded, and the arms hold where they are; a move to the reset
pose that has already started finishes first. A finished episode that was waiting to be uploaded is kept.

![FAULT](img/window_fault.png)

*The text lines of the window in FAULT, after the `wrist_left` camera dropped out during a demonstration. The camera
views above them are blank while a camera is missing.*

The actor reopens a lost camera in the background, with its saved controls, and retries the pedal every half second.
Reconnect the cable; once everything is back the message reads
`The cameras and the pedal are back. LEFT: move to the reset pose.` Press LEFT (or 1) and the arms move to the reset
pose and the window returns to READY. The learner is not affected and keeps training.

## 8. Quitting and resuming

**Q** (from READY or IDLE) ends the session. Support the arms first: their motors turn off. The actor uploads the last
episode, the learner saves a checkpoint, prints `the robot quit: checkpoint saved, learner exits`, and exits.

**Ctrl-C** in the actor window stops only the actor, at any phase (the motors turn off here too, and an episode in
progress is lost). The learner saves a checkpoint, prints `robot disconnected`, and keeps training. Run the actor
command again in the same window (up arrow, Enter) and it reconnects to the same learner.

**Resume.** Everything about a run is in `runs/RUN/` on the learner side: the episodes (`episodes/*.hdf5` and the list
`episodes.jsonl`), the robot settings (`spec.json`), the normalization (`norm.json`) and the latest checkpoint
(`checkpoint.msgpack`, also written every 5 minutes while the policy is not running). Quit with Q first and wait until
the learner window prints that the checkpoint is saved. Then close the old tmux session (`tmux kill-session -t li_RUN`)
and launch with the same `RUN`:

```bash
bash scripts/launch.sh live_imitation block_release_06 block_release JOB
```

The learner reloads every episode and the normalization, prints `restored runs/RUN/checkpoint.msgpack` and `training`,
and the update count continues where it stopped. Until then (about a minute in our runs, mostly compilation) the
window says `learner: waiting for ...` with the run's full episode count, and RIGHT at READY answers as before the
first training:

![READY while a resumed run is loading](img/window_resume.png)

*The text lines of the window just after resuming a run with 34 episodes. A minute later the third line reads
`learner: training | episodes 34` and the policy can start.*

The actor numbers its episodes from 1 again; the learner's `episodes` count includes all of them. A run cannot change
its robot settings: with a different `policy.json` or camera list the learner refuses the robot (`robot settings differ
from this run`), and you start a new run instead.

## 9. The stock JAX learner

`learner/live_imitation_stock.py` is the same method in plain JAX, without the custom CUDA kernels. Everything above
applies unchanged; only the method name in the launch command differs:

```bash
bash scripts/launch.sh live_imitation_stock block_release_stock_01 block_release JOB
```

![A policy-only episode with the stock learner](img/window_stock_policy.gif)

*One whole policy episode of the stock run (8 s): READY with next start POLICY, PRIMING, POLICY stacks the block,
LEFT, STOPPED, MOVING. The updates keep rising while the policy runs, and the learner's episode count goes up once
the previous episode has been uploaded, after the policy stopped.*

In our runs on two A40s while serving the robot, the stock learner trained at about 2,300 samples/s against 6,800 to
7,700 for `live_imitation.py`, and its median inference round trip was 18.4 ms against 11.8 ms. The robot runs the same way;
the policy just gets fewer updates in the same time.

## 10. The other methods

Both run the same session as above, with a different method name in the launch command. They are built on the stock
JAX learner.

**Live imitation + critic** (`learner/idql.py`, after implicit diffusion Q-learning,
[IDQL](https://arxiv.org/abs/2304.10573), Hansen-Estruch et al., 2023). The learner also trains a
critic: 10 Q-functions with their own image encoder, trained by temporal-difference learning on every committed
episode, successes and failures, human and policy steps alike, with a reward of 1 at the end of a success. Once the
critic has trained (after 1,500 BC updates by default, `--critic-start`), each request samples 16 chunks from the
policy, smooths and limits them, and the critic ranks them by the smaller of two randomly chosen Q-functions; the
robot gets the best one that passes the acceleration check. In training, the critic's images get DrQ random shifts
([Kostrikov et al., 2021](https://arxiv.org/abs/2004.13649)), up to 4 pixels; `--no-critic-aug` turns them off.

```bash
bash scripts/launch.sh idql block_release_critic_01 block_release 12345678
```

**Live imitation + frozen residual** (`learner/residual.py`). This is live imitation until you press the X key twice at
READY. At the next block, BC stops for good: the policy is frozen, and every episode recorded so far becomes offline
data. The robot runs the frozen policy for 4 more committed episodes (`--warmup`). Then a small residual policy trains
on the second GPU by reinforcement learning ([TD3](https://arxiv.org/abs/1802.09477), Fujimoto et al., 2018) from the
success reward, with a critic on the wrist cameras. From then on the robot executes the frozen policy's target plus the
residual's correction at every tick. The correction is at most 0.1 standard deviations of each joint's motion and at
most 0.05 rad, none on the jaws, and the result goes through the same limits as any target; a residual that is late or
fails them leaves the frozen policy's target. The exploration noise is 0.2; set `--explore 0` for evaluation episodes.
As with the critic above, the critic's and residual's training images get DrQ random shifts (`--no-critic-aug` turns
them off).
`launch.sh` opens a second tunnel for this method, since the residual is requested at every tick and must not wait
behind chunk requests.

```bash
bash scripts/launch.sh residual block_release_residual_01 block_release 12345678
```

## 11. How the learner works

**The policy.** The observation is the three 128 x 128 camera crops, stacked into one image with 9 color channels, and
the 14 normalized joint positions. An image encoder (a ResNet-34 with group normalization) turns the image into 512
numbers. A denoising network (three residual MLP blocks of width 512) gets those, the joint positions, a noisy chunk and
the noise level, and predicts the noise. A chunk is the next 5 absolute joint-position targets, normalized. Training
adds noise to the chunks of the training data at one of 10 noise levels and minimizes the error of the predicted noise;
this error is the BC loss. The images get random brightness, contrast, saturation and hue changes in training. Both
networks train from scratch with Adam at a learning rate of 3e-4, and the robot gets the weights of the latest update
(no averaging). A chunk is sampled from noise in 10 denoising steps ([DDIM](https://arxiv.org/abs/2010.02502) with eta =
1, which adds fresh noise at every step).

**The training data.** Every human step of a committed successful episode is a training row: its images, its joint
positions, and its next 5 actions. Accepted replays count like demonstrations. Rows are drawn uniformly from all of
them, old and new. Where a human segment ends before 5 actions (at a hand-over to the policy, or at the end of the
episode), the rest of the chunk is left out of the loss.

**Timing.** The robot runs at 20 Hz and executes 4 targets of each chunk. It asks for the next chunk one tick before
the current one runs out, from the images and joint positions of that tick, so the first target of the new chunk is
for a tick that already has one. The learner drops it and sends the next 4. The learner samples 8 chunks at once,
smooths each one toward the last target sent (with the actor's `--smoothing`), clips it to the joint limits and to a
maximum step per tick, and sends the first one that passes the actor's acceleration check. The 4 executed targets
cover only a fifth of a second, so the smoothing removes tick-to-tick jitter but keeps the motion.

**Two GPUs.** A batch of 960 rows is split into 4 microbatches of 240: two on GPU0 and two on GPU1. Both GPUs keep the
weights and the optimizer state, add up the same gradients and apply the same update. GPU0 also answers the robot's
requests. During POLICY the requests come at a fixed rate, one every 4 ticks, so the learner knows when the next one
is due, and GPU0 does not start a microbatch while a request is in flight or about to arrive. GPU1 never waits for
the robot. [KERNELS.md](KERNELS.md) describes the custom kernels of `live_imitation.py` and how to port them.

## 12. More

[TIPS.md](../TIPS.md) has the practical advice from our sessions: when to start the policy, how to pick the
demonstrations that set the normalization, lighting, and what to do when the motion is shaky.
