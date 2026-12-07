# Tips

This page collects practical advice from our sessions. The pedals (LEFT, MIDDLE, RIGHT) and the phases of the robot
window (READY, HUMAN, POLICY, OFFER, ...) are explained in [docs/TUTORIAL.md](docs/TUTORIAL.md).

**Be a good demonstrator, because it decides the wall-clock time.** A practiced demonstrator gives demonstrations
that are faster and more consistent, so each one takes less time to collect and the policy needs fewer of them.
Practice the task by hand before the session starts. You can also practice with live imitation itself, in a run you
throw away, so that you know how corrections feel before the run that counts. Make the first few demonstrations the
most diverse and representative ones, since they set the normalization (see automatic normalization below) and shape
what the policy learns first.

**Set up a reset protocol that takes seconds.** Every episode ends with a reset, and over a session the resets add up
to a large share of the wall-clock time. Plan how you will put the scene back before you start. For wine pouring, we
used a funnel to pour the wine from the glass back into the bottle quickly. For match striking, we bought spare
striking paper and replaced the strip on the matchbox every few episodes, so a worn strip never caused a failure.

**Use replays when you teach by hand.** When you teach by guiding the arms by hand (kinesthetic teaching), your hands
are in the camera views in every demonstration, but they are not there when the policy runs. After every successful
human demonstration, the robot therefore offers to replay it hands-free (OFFER). Put the scene back to match the
overlay and accept. The replay repeats the same motion without hands in view, recorded with the robot's own commands.
Training on demonstrations both with and without hands makes the policy do better at test time. Reject replays that
miss.

**You can also teach without your hands in view.** Nothing in the learner depends on kinesthetic teaching, because
human rows store the next measured joint positions, whatever moved the arms. If you adapt a teleoperation device
(leader arms or a spacemouse) into `hardware/`, your hands are not in view and you can skip the replay offers (RIGHT at
OFFER). For kinesthetic teaching on ALOHA-style arms, see also [FlashAloha](https://github.com/JohnYao93/flash-aloha).

**Check a replay first, because position control undershoots.** A replay and the policy both send position targets,
and under load or contact the arm stops short of a target that it reached when you guided it by hand. Before you try
to learn a task, check that a hands-free replay of a demonstration still does the task. If it does not, the policy is
unlikely to learn it, since it sends the same kind of position targets and undershoots in the same way. Two things
help.
- Exaggerate the motion in the demonstrations. Push a bit further and press a bit harder than the task needs.
- Change the setup between collection and test so that the undershoot is absorbed. For match striking, we hold the
  match deeper in the gripper while collecting and extend it for policy rollouts. For wax sealing, we lengthen the
  stamper for rollouts.

**Vary the situations, but keep one consistent strategy.** Vary the situations the policy has to handle, such as
where the objects start, how they are turned and the edges of the workspace. Keep the strategy the same in all of
them, with the same order of steps, the same kind of grasp and the same way of approaching. A policy learns one way of
doing the task across many starting points much faster than several ways mixed together. The first demonstrations
matter most (see automatic normalization below).

**Start the policy late enough.** Keep starting episodes as HUMAN until the BC loss, shown in the status line of the
robot window, is under 1. Then switch the next start to POLICY (RIGHT at READY). The loss starts around 4 when
training begins, and in our runs it fell below 1 within a few minutes. A policy started earlier mostly wastes
episodes.

**Use one of the two intervention styles that work best.** In the first, you let the policy start and, when it goes
wrong, take over (RIGHT) and finish the task by hand. In the second, you start the episode as HUMAN, hand over to the
policy (RIGHT) partway, and take over again to finish it. Either way, the episode ends in a success with your
correction in it. You can also alternate several times within one episode (policy, human, policy, human, and so on).

**Keep the lighting good and constant.** Use bright, even and constant light, and avoid direct sun that changes
during the session. The cameras run on fixed exposure, gain and white balance (set in `setup_task.py cameras`), so the
images only stay the same if the light does.

**Get the automatic normalization right.** The policy's inputs and outputs are normalized with statistics from the
first `--autonorm` successful demonstrations (10 by default). This matters a lot.
- Ten demonstrations are safe. For the shortest wall-clock time you can use 7 or 8 if those demonstrations cover the
  task well. With fewer of them, inconsistent demonstrations make learning less stable.
- Every joint you will use should move in them. A joint that stays still is reported in the learner window
  (`autonorm: joint N moved little ...`, with joints numbered 0 to 13 and the first arm's joints first).
- Spikes in the BC loss usually mean that the normalization did not cover the data well.
- The normalization is fixed once it is computed. If a joint you need is listed, or the loss spikes, quit and start a
  new run with more or more varied demonstrations.
- The normalization demonstrations are a good place to practice one consistent strategy. Do the task the same way
  every time, and watch only the camera views in the robot window, since that is how the policy sees the task.
  Consistent demonstrations are one of the largest factors in how quickly the policy learns.

**Check that the policy's motion is smooth.** The policy's motion should look like the clip of a policy run in the
tutorial ([docs/img/policy_rollout.gif](docs/img/policy_rollout.gif)). It should be smooth, with no visible vibration
and no jerk where one chunk hands over to the next. If the arms shake or jerk during policy runs, the run is not a
valid reproduction. Normalize from more demonstrations (`--autonorm`), or smooth the chunks more with the actor's
`--smoothing` and `--goal-time` options ([docs/TUTORIAL.md](docs/TUTORIAL.md), section 3).

**Reach out if you get stuck.** If something does not work, or you are not sure whether your run matches ours, please
open a [GitHub issue](https://github.com/Aneeshers/live-imitation/issues) or email me (Aneesh) at
[aneeshm@stanford.edu](mailto:aneeshm@stanford.edu). I would love to help you reproduce live imitation on your
robot!
