#!/usr/bin/env bash
# Start a run in tmux session li_RUN: learner, ssh tunnel (slurm only) and the robot actor.
#   bash scripts/launch.sh METHOD RUN TASK [JOB]
#     METHOD  live_imitation | live_imitation_stock | idql | residual   (learner/METHOD.py)
#     TASK    configs/tasks/TASK.json
#     JOB     a running slurm job on a GPU node: the learner runs there (srun --overlap) behind an ssh tunnel.
#             Without JOB the learner runs on this computer.
# Extra arguments: LEARNER_ARGS="--autonorm 8" ACTOR_ARGS="--smoothing c1 --goal-time 3" bash scripts/launch.sh ...
# The same RUN again resumes it (episodes, normalization and the last checkpoint are in RUNS/RUN).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster.env
method=$1 run=$2 task=$3 job=${4:-}
[[ -f learner/$method.py && -f configs/tasks/$task.json ]]
mkdir -p runs
tokenfile=$PWD/runs/.$run.token   # private to you: the learner refuses connections without it
(umask 077; [[ -f $tokenfile ]] || head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$tokenfile")
session=li_$run
! tmux has-session -t "$session" 2>/dev/null || { echo "tmux session $session exists: after Q, close it with tmux kill-session -t $session" >&2; exit 1; }
tmux new-session -d -s "$session" -n learner -c "$PWD"
if [[ -n $job ]]; then
    node=$(ssh "$LOGIN" squeue -h -j "$job" -o %N)
    [[ -n $node ]]
    # the token goes over stdin, never on a command line
    tmux send-keys -t "$session:learner" "ssh $LOGIN 'cd $REMOTE_DIR && srun --jobid=$job --overlap --nodes=1 --ntasks=1 bash scripts/learner.sh $method --run $RUNS/$run --port $PORT ${LEARNER_ARGS:-}' < $tokenfile" Enter
    tmux new-window -t "$session" -n tunnel -c "$PWD"
    tmux send-keys -t "$session:tunnel" "ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:$PORT:127.0.0.1:$PORT $node" Enter
    if [[ $method == residual ]]; then
        # per-tick residuals through their own ssh connection: sharing one with chunk requests delays them ~40 ms
        tmux split-window -t "$session:tunnel" -c "$PWD"
        tmux send-keys -t "$session:tunnel" "ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:$((PORT + 1)):127.0.0.1:$PORT $node" Enter
        ACTOR_ARGS="--residual-learner 127.0.0.1:$((PORT + 1)) ${ACTOR_ARGS:-}"
    fi
else
    tmux send-keys -t "$session:learner" "cd $PWD && bash scripts/learner.sh $method --run $RUNS/$run --port $PORT ${LEARNER_ARGS:-} < $tokenfile" Enter
fi
until tmux capture-pane -p -t "$session:learner" -S -200 | grep -q 'listening on'; do sleep 1; done
tmux new-window -t "$session" -n actor -c "$PWD"
tmux send-keys -t "$session:actor" "cd $PWD && LI_TOKEN=\$(cat $tokenfile) $ROBOT_PYTHON actor.py --task configs/tasks/$task.json --learner 127.0.0.1:$PORT ${ACTOR_ARGS:-}" Enter
echo "tmux attach -t $session"
