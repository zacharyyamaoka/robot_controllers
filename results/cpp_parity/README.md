# C++ twins: speed against the Python laws

`speed.json` times JointTrajectoryController and BranchingJointTrajectoryController against their C++ twins
(JointTrajectoryControllerCpp, BranchingJointTrajectoryControllerCpp, called through ctypes) on the same seeded
run: 20,000 jittered ticks, and every 100 ticks a `predicted_state` 0.5 s ahead followed by a `submit` (or a
`splice`) of a sway that starts exactly there. Each call is timed alone with `perf_counter_ns`; 5 repeats on fresh
controllers; the best repeat (lowest median tick) is reported, with the spread of medians over the repeats and
`uptime` before and after. The commands of every repeat, Python and C++, were identical bit for bit.

Measured 2026-12-02 on branch cpp/jtc-v2 (e4c6de8), load average 44 to 58 on 24 threads, so the absolute
numbers are inflated and the repeat-to-repeat spread is up to about 40 %; read the ratios, not the nanoseconds.

| controller | call | Python median / p99 ns | C++ median / p99 ns | Python / C++ |
|---|---|---|---|---|
| JointTrajectoryController | tick | 25,779 / 98,239 | 23,785 / 58,616 | 1.1 |
| JointTrajectoryController | predicted_state | 28,299 / 60,345 | 14,382 / 106,544 | 2.0 |
| JointTrajectoryController | submit | 60,516 / 104,618 | 62,644 / 276,750 | 1.0 |
| BranchingJointTrajectoryController | tick | 27,032 / 101,836 | 26,430 / 80,967 | 1.0 |
| BranchingJointTrajectoryController | predicted_state | 20,064 / 64,688 | 28,905 / 42,745 | 0.7 |
| BranchingJointTrajectoryController | splice | 55,205 / 82,333 | 72,854 / 537,848 | 0.8 |

One-off cost: first use compiles the library into an empty cache in 2.1 s (JTC) and 4.1 s (branching); a warm
cache loads in about 1 to 2 ms.

What it means: through ctypes, with robot_msgs messages on both sides of the call, the twins are the same speed
as the Python laws, not faster. A profile of the C++ twin's 20,000 ticks puts about two thirds of each tick in
building the returned ServoCommand (robot_msgs `__post_init__`, frozen arrays), which the Python law pays too;
the law itself is a small share. A speed-up has to come from the boundary (fewer message objects per tick, or a
whole loop in C++), not from the law.

Re-run (writes this folder's speed.json and prints the table):

```
ROBOT_CONTROLLERS_CACHE=/archive/datasets/pick_bt/cpp_switch/controllers/cache PYTHONPATH=/home/bam/robot_controllers_wt_cpp_jtc/src:/home/bam/robot_msgs_wt_language/src /home/bam/bam_ws/src/core/robot_controllers/.venv/bin/python /home/bam/robot_controllers_wt_cpp_jtc/results/cpp_parity/speed.py /home/bam/robot_controllers_wt_cpp_jtc/results/cpp_parity/speed.json
```
