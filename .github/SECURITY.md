# Security and robot safety

## Reporting a vulnerability

Please do not report security vulnerabilities in public issues, pull requests or discussions.

Report them privately through GitHub's private vulnerability reporting for this repository
(**Security** tab → **Report a vulnerability**). Include:

- the affected component (file, command or service) and the commit or release;
- how to reproduce it, and what an attacker gains (code execution, data access, robot motion);
- whether a real robot or a station PC is exposed.

We acknowledge a report, keep you informed while we work on a fix and credit you when the fix is
published, unless you ask us not to. Reports that can make a real robot move unexpectedly are
handled first.

Supported versions: only the latest commit of the default branch receives security fixes.

## Safety boundaries for real robots

This software can command physical robot arms. Software checks reduce risk; they do not make a
robot safe. Whoever operates a station is responsible for its physical safety.

The PiPER station is built around these boundaries. Do not remove or bypass them:

1. **One owner for the CAN interfaces.** Only the station's ROS 2 node
   (`src/r2s2r/hardware/piper/ros2/`) writes to the arms during normal operation. The node and
   the direct drivers (`src/r2s2r/hardware/piper/direct/`) take the same lock file
   (`src/r2s2r/hardware/piper/_can_lock.py`), so two programs never drive the same arms at once.
2. **Hardware writes are off by default.** The node starts disconnected and in simulation. Real
   writes need `--backend socketcan --allow-hardware-connection` and the write switches
   (`hardware_follow_enabled`, `hardware_hold_enabled`, `hardware_home_enabled`) in the
   station's own, untracked `four_arm.local.yaml`.
3. **Policy and code-policy commands go through the station node.** They are bounded, rate- and
   speed-limited, and rejected when older than the configured source age (50 ms by default;
   judged on the monotonic clock for senders on the station PC that stamp it, such as
   `client.py` and the code-policy bridge). The code-policy bridge refuses any motion request
   unless the station node alone reads the command topics (`UnprotectedHardwareError`).
4. **Stop is always available.** STOP & HOLD (the `stop` / `stop_motion` services) revokes
   following and holds the followers at their measured pose. It is a software stop: keep a
   physical way to cut the arms' power within the operator's reach, and test it before each
   session.
5. **No automatic enable, reset or emergency-stop frames.** The drivers never enable, disable or
   reset motors on their own; an operator does that deliberately.
6. **Station identity stays off git.** CAN adapter and camera serial numbers live in the
   station's untracked `*.local.yaml` files; the tracked files hold placeholders only.

Keep joint limits, speed and tracking-error limits, the disconnect watchdog, the e-stop
and re-enable checks active. Station software cannot prevent arm-to-arm collisions or
collisions with the workcell. Clear the workspace of bystanders and unrelated objects.
An operator must supervise every run with a hand on the e-stop.

Test each new policy in simulation or replay first. On the station, progress from
**shadow (compute only) → low-speed supervised → normal operation**.
Keep the station's ROS 2 graph, console and policy server on trusted networks.
