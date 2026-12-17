# Smart Waste Sorter — Robot Architecture & Integration Plan

> **Project status:** Architecture and research plan  
> **Robot platform:** Tracked differential-drive mobile robot  
> **AI deployment:** Hybrid (onboard safety/control + external AI workstation)  
> **Primary AI components:** YOLO waste perception + NVIDIA Alpamayo 2 Edge for Robotics navigation research  
> **Last updated:** 2026-12-17

## 1. Project objective

Build an autonomous tracked robot that can:

1. Observe an environment using cameras and range sensors.
2. Detect and classify rubbish (initial target classes: plastic, organic, and other).
3. Estimate the position of a selected waste item.
4. Navigate safely to a reachable target.
5. Collect the item using a suitable gripper, scoop, or robotic arm.
6. Deposit it into the correct storage compartment.
7. Continue searching while monitoring battery, system health, and safety.

The system will be modular. No single AI model is responsible for perception, navigation, manipulation, and safety.

## 2. Important model distinction

The selected model is **NVIDIA Alpamayo 2 Edge for Robotics**:

- Hugging Face: https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics
- Source repository: https://github.com/NVlabs/alpamayo2-edge-robotics

Do not confuse it with the vehicle-oriented **Alpamayo 2 Edge** repository/model:

- https://github.com/NVlabs/alpamayo2-edge
- https://huggingface.co/nvidia/Alpamayo2-Edge

For this project, use the Robotics model as the research candidate. Its released checkpoint predicts eight body-frame waypoints (x, y, yaw) from camera history and a goal. It also supports text-based visual question answering. The model is a pretrained starting point; adapting it to our tracked robot's cameras, dynamics, odometry, and outdoor collection tasks will require testing and likely embodiment-specific fine-tuning.

**Critical limitation:** Alpamayo's waypoint predictions are not motor commands. They must pass through coordinate transforms, a motion planner/controller, and an independent safety supervisor before any actuator is allowed to move.

## 3. Reference images and visual material

The earlier chat included visual search previews for tracked robots, Jetson hardware, cameras, and workstation GPUs. Those previews are not available here as durable source-image files or verified direct image URLs, so this document does not pretend to embed copies of them.

The following official NVIDIA repository image is a reusable reference image (it shows a Unitree humanoid demonstration, not our proposed tracked robot):

![NVIDIA Alpamayo 2 Edge Robotics zero-shot navigation demonstration](https://raw.githubusercontent.com/NVlabs/alpamayo2-edge-robotics/main/fig/g1_zero_shot.webp)

Source and caption: https://github.com/NVlabs/alpamayo2-edge-robotics

Our architecture diagrams below are written in Mermaid so they remain editable in this Markdown file and render on GitHub.

## 4. Proposed physical robot

### 4.1 Mobility and chassis

Use a two-track differential-drive base:

- Independent left and right geared drive motors.
- Motor drivers sized for motor stall current and supply voltage.
- Track encoders for wheel/track odometry.
- IMU for angular velocity and acceleration.
- Onboard motor controller with watchdog and emergency-stop input.
- Battery management, fusing, isolation, and accessible power disconnect.

The controller converts a requested linear velocity (v) and angular velocity (w) into left/right track commands. Track slip is expected on loose soil and debris, so encoder odometry must be fused with IMU and, where practical, visual or LiDAR localization.

### 4.2 Sensors

Recommended sensor set:

- Forward-facing RGB or RGB-D camera for waste perception.
- Optional wide-angle camera for situational awareness.
- Depth camera or 2D/3D LiDAR for obstacle distance and local mapping.
- IMU and track encoders for odometry.
- Bumper/contact switches as a last-resort physical safeguard.
- Battery voltage/current and temperature monitoring.

Camera mounting, field of view, frame rate, lighting, weather protection, and vibration isolation must be tested on the actual chassis.

### 4.3 Collection hardware

The collection mechanism is a separate subsystem. Candidate designs include a front scoop, a simple gripper, or a multi-joint arm with a gripper. Select the mechanism only after measuring target size, mass, reach, ground clearance, and the types of waste we intend to collect.

The first prototype should prioritize a simple, reliable pickup mechanism over a complex arm. Manipulation needs its own perception, reachability checks, actuator limits, and safety interlocks.

## 5. System architecture

### 5.1 High-level data flow

```mermaid
flowchart TD
    S[RGB / RGB-D camera, LiDAR, IMU, encoders] --> P[Perception pipeline]
    P --> Y[YOLO waste detector]
    P --> D[Depth and 3D target estimator]
    P --> A[Alpamayo 2 Edge for Robotics]
    Y --> T[Target selector]
    D --> T
    A --> W[Waypoint processor]
    T --> G[Navigation goal manager]
    W --> G
    G --> N[ROS 2 Nav2 / local motion controller]
    N --> Q[Independent safety supervisor]
    Q --> M[Tracked base motor controller]
    T --> C[Collection task planner]
    C --> Q2[Manipulation safety supervisor]
    Q2 --> R[Arm / gripper / scoop controller]
    M --> F[Robot state, odometry and sensor feedback]
    R --> F
    F --> P
```

### 5.2 Responsibilities

| Component | Responsibility | Deployment |
|---|---|---|
| YOLO | Detect and classify waste; return boxes, labels, confidence | Onboard if performance permits, otherwise external during development |
| Depth/3D estimator | Convert image detections into 3D target estimates | Prefer onboard |
| Alpamayo Robotics | Interpret visual history and predict navigation waypoints | External AI workstation initially |
| Target selector | Choose a safe, reachable, useful target | Onboard ROS 2 computer |
| ROS 2 Nav2 | Map, localize, plan paths, and control base motion | Onboard |
| Safety supervisor | Enforce speed, stopping, obstacle, timeout, and command limits | Onboard, independent of remote AI |
| Motor controller | Execute left/right track commands | Microcontroller / motor-control hardware |
| Collection planner | Sequence approach, pickup, verification, and deposit | Onboard ROS 2 computer |
| Arm/gripper controller | Low-level actuator control and limits | Dedicated controller / onboard |
| External workstation | Run heavy inference, training, logging, and experiments | Offboard, connected over local network |

### 5.3 Hybrid deployment

```mermaid
flowchart LR
    subgraph ROBOT[Tracked robot — onboard]
      CAM[Cameras and sensors]
      ROS[ROS 2 nodes]
      NAV[Nav2 and localization]
      SAFE[Safety supervisor]
      MCU[Motor / arm controllers]
      CAM --> ROS --> NAV --> SAFE --> MCU
    end
    subgraph WORKSTATION[External AI workstation]
      YOLO[YOLO inference / training]
      ALP[Alpamayo inference]
      LOG[Dataset, logs and evaluation]
    end
    CAM <-->|Selected frames / sensor summaries| YOLO
    CAM <-->|Frame history + goal + odometry| ALP
    YOLO -->|Detections and target estimates| ROS
    ALP -->|Candidate body-frame waypoints| ROS
    ROS -->|Health and telemetry| LOG
```

The workstation should connect over a local Wi-Fi or Ethernet network. Internet access is not required for local inference after models and dependencies have been downloaded. Network loss must never disable emergency stopping or low-level control.

**Fallback policy:** If the external workstation disconnects, the robot must stop or switch to a separately validated onboard navigation fallback. It must not continue following stale waypoints.

## 6. AI integration details

### 6.1 YOLO waste perception

Our existing waste-detection work remains the source of object detections. Initial categories:

- Plastic
- Organic
- Other

The dataset's actual class names and annotations must be checked before training. Do not assume the Roboflow dataset's labels match these three classes; map or merge classes deliberately and document the mapping.

YOLO output should include:

- Class ID and class name.
- Confidence score.
- Bounding-box coordinates.
- Image timestamp and camera frame ID.

A detection alone is not enough to pick an object. Combine it with depth, geometric checks, and a reachability test.

### 6.2 Alpamayo Robotics navigation

Inputs to the model include camera-frame history and a goal (natural-language instruction or position ahead, depending on the supported embodiment/API). For the off-road embodiment, odometry is required. Its output is a sequence of eight (x, y, yaw) waypoints in the robot body frame.

Integration adapter responsibilities:

1. Collect synchronized camera frames and odometry history.
2. Transform and validate timestamps and coordinate conventions.
3. Supply the goal and correct embodiment configuration.
4. Call Alpamayo on the external workstation.
5. Validate waypoint count, finite values, frame, orientation, and plausible displacement.
6. Transform valid waypoints into the ROS navigation frame.
7. Send a candidate path/goal to the onboard navigation stack.
8. Discard expired, malformed, or unsafe predictions.

Alpamayo should be treated as a high-level waypoint proposer, not a certified collision-avoidance system. Nav2's costmaps, local controller, obstacle sensors, speed limits, and emergency stop remain authoritative.

### 6.3 Target-to-pickup sequence

1. YOLO detects a candidate item.
2. Depth/3D estimation locates it relative to the camera.
3. Transform the target into the robot base frame.
4. Check confidence, distance, size, reachability, and hazard rules.
5. Navigate to a safe pickup pose.
6. Stop the tracks and verify the robot is stationary.
7. Execute the pickup using a separate manipulation controller.
8. Verify collection (gripper feedback, load sensor, or post-pickup camera check).
9. Deposit into the appropriate bin.
10. Resume search.

## 7. ROS 2 software architecture

Recommended ROS 2 packages/nodes (initial design):

| Package / node | Main role |
|---|---|
| `waste_perception` | Camera subscription and YOLO inference |
| `waste_targeting` | Detection-to-3D target conversion and target selection |
| `alpamayo_bridge` | External workstation request/response interface |
| `waypoint_adapter` | Body-frame waypoint validation and transformation |
| `tracked_base` | Differential track drive, encoders, and odometry |
| `robot_localization` | Fuse IMU and odometry |
| `nav2_bringup` | Mapping, localization, planning, and navigation |
| `safety_supervisor` | Collision stop, stale-command timeout, speed and actuator limits |
| `collection_system` | Pickup and bin-deposit task sequence |
| `robot_bringup` | Launch files, parameters, and system startup |

Suggested ROS interfaces (names are provisional):

- `/camera/image_raw`
- `/camera/depth/image_raw`
- `/scan`
- `/imu/data`
- `/wheel/odometry`
- `/waste/detections`
- `/waste/target_pose`
- `/alpamayo/candidate_waypoints`
- `/cmd_vel` (accepted only through the onboard safety/navigation chain)
- `/robot/safety_state`
- `/collection/task_state`

Use ROS message types and coordinate frames consistently. Define a TF tree (for example: `map -> odom -> base_link -> camera_link`) and document camera calibration.

## 8. Hardware and compute plan

### 8.1 Onboard computer

Evaluate an NVIDIA Jetson platform for onboard ROS 2, sensor processing, and possibly YOLO inference. Do not assume that every Jetson model can run the Alpamayo Robotics checkpoint. Verify supported architecture, CUDA/PyTorch versions, memory, and model performance before purchasing.

### 8.2 External workstation

Use an x86_64 Linux workstation with an NVIDIA GPU that supports BF16. The Alpamayo Robotics repository recommends at least 8 GB of GPU memory. Its published setup uses Python 3.12 and PyTorch 2.8.0. Budget approximately 5.3 GB for the model checkpoint, in addition to the software environment, datasets, and runtime memory.

The repository documents CPU inference, but estimates about 16 GB of system memory and predictions taking seconds. This is not appropriate for time-critical live navigation.

### 8.3 Current development laptop

The current development laptop was previously reported as an Intel Core i3 system with 2 GB DDR3 RAM and no CUDA GPU. It is not suitable for running Alpamayo inference or a full simulation stack. Use it for editing documentation, Git operations, lightweight code development, and remote access to a more capable Linux machine. Upgrade RAM before attempting heavier local development.

### 8.4 Hybrid network behavior

- Prefer wired Ethernet for workstation-to-robot communication during initial testing.
- Use a dedicated local network where possible.
- Timestamp messages and reject stale outputs.
- Add heartbeat and timeout monitoring.
- Keep emergency-stop and motor watchdog functions local.
- Log inference latency, network latency, dropped frames, and command age.

## 9. Simulation and operating system

Preferred initial development target: **Ubuntu 24.04 + ROS 2 Jazzy + modern Gazebo (Harmonic)**, subject to verifying the exact version matrix for every selected package.

Use Gazebo to model:

- Tracked chassis and differential drive.
- Motor/track dynamics and odometry.
- Camera and depth sensors.
- LiDAR and IMU.
- Obstacles and representative rubbish objects.
- Pickup mechanism after the base navigation works.

Nav2's Jazzy Gazebo setup guide provides a useful sequence for robot transforms, URDF/SDF, odometry, sensors, mapping, localization, footprint, and navigation plugins.

NVIDIA Isaac ROS is an optional acceleration layer, not a mandatory first dependency. Check its current supported ROS distribution, JetPack/CUDA, GPU, and host OS matrix before adding it. Do not assume every current Isaac ROS release is compatible with the initial Jazzy setup.

## 10. Repositories and dependency strategy

Keep our project repository as the integration and application layer. Do not copy entire upstream repositories into our source tree. Use Git submodules or separate sibling clones for source dependencies, and package managers for binary dependencies.

### Primary repositories

| Project | Upstream repository | How we will use it |
|---|---|---|
| Alpamayo 2 Edge for Robotics | https://github.com/NVlabs/alpamayo2-edge-robotics | Clone as a separate research dependency; integrate through a Python adapter |
| ROS 2 | https://github.com/ros2/ros2 | Install supported ROS 2 Jazzy packages; clone source only if needed |
| Navigation2 | https://github.com/ros-navigation/navigation2 | Use Nav2 for mapping, path planning, and navigation control |
| Gazebo Sim | https://github.com/gazebosim/gz-sim | Simulate the tracked robot and environment |
| Ultralytics | https://github.com/ultralytics/ultralytics | YOLO training and inference |
| NVIDIA Isaac ROS | https://github.com/NVIDIA-ISAAC-ROS | Optional GPU-accelerated ROS 2 packages after compatibility review |

### Clone commands (run from the Smart-Waste-Sorter repository root)

For a first local checkout of Alpamayo:

```powershell
mkdir third_party
git clone https://github.com/NVlabs/alpamayo2-edge-robotics.git third_party/alpamayo2-edge-robotics
```

For a reproducible dependency checkout, use a submodule instead of a normal clone:

```powershell
git submodule add https://github.com/NVlabs/alpamayo2-edge-robotics.git third_party/alpamayo2-edge-robotics
git submodule update --init --recursive
```

Choose one method; do not run both for the same path. Record the upstream commit SHA used in each test. Avoid committing model weight files or large datasets into Git; download model checkpoints into an ignored local directory.

For ROS 2, Nav2, Gazebo, and Isaac ROS, prefer the official Ubuntu binary/package installation instructions for the selected compatible release. These are large software stacks with platform-specific dependencies; they should not be blindly nested inside this Python project.

### Fork versus clone

- **Clone:** preferred for upstream dependencies we consume without modifying.
- **Fork:** use only if we need to maintain our own upstream changes or contribute patches. The fork should remain a separate GitHub repository.
- **Submodule:** records an exact upstream commit in our project and keeps upstream source separate.

The GitHub integration used for this update can write project files but does not expose a repository-fork operation. No upstream repository has been forked or cloned by this document update.

## 11. Licensing and intended use

Check each repository and model card before redistribution, fine-tuning, or deployment.

For Alpamayo 2 Edge for Robotics, the upstream repository states:

- Source code: Apache License 2.0.
- Model weights: NVIDIA License for non-commercial academic research use only.
- Sample data: CC BY-NC-SA 4.0 and additional source terms may apply.

The model weights' non-commercial academic research restriction is important. Do not assume the model can be used in a commercial waste-management product. Review the complete NVIDIA license and obtain appropriate permissions before commercial deployment.

YOLO, ROS 2, Nav2, Gazebo, Isaac ROS, datasets, and any pretrained weights each have their own license/terms. Maintain a third-party notices file as integrations are added.

## 12. Development roadmap and acceptance tests

### Phase 1 — Waste detection baseline

- [ ] Inspect dataset class names, annotations, license, and train/validation/test split.
- [ ] Train or fine-tune YOLO.
- [ ] Evaluate precision, recall, mAP, and per-class errors.
- [ ] Test on varied lighting, backgrounds, distances, and partially occluded waste.
- [ ] Save model version and evaluation results.

**Exit condition:** reproducible detections with documented performance on held-out test images.

### Phase 2 — Tracked robot simulation

- [ ] Create URDF/Xacro robot description.
- [ ] Model tracks or an appropriate differential-drive approximation.
- [ ] Add camera, depth sensor, LiDAR, IMU, and encoders.
- [ ] Publish odometry and TF transforms.
- [ ] Drive, turn, stop, and recover in simulation.
- [ ] Add obstacle and emergency-stop tests.

**Exit condition:** repeatable, safe simulated movement and valid localization data.

### Phase 3 — Alpamayo integration experiment

- [ ] Set up a compatible x86_64 Linux + NVIDIA GPU environment.
- [ ] Clone the official Robotics repository.
- [ ] Run the upstream example unchanged.
- [ ] Inspect the model API, embodiment settings, odometry input, and waypoint coordinate frame.
- [ ] Build a standalone adapter that returns validated candidate waypoints.
- [ ] Measure inference latency and failure cases.
- [ ] Test whether the off-road embodiment is suitable for our tracked base; fine-tune if needed.

**Exit condition:** valid waypoint predictions can be converted into safe simulated navigation goals.

### Phase 4 — ROS 2 integration

- [ ] Connect YOLO detections and depth-derived target poses.
- [ ] Connect Alpamayo waypoint proposals.
- [ ] Feed validated goals into Nav2.
- [ ] Enforce collision checking, command timeouts, and speed limits.
- [ ] Test workstation disconnect and stale prediction scenarios.

**Exit condition:** simulated robot navigates toward waste targets without bypassing safety controls.

### Phase 5 — Physical prototype

- [ ] Build chassis and track drivetrain.
- [ ] Install onboard computer and motor controller.
- [ ] Calibrate cameras, IMU, and encoders.
- [ ] Test low-speed teleoperation and emergency stop.
- [ ] Validate autonomous navigation in a controlled test area.

**Exit condition:** safe, repeatable low-speed navigation with a human supervisor.

### Phase 6 — Waste collection

- [ ] Select and install scoop/gripper/arm.
- [ ] Implement pickup pose estimation and reachability checks.
- [ ] Add actuator limits and manipulation interlocks.
- [ ] Verify pickup and deposit.
- [ ] Measure collection success rate and missed/incorrect classifications.

**Exit condition:** end-to-end collection works reliably in a controlled test area.

## 13. Safety requirements

- A physical emergency-stop circuit must remove drive actuation independently of AI software.
- The onboard safety supervisor must reject stale, malformed, or out-of-bounds commands.
- Never send Alpamayo waypoint values directly to motor drivers.
- Keep speed and acceleration low during initial tests.
- Stop on lost localization, critical sensor failure, communication timeout, or unsafe obstacle proximity.
- Prevent the arm/gripper from moving unless the base is in a safe state.
- Add a manual override and supervised testing procedure.
- Do not test near traffic, people, animals, steep slopes, or hazardous waste until the platform is validated for those conditions.

## 14. Initial implementation decision

Start with the existing YOLO waste detector and a simulated tracked base. In parallel, clone the Alpamayo Robotics repository into a separate dependency location and run its upstream inference example on suitable NVIDIA hardware. Only after the model's off-road inputs and waypoint outputs are understood should we connect it to ROS 2 and Nav2.

The first milestone is **not** a fully autonomous physical robot. It is a simulated tracked robot that detects a waste target, proposes a route, follows safe navigation commands, and stops correctly when safety conditions are violated.

## 15. Official references

1. Alpamayo 2 Edge for Robotics repository: https://github.com/NVlabs/alpamayo2-edge-robotics
2. Alpamayo 2 Edge for Robotics model card: https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics
3. NVIDIA Isaac ROS: https://github.com/NVIDIA-ISAAC-ROS
4. ROS 2: https://github.com/ros2
5. Navigation2: https://github.com/ros-navigation/navigation2
6. Nav2 Jazzy Gazebo setup guide: https://docs.nav2.org/jazzy/configuration_and_development/first_time_robot_setup_guide/gazebo.html
7. Ultralytics: https://github.com/ultralytics/ultralytics
8. Gazebo Sim: https://github.com/gazebosim/gz-sim

---

**Document maintenance:** Update this file when model versions, hardware choices, ROS distributions, repository commits, licenses, or test results change. Keep secrets, access tokens, and private dataset credentials out of this document.
