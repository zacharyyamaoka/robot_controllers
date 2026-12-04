// robot_controllers: the branching joint trajectory controller law in C++17, header-only (pick loop v1, contract
// C1; CONTRACT amendments 10 and 11).
//
// The same black box as controllers/branching_jtc.py:BranchingJointTrajectoryController, a second
// implementation: the JTC law (a clock that adds each tick's dt, the first tick after a load sampling t = 0, the
// end held at rest, the optional path tolerance that aborts and latches a hold) plus three things on the
// trajectory's own clock: splices (switch to a new trajectory when the clock crosses at_s), branches (at a
// decision point a guard decides whether to switch) and triggers (an event when the clock crosses at_s). A tick
// that crosses several fires them in time order (triggers, then branches, then the splice at one instant) and
// carries its overshoot into every switch. tests/test_cpp_parity_branching.py and the fuzz files hold it to the
// Python law bit for bit, after every call.
//
// What is the caller's: words and Python objects. The plan (triggers, branches and their nested plans) arrives
// as data through the staging calls and is checked and adopted by load / splice / arm; every name, trigger and
// branch is an integer reference the caller spells, and joint-name tuples are integer ids the caller interns. A
// guard is a callback the law asks with the branch's reference (`GuardFn`), and a trigger's payload is built by
// a callback as it fires (`TriggerFn`), so the caller runs Python objects in the order and as often as the
// Python law does. What the caller could not read of a plan member (an attribute that raised) is staged as a
// deferred error and raised where the Python law first reads it.
//
// Re-entrancy (a guard that calls load, splice, arm_branch or disarm on its own controller): as the Python law,
// the decision in progress goes on with the segment it began on (`slots_`: the one being decided and the one a
// load started meanwhile), no plan is freed while a tick runs (collection waits for its end), and a load inside
// a tick pauses it before the command so the caller can read the state for the joints now loaded.
//
// WHY header-only and allocation-free in tick(): the same contract as joint_trajectory_controller.hpp. Plans are
// allocated when they are staged (load, splice, arm_branch, never by the tick's own code), the pending-branch
// lists are reserved to the largest list a tick can switch to, and the event queues are reserved, at every
// load, splice, arm and drain, for every event the plans held can still fire.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "robot_controllers/joint_trajectory_controller.hpp"
#include "robot_controllers/sampling.hpp"
#include "robot_controllers/switching.hpp"

namespace robot_controllers {

// Asks the caller's guard of the branch referenced `branch`: 1 switch, 0 not, < 0 the guard raised (the tick
// stops there, as the Python law's does, and the caller re-raises).
using GuardFn = int (*)(void* context, long long branch);

// Asks the caller for the payload of the trigger referenced `trigger` as it fires `late_s` late (Python:
// `{**trigger.payload, "late_s": late_s}`): writes the reference the event carries; < 0 it raised.
using TriggerFn = int (*)(void* context, long long trigger, double late_s, long long* payload);

enum class BranchingEventKind : int {
  kTrigger = 0,
  kBranchTaken = 1,
  kBranchDeclined = 2,
  kSplice = 3,
  kLoad = 4,
  kDone = 5,
};

// Why a load, splice or arm_branch was refused (nothing changed, except for kBadTriggers); kNone = accepted.
enum class PlanError : int {
  kNone = 0,
  kBadTrajectory = 1,  // a deferred error of the caller's (`bad_ref`): it re-raises it
  kOtherJoints = 2,    // a start on other joints than the state it joins
  kOffStart = 3,       // a start off the state it joins beyond the continuity tolerance
  kIdle = 4,           // no trajectory loaded
  kAborted = 5,        // splice after an abort
  kBadTime = 6,        // the caller could not read at_s as a float (it re-raises why)
  kPast = 7,           // splice at_s not finite, or before the clock
  kSettings = 8,       // the caller's per-joint settings do not fit the trajectory (it re-raises why)
  kNotPending = 9,     // arm_branch at a decision point already passed
  kBadPlan = 10,       // a staging index out of range (a caller bug)
  kBadTriggers = 11,   // load: a trigger's at_s could not be read (`bad_ref`); as Python's, the trajectory was
                       // loaded and the input counted before the segment was made, and nothing else changed
  kFault = 12,         // the Python law raises here (python_effects says what): nothing changed
  kTolerance = 13,     // a continuity tolerance numpy cannot compare with the joints (`check->joint`: 1 + the
                       // quantity, `check->names`: the joints' count): the caller raises numpy's own error
};

// A continuity tolerance as the caller's attribute holds it (Python reads it at every check): off (None), one
// value for every joint, or one per joint (numpy broadcasting: a count of 1 or of the joints, else it raises).
struct ContinuityTolerance {
  int mode = 1;  // 0 off, 1 one value, 2 per joint
  std::size_t count = 0;
  JointVector values{};
};

// A staged branch whose plan member could not be read: the caller's error, raised at the point of the Python
// law's _check_branches that reads it.
enum BranchError : int {
  kBranchFine = 0,
  kBranchBadAt = 1,      // its at_s (read first, to sample its owner)
  kBranchBadName = 2,    // its name (read once its trajectory is sampled, for the start check's words)
  kBranchBadNested = 3,  // its nested branches (read once its start is checked)
};

struct BranchingEvent {
  int kind = 0;    // BranchingEventKind
  int flags = 0;   // kTakenReason / kDroppedSplice
  int dropped_triggers = 0;  // list entries: the dropped triggers' names, then the dropped branches', then
  int dropped_branches = 0;  // the replaced splices'
  int replaced = 0;
  int pad = 0;
  long long name = 0;     // the caller's reference for the event's name
  long long segment = 0;  // the active segment's name after the event
  long long aux = 0;      // trigger: its payload; declined: the taken branch's name; taken: dropped splice
  long long list_begin = 0;
  double time_s = 0.0;
  double clock_s = 0.0;
  double late_s = 0.0;

  static constexpr int kTakenReason = 1;    // declined because `aux` (a name) was taken (else: guard false)
  static constexpr int kDroppedSplice = 2;  // taken, and the pending splice `aux` (a name) was dropped
};

struct PlanCheck {
  int error = 0;     // PlanError
  int quantity = 0;  // Quantity of a kOffStart
  int joint = -1;
  int pad = 0;
  long long branch = 0;  // the name reference of the branch at fault; 0 = the trajectory itself
  long long bad_ref = 0;
  long long names = 0;           // kOtherJoints: the candidate's joint names id
  long long expected_names = 0;  // ... and the one it had to join
  double error_value = 0.0;
  double tolerance = 0.0;
  double clock_s = 0.0;  // the active clock the call was checked against
};

struct BranchingReport {
  int loaded = 0;
  int status = 0;
  int active_input = -1;
  int hold = 0;
  int has_splice = 0;
  int pad = 0;
  long long active = 0;          // the active segment's name
  long long pending_splice = 0;  // its name
  long long pending_triggers = 0;
  long long pending_branches = 0;
  double time_s = 0.0;
  double clock_s = 0.0;
  double end_time = 0.0;
};

struct PlanNode;

struct TriggerDef {
  double at_s = 0.0;
  long long ref = 0;   // the trigger (its payload)
  long long name = 0;  // its name
};

struct BranchDef {
  double at_s = 0.0;
  long long ref = 0;   // the branch (its guard)
  long long name = 0;  // its name
  PlanNode* then = nullptr;   // its trajectory and plan
  PlanNode* owner = nullptr;  // the node holding this definition
  int error = kBranchFine;    // BranchError
  long long error_ref = 0;
};

// A trajectory with its plan: triggers and branches on its own clock (Python: a load's or a splice's arguments,
// or a Branch). A holder has no trajectory: it carries the one branch an arm_branch call checks.
struct PlanNode {
  Sampler sampler{};
  bool bad = false;
  bool holder = false;
  long long bad_ref = 0;
  long long names = 0;
  long long bad_triggers = 0;        // a trigger whose at_s could not be read: raised when a segment starts here
  std::vector<TriggerDef> triggers;  // sorted by at_s, stable (as _Segment sorts them)
  std::vector<BranchDef> branches;   // in the order given: the order the start checks run
  std::vector<const BranchDef*> sorted_branches;  // stable by at_s: a segment's pending order
  bool finished = false;
  mutable bool marked = false;
};

// The active segment (Python `_Segment`): its plan and the events still pending on its clock.
struct Segment {
  long long name = 0;
  double start_time = 0.0;                 // trajectory time of its first sample (Python `_Segment.start_time`)
  const PlanNode* node = nullptr;          // its triggers
  std::size_t trigger_cursor = 0;          // the first trigger not fired yet
  std::vector<const BranchDef*> branches;  // its pending branches, in at_s order
  double clock = 0.0;
  bool fresh = true;
  double processed_to = 0.0;
  bool done = false;
};

class BranchingJointTrajectoryController {
 public:
  static constexpr std::size_t kMaxJoints = kMaxTrajectoryJoints;
  // tick() return: the status (0 running, 1 done, 2 aborted) | these, or a negative code.
  static constexpr int kSwitched = 4;  // a segment started this tick
  static constexpr int kHold = 8;      // the command is the latched hold
  static constexpr int kIdle = 16;     // nothing loaded: only time_s moved
  static constexpr int kBacklog = 32;  // events are waiting to be drained
  static constexpr int kBadDt = -1;
  static constexpr int kGuardRaised = -2;       // a guard or a trigger's payload raised (the caller re-raises)
  static constexpr int kStateCheck = -3;        // the state could not be checked where the Python law checks it
  static constexpr int kStatePositions = -4;    // its positions could not be read where the Python law reads them
  static constexpr int kFaultRaised = -5;       // the Python law raises here (python_effects says what)
  static constexpr int kNeedState = -6;         // a load inside the tick: read the state again, then tick_finish
  static constexpr int kReentrantTick = -7;     // tick() called from inside its own tick (a guard): refused
  static constexpr int kPlanRaised = -8;        // a segment started on a plan member that raised (raised_ref())
  static constexpr int kHoldRaises = -9;        // aborted, and the hold could not be built of that state: raise

  explicit BranchingJointTrajectoryController(double continuity_tol_rad = 2e-3, double continuity_tol_rad_s = 2e-2) {
    set_tolerances(continuity_tol_rad, continuity_tol_rad_s);
    events_.reserve(1024);
    lists_.reserve(4096);
  }

  // The continuity tolerances the next check uses (Python reads its attributes at every check).
  void set_tolerances(double continuity_tol_rad, double continuity_tol_rad_s) {
    tolerances_[0] = ContinuityTolerance{};
    tolerances_[1] = ContinuityTolerance{};
    tolerances_[0].values[0] = continuity_tol_rad;
    tolerances_[1].values[0] = continuity_tol_rad_s;
  }

  // One of them as the attribute holds it (`quantity` 0 position, 1 velocity; `mode` as ContinuityTolerance;
  // `count` values, of which the first kMaxJoints are kept: a longer list never broadcasts to the joints).
  void set_tolerance(int quantity, int mode, std::size_t count, const double* values) {
    ContinuityTolerance& tolerance = tolerances_[quantity == 0 ? 0 : 1];
    tolerance = ContinuityTolerance{};
    tolerance.mode = mode;
    tolerance.count = count;
    for (std::size_t index = 0; values != nullptr && index < count && index < kMaxJoints; ++index) {
      tolerance.values[index] = values[index];
    }
  }

  // time_s as written; `mark` (nonzero) names a value the caller wrote that is not a float, which the events
  // carry until the next tick adds its dt (then it is a float, as Python's int + float).
  void set_time_s(double time_s, int mark = 0) {
    time_s_ = time_s;
    time_mark_ = mark;
  }
  int time_mark() const { return time_mark_; }
  void set_active_input(int active_input) { active_input_ = active_input; }
  // The status the caller wrote (the Python law's is a plain attribute its tick and splice compare).
  void set_status(Status status) { status_ = status; }
  // How many segments have started since construction (the caller counts active_input from it).
  long long starts() const { return starts_; }

  // --- staging a plan (never in a tick) -------------------------------------------------------------------

  void stage_clear() { staged_.clear(); }

  // A node for a trajectory (`view` null: the caller could not sample it, `bad_ref` says why). Returns its index.
  int stage_node(const TrajectoryView* view, const double* accelerations, long long tag, long long names,
                 long long bad_ref) {
    auto node = std::make_unique<PlanNode>();
    if (view == nullptr) {
      node->bad = true;
      node->bad_ref = bad_ref;
    } else {
      node->sampler = Sampler::of(*view, accelerations, tag);
    }
    node->names = names;
    staged_.push_back(std::move(node));
    return static_cast<int>(staged_.size()) - 1;
  }

  int stage_holder() {
    auto node = std::make_unique<PlanNode>();
    node->holder = true;
    staged_.push_back(std::move(node));
    return static_cast<int>(staged_.size()) - 1;
  }

  bool stage_trigger(int node, double at_s, long long ref, long long name) {
    if (!staged(node)) return false;
    staged_[static_cast<std::size_t>(node)]->triggers.push_back(TriggerDef{at_s, ref, name});
    return true;
  }

  // The node's triggers could not all be read: `error_ref` is raised when a segment starts on it.
  bool stage_bad_triggers(int node, long long error_ref) {
    if (!staged(node)) return false;
    staged_[static_cast<std::size_t>(node)]->bad_triggers = error_ref;
    return true;
  }

  bool stage_branch(int node, double at_s, long long ref, long long name, int then) {
    return stage_branch_checked(node, at_s, ref, name, then, kBranchFine, 0);
  }

  // A branch with a plan member that raised (`error`, a BranchError; `then` may be -1 for kBranchBadAt).
  bool stage_branch_checked(int node, double at_s, long long ref, long long name, int then, int error,
                            long long error_ref) {
    const bool needs_then = error != kBranchBadAt;
    if (!staged(node) || (needs_then && (!staged(then) || then == node))) return false;
    PlanNode* owner = staged_[static_cast<std::size_t>(node)].get();
    PlanNode* target = needs_then ? staged_[static_cast<std::size_t>(then)].get() : nullptr;
    owner->branches.push_back(BranchDef{at_s, ref, name, target, owner, error, error_ref});
    return true;
  }

  // --- inputs -----------------------------------------------------------------------------------------------

  // Hard replace: the staged node `root` runs from the next tick (its t = 0), dropping any pending splice and the
  // old segment's events. Accepted in any status. `path_tolerance_rad` / `max_effort_nm`: one per joint or null.
  // `settings_error`: the caller's per-joint settings did not fit; refused once the branches are checked, as the
  // Python law's _load raises after _check_branches.
  PlanError load(int root, long long name, const double* path_tolerance_rad, const double* max_effort_nm,
                 bool settings_error, PlanCheck* check) {
    begin_law_call();
    *check = PlanCheck{};
    if (!staged(root)) return refuse(PlanError::kBadPlan, check);
    finish_staging();
    const PlanNode& node = *staged_[static_cast<std::size_t>(root)];
    if (node.bad || node.holder) return refuse(PlanError::kBadPlan, check);
    // WHY a settings refusal: more joints than the law holds is the port's one declared difference, and the
    // caller raises it as a ValueError (the JTC twin's). No floor of one joint: Python runs zero joints.
    if (node.sampler.joints() > kMaxJoints) return refuse(PlanError::kSettings, check);
    if (!check_branches(node.sampler, node.names, node, check)) return refuse(static_cast<PlanError>(check->error), check);
    if (settings_error) return refuse(PlanError::kSettings, check);
    joints_ = node.sampler.joints();
    has_tolerance_ = path_tolerance_rad != nullptr;
    has_max_effort_ = max_effort_nm != nullptr;
    for (std::size_t joint = 0; joint < joints_; ++joint) {
      tolerance_[joint] = has_tolerance_ ? path_tolerance_rad[joint] : 0.0;
      max_effort_[joint] = has_max_effort_ ? max_effort_nm[joint] : 0.0;
      position_[joint] = velocity_[joint] = effort_[joint] = 0.0;
    }
    // WHY the rest too: a switch may join other joints later, and only a setting of one value can be in force
    // across joint sets (a per-joint tuple is refused for every other count), so that value covers them.
    for (std::size_t joint = joints_; joint < kMaxJoints && joints_ > 0; ++joint) {
      tolerance_[joint] = tolerance_[0];
      max_effort_[joint] = max_effort_[0];
    }
    active_names_ = node.names;
    adopt();
    ++loads_;
    if (!start_segment(node, name, 0.0, true)) {
      check->error = static_cast<int>(PlanError::kBadTriggers);
      check->bad_ref = node.bad_triggers;
      after_input();
      return PlanError::kBadTriggers;
    }
    has_splice_ = false;
    emit(BranchingEventKind::kLoad, name, 0.0);
    after_input();
    return PlanError::kNone;
  }

  // The checks a splice makes before its trajectory is read, in the Python law's order (idle, aborted, an at_s
  // that is not a float, in the past): the caller runs them before it reads the plan, as the Python does.
  PlanError splice_check(bool bad_time, double at_s, PlanCheck* check) const {
    begin_law_call();
    *check = PlanCheck{};
    check->clock_s = active().clock;
    PlanError error = PlanError::kNone;
    if (!loaded_) {
      error = PlanError::kIdle;
    } else if (status_ == Status::kAborted) {
      error = PlanError::kAborted;
    } else if (bad_time) {
      error = PlanError::kBadTime;
    } else if (!std::isfinite(at_s) || at_s < active().clock) {
      error = PlanError::kPast;
    }
    check->error = static_cast<int>(error);
    return error;
  }

  // Switch to the staged node `root` when the active clock crosses `at_s` (its t = 0 maps there); replaces a
  // pending splice. Refused, changing nothing, in the Python law's order of checks.
  PlanError splice(int root, bool bad_time, double at_s, long long name, PlanCheck* check) {
    begin_law_call();
    if (!staged(root)) {
      *check = PlanCheck{};
      return refuse(PlanError::kBadPlan, check);
    }
    finish_staging();
    const PlanError early = splice_check(bad_time, at_s, check);
    if (early != PlanError::kNone) return refuse(early, check);
    const PlanNode& node = *staged_[static_cast<std::size_t>(root)];
    if (node.holder) return refuse(PlanError::kBadPlan, check);
    if (node.bad) {
      check->bad_ref = node.bad_ref;
      return refuse(PlanError::kBadTrajectory, check);
    }
    JointVector position, velocity, effort;
    sample_held(active_, active_.start_time + at_s, position.data(), velocity.data(), effort.data());
    if (python_effects.fault != 0) return refuse(PlanError::kFault, check);
    if (!check_starts_at(node, active_names_, position.data(), velocity.data(), check) ||
        !check_branches(node.sampler, node.names, node, check)) {
      return refuse(static_cast<PlanError>(check->error), check);
    }
    std::vector<long long> replaced;
    if (has_splice_) {
      replaced = splice_replaced_;
      replaced.push_back(splice_name_);
    }
    adopt();
    has_splice_ = true;
    splice_node_ = &node;
    splice_at_ = at_s;
    splice_name_ = name;
    splice_replaced_ = std::move(replaced);
    after_input();
    return PlanError::kNone;
  }

  // arm_branch's checks before the branch is read beyond its at_s (idle, a decision point already passed).
  PlanError arm_check(double at_s, PlanCheck* check) const {
    begin_law_call();
    *check = PlanCheck{};
    check->clock_s = active().clock;
    PlanError error = PlanError::kNone;
    if (!loaded_) {
      error = PlanError::kIdle;
    } else if (!pending(at_s)) {
      error = PlanError::kNotPending;
    }
    check->error = static_cast<int>(error);
    return error;
  }

  // Attach the one branch of the staged holder `holder` to the active segment.
  PlanError arm(int holder, PlanCheck* check) {
    begin_law_call();
    *check = PlanCheck{};
    if (!staged(holder)) return refuse(PlanError::kBadPlan, check);
    finish_staging();
    check->clock_s = active().clock;
    const PlanNode& node = *staged_[static_cast<std::size_t>(holder)];
    if (!node.holder || node.branches.size() != 1) return refuse(PlanError::kBadPlan, check);
    if (!loaded_) return refuse(PlanError::kIdle, check);
    const BranchDef& branch = node.branches.front();
    if (branch.error != kBranchBadAt && !pending(branch.at_s)) return refuse(PlanError::kNotPending, check);
    if (!check_branches(active_, active_names_, node, check)) return refuse(static_cast<PlanError>(check->error), check);
    adopt();
    Segment& segment = active();
    segment.branches.reserve(segment.branches.size() + 1);
    // WHY at the upper bound: the Python law appends and stable-sorts by at_s, which puts it after every pending
    // branch at the same instant (arm order decides the first true guard).
    const auto at = std::upper_bound(segment.branches.begin(), segment.branches.end(), branch.at_s,
                                     [](double at_s, const BranchDef* pending_branch) { return at_s < pending_branch->at_s; });
    segment.branches.insert(at, &branch);
    after_input();
    return PlanError::kNone;
  }

  // The active segment's pending branches' names, in their order (the caller decides which `disarm` drops).
  std::size_t branch_names(long long* out, std::size_t capacity) const {
    if (!loaded_) return 0;
    std::size_t count = 0;
    for (const BranchDef* branch : active().branches) {
      if (count < capacity) out[count] = branch->name;
      ++count;
    }
    return count;
  }

  // Remove the pending branches whose `drop` flag is set; false when there was none.
  bool disarm(const unsigned char* drop, std::size_t count) {
    begin_law_call();
    if (!loaded_) return false;
    std::vector<const BranchDef*>& branches = active().branches;
    const std::size_t before = branches.size();
    std::size_t kept = 0;
    for (std::size_t index = 0; index < before; ++index) {
      if (index < count && drop[index]) continue;
      branches[kept++] = branches[index];
    }
    branches.resize(kept);
    return kept < before;
  }

  // --- prediction -------------------------------------------------------------------------------------------

  // What the active segment commands at `at_s` on its clock (at rest from its end on). False when idle.
  bool predicted_state(double at_s, double* position, double* velocity) const {
    begin_law_call();
    if (!loaded_) return false;
    JointVector effort;
    sample_held(active_, active_.start_time + at_s, position, velocity, effort.data());
    return true;
  }

  bool predicted_accel(double at_s, double* acceleration) const {
    begin_law_call();
    if (!loaded_) return false;
    // WHY the segment's start time, not the trajectory's: a load whose plan raised has loaded a trajectory while
    // the segment before it runs on, and Python's predicted_accel reads `segment.start_time`.
    acceleration_at(active_, active().start_time + at_s, acceleration);
    return true;
  }

  // --- the tick ---------------------------------------------------------------------------------------------

  // One control tick. `measured_positions` (one per joint, the trajectory's order) is read only when a path
  // tolerance is set. `guard` is asked for each branch decided this tick (null: every guard is false).
  int tick(const double* measured_positions, double dt, GuardFn guard, void* context) {
    return tick(measured_positions, kStateReadable, dt, guard, nullptr, context);
  }

  // The tick for a caller that reads the state in advance and may fail to (`state`: StateRead bits) and builds
  // trigger payloads as they fire (`trigger`, may be null: the event carries the trigger's own reference).
  int tick(const double* measured_positions, int state, double dt, GuardFn guard, TriggerFn trigger, void* context) {
    if (in_tick_) return kReentrantTick;
    begin_law_call();
    if (!valid_dt(dt)) return kBadDt;
    switched_ = false;
    paused_ = false;
    time_s_ += dt;
    time_mark_ = 0;
    if (!loaded_) return kIdle | backlog_flag();
    in_tick_ = true;
    const unsigned long long loads_before = loads_;
    const long long names_before = active_names_;
    bool inclusive;
    Segment& segment = active();
    if (segment.fresh) {
      segment.fresh = false;  // the first tick after a load samples t = 0 (TrajectoryClock)
      inclusive = true;
    } else {
      segment.clock += dt;
      inclusive = false;
    }
    if (status_ != Status::kAborted) {
      const int processed = process_events(inclusive, guard, trigger, context);
      if (processed < 0) return end_tick(processed);
    }
    if (loads_ != loads_before || active_names_ != names_before) {
      // WHY a pause: a guard loaded another trajectory, or a switch joined other joints (after a load whose plan
      // raised, the segment running on may still switch to the joints it was planned on), and the Python law
      // reads the state for the joints loaded now; the caller reads it again and calls tick_finish.
      paused_ = true;
      return end_tick(kNeedState);
    }
    return end_tick(finish(measured_positions, state));
  }

  // The rest of a tick that returned kNeedState: the command at the active segment's clock, and its done event.
  int tick_finish(const double* measured_positions, int state) {
    if (!paused_ || in_tick_) return kBadDt;
    begin_law_call();
    paused_ = false;
    in_tick_ = true;
    return end_tick(finish(measured_positions, state));
  }

  // The caller's reference of the plan member a kPlanRaised tick raised on.
  long long raised_ref() const { return raised_ref_; }

  // --- copies (copy.deepcopy and pickle of the adapter) -----------------------------------------------------------

  // The law's whole state as bytes: plan nodes by index, pointers as (node, branch) indices, samplers by tag (the
  // caller points them at its arrays again with rebind). Never inside a tick.
  std::vector<unsigned char> save() const {
    Writer out;
    std::vector<const PlanNode*> nodes;
    for (const auto& node : pool_) nodes.push_back(node.get());
    for (const auto& node : staged_) nodes.push_back(node.get());
    std::unordered_map<const PlanNode*, long long> index;
    for (std::size_t at = 0; at < nodes.size(); ++at) index[nodes[at]] = static_cast<long long>(at);
    const auto node_index = [&index](const PlanNode* node) -> long long {
      if (node == nullptr) return -1;
      const auto found = index.find(node);
      return found == index.end() ? -1 : found->second;
    };
    const auto branch_ref = [&](const BranchDef* branch, long long* node, long long* at) {
      *node = node_index(branch->owner);
      *at = static_cast<long long>(branch - branch->owner->branches.data());
    };
    out.put(kSaveMagic);
    out.put(static_cast<long long>(pool_.size()));
    out.put(static_cast<long long>(staged_.size()));
    for (const PlanNode* node : nodes) {
      out.put(node->sampler);
      out.put(node->bad);
      out.put(node->holder);
      out.put(node->bad_ref);
      out.put(node->names);
      out.put(node->bad_triggers);
      out.put(node->finished);
      out.list(node->triggers);
      out.put(static_cast<long long>(node->branches.size()));
      for (const BranchDef& branch : node->branches) {
        out.put(branch.at_s);
        out.put(branch.ref);
        out.put(branch.name);
        out.put(node_index(branch.then));
        out.put(branch.error);
        out.put(branch.error_ref);
      }
      out.put(static_cast<long long>(node->sorted_branches.size()));
      for (const BranchDef* branch : node->sorted_branches) out.put(static_cast<long long>(branch - node->branches.data()));
    }
    for (const Segment& segment : slots_) {
      out.put(segment.name);
      out.put(segment.start_time);
      out.put(node_index(segment.node));
      out.put(segment.trigger_cursor);
      out.put(static_cast<long long>(segment.branches.size()));
      for (const BranchDef* branch : segment.branches) {
        long long node = 0, at = 0;
        branch_ref(branch, &node, &at);
        out.put(node);
        out.put(at);
      }
      out.put(segment.clock);
      out.put(segment.fresh);
      out.put(segment.processed_to);
      out.put(segment.done);
    }
    out.put(tolerances_);
    out.put(active_);
    out.put(joints_);
    out.put(active_names_);
    out.put(status_);
    out.put(loaded_);
    out.put(has_tolerance_);
    out.put(has_max_effort_);
    out.put(hold_latched_);
    out.put(switched_);
    out.put(active_input_);
    out.put(starts_);
    out.put(time_mark_);
    out.put(worst_joint_);
    out.put(worst_error_);
    out.put(time_s_);
    out.put(tolerance_);
    out.put(max_effort_);
    out.put(position_);
    out.put(velocity_);
    out.put(effort_);
    out.put(hold_);
    out.put(active_slot_);
    out.put(paused_);
    out.put(loads_);
    out.put(raised_ref_);
    out.put(has_splice_);
    out.put(node_index(splice_node_));
    out.put(splice_at_);
    out.put(splice_name_);
    out.list(splice_replaced_);
    std::vector<BranchingEvent> waiting(events_.begin() + static_cast<std::ptrdiff_t>(event_head_), events_.end());
    out.list(waiting);
    out.list(lists_);
    out.put(kSaveMagic);
    return std::move(out.bytes);
  }

  // Replace the state with one save() wrote (in a library of the same build); false, changing nothing, when the
  // bytes are not one. Then rebind every trajectory the plans read.
  bool restore(const unsigned char* data, std::size_t size) {
    if (in_tick_) return false;
    Reader in{data, size};
    long long magic = 0, pool_count = 0, staged_count = 0;
    if (!in.get(&magic) || magic != kSaveMagic || !in.get(&pool_count) || !in.get(&staged_count)) return false;
    if (pool_count < 0 || staged_count < 0) return false;
    const std::size_t count = static_cast<std::size_t>(pool_count + staged_count);
    std::vector<std::unique_ptr<PlanNode>> nodes;
    std::vector<std::vector<long long>> thens(count), sorted(count);
    for (std::size_t at = 0; at < count; ++at) {
      auto node = std::make_unique<PlanNode>();
      long long branches = 0;
      if (!in.get(&node->sampler) || !in.get(&node->bad) || !in.get(&node->holder) || !in.get(&node->bad_ref) ||
          !in.get(&node->names) || !in.get(&node->bad_triggers) || !in.get(&node->finished) ||
          !in.list(&node->triggers) || !in.get(&branches) || branches < 0) {
        return false;
      }
      for (long long branch = 0; branch < branches; ++branch) {
        BranchDef def;
        long long then = -1;
        if (!in.get(&def.at_s) || !in.get(&def.ref) || !in.get(&def.name) || !in.get(&then) || !in.get(&def.error) ||
            !in.get(&def.error_ref)) {
          return false;
        }
        node->branches.push_back(def);
        thens[at].push_back(then);
      }
      long long order = 0;
      if (!in.get(&order) || order < 0) return false;
      for (long long entry = 0; entry < order; ++entry) {
        long long which = 0;
        if (!in.get(&which) || which < 0 || which >= branches) return false;
        sorted[at].push_back(which);
      }
      nodes.push_back(std::move(node));
    }
    const auto node_at = [&nodes](long long at) -> PlanNode* {
      return at < 0 || static_cast<std::size_t>(at) >= nodes.size() ? nullptr : nodes[static_cast<std::size_t>(at)].get();
    };
    for (std::size_t at = 0; at < count; ++at) {
      PlanNode& node = *nodes[at];
      for (std::size_t branch = 0; branch < node.branches.size(); ++branch) {
        node.branches[branch].owner = &node;
        node.branches[branch].then = node_at(thens[at][branch]);
      }
      for (long long which : sorted[at]) node.sorted_branches.push_back(&node.branches[static_cast<std::size_t>(which)]);
    }
    std::array<Segment, 2> slots{};
    for (Segment& segment : slots) {
      long long node = -1, branches = 0;
      if (!in.get(&segment.name) || !in.get(&segment.start_time) || !in.get(&node) || !in.get(&segment.trigger_cursor) ||
          !in.get(&branches) || branches < 0) {
        return false;
      }
      segment.node = node_at(node);
      for (long long entry = 0; entry < branches; ++entry) {
        long long owner = 0, which = 0;
        if (!in.get(&owner) || !in.get(&which)) return false;
        PlanNode* holder = node_at(owner);
        if (holder == nullptr || which < 0 || static_cast<std::size_t>(which) >= holder->branches.size()) return false;
        segment.branches.push_back(&holder->branches[static_cast<std::size_t>(which)]);
      }
      if (!in.get(&segment.clock) || !in.get(&segment.fresh) || !in.get(&segment.processed_to) || !in.get(&segment.done)) {
        return false;
      }
    }
    BranchingJointTrajectoryController copy;
    long long splice_node = -1;
    std::vector<BranchingEvent> events;
    const bool read = in.get(&copy.tolerances_) && in.get(&copy.active_) && in.get(&copy.joints_) &&
                      in.get(&copy.active_names_) && in.get(&copy.status_) && in.get(&copy.loaded_) &&
                      in.get(&copy.has_tolerance_) && in.get(&copy.has_max_effort_) && in.get(&copy.hold_latched_) &&
                      in.get(&copy.switched_) && in.get(&copy.active_input_) && in.get(&copy.starts_) &&
                      in.get(&copy.time_mark_) && in.get(&copy.worst_joint_) && in.get(&copy.worst_error_) &&
                      in.get(&copy.time_s_) && in.get(&copy.tolerance_) && in.get(&copy.max_effort_) &&
                      in.get(&copy.position_) && in.get(&copy.velocity_) && in.get(&copy.effort_) &&
                      in.get(&copy.hold_) && in.get(&copy.active_slot_) && in.get(&copy.paused_) &&
                      in.get(&copy.loads_) && in.get(&copy.raised_ref_) && in.get(&copy.has_splice_) &&
                      in.get(&splice_node) && in.get(&copy.splice_at_) && in.get(&copy.splice_name_) &&
                      in.list(&copy.splice_replaced_) && in.list(&events) && in.list(&copy.lists_);
    long long magic_end = 0;
    if (!read || !in.get(&magic_end) || magic_end != kSaveMagic || copy.active_slot_ < 0 || copy.active_slot_ > 1) {
      return false;
    }
    tolerances_ = copy.tolerances_;
    active_ = copy.active_;
    joints_ = copy.joints_;
    active_names_ = copy.active_names_;
    status_ = copy.status_;
    loaded_ = copy.loaded_;
    has_tolerance_ = copy.has_tolerance_;
    has_max_effort_ = copy.has_max_effort_;
    hold_latched_ = copy.hold_latched_;
    switched_ = copy.switched_;
    active_input_ = copy.active_input_;
    starts_ = copy.starts_;
    time_mark_ = copy.time_mark_;
    worst_joint_ = copy.worst_joint_;
    worst_error_ = copy.worst_error_;
    time_s_ = copy.time_s_;
    tolerance_ = copy.tolerance_;
    max_effort_ = copy.max_effort_;
    position_ = copy.position_;
    velocity_ = copy.velocity_;
    effort_ = copy.effort_;
    hold_ = copy.hold_;
    active_slot_ = copy.active_slot_;
    deciding_ = -1;
    in_tick_ = false;
    paused_ = copy.paused_;
    collect_pending_ = false;
    loads_ = copy.loads_;
    raised_ref_ = copy.raised_ref_;
    has_splice_ = copy.has_splice_;
    splice_node_ = node_at(splice_node);
    splice_at_ = copy.splice_at_;
    splice_name_ = copy.splice_name_;
    splice_replaced_ = std::move(copy.splice_replaced_);
    events_ = std::move(events);
    event_head_ = 0;
    lists_ = std::move(copy.lists_);
    slots_ = std::move(slots);
    pool_.clear();
    staged_.clear();
    for (std::size_t at = 0; at < count; ++at) {
      (at < static_cast<std::size_t>(pool_count) ? pool_ : staged_).push_back(std::move(nodes[at]));
    }
    // WHY the event list offsets move: only the waiting events were saved, and their lists start at 0.
    if (!events_.empty()) {
      const long long first = events_.front().list_begin;
      for (BranchingEvent& event : events_) event.list_begin -= first;
      lists_.erase(lists_.begin(), lists_.begin() + static_cast<std::ptrdiff_t>(std::min<long long>(first, static_cast<long long>(lists_.size()))));
    } else {
      lists_.clear();
    }
    reserve_for_ticks();
    return true;
  }

  // Point every sampler of trajectory `tag` (the active one, every plan's) at that trajectory's arrays.
  void rebind(long long tag, const double* times, const double* positions, const double* velocities,
              const double* accelerations, const double* effort) {
    auto point = [&](Sampler& sampler) {
      if (sampler.tag != tag) return;
      sampler.view.times = times;
      sampler.view.positions = positions;
      sampler.view.velocities = velocities;
      sampler.view.effort = effort;
      sampler.accelerations = accelerations;
    };
    point(active_);
    for (auto& node : pool_) point(node->sampler);
    for (auto& node : staged_) point(node->sampler);
  }

  // --- events and references ----------------------------------------------------------------------------------

  // How many events wait, and how many list entries (names) they carry: what drain_events needs room for.
  void backlog(std::size_t* events, std::size_t* entries) const {
    *events = events_.size() - event_head_;
    *entries = event_head_ < events_.size() ? lists_.size() - static_cast<std::size_t>(events_[event_head_].list_begin) : 0;
  }

  // Moves up to `capacity` events (oldest first) into `out` and their list entries into `out_list` (room for
  // `list_capacity`); each moved event's list_begin becomes its offset in `out_list`. Returns how many moved.
  std::size_t drain_events(BranchingEvent* out, std::size_t capacity, long long* out_list, std::size_t list_capacity) {
    std::size_t moved = 0;
    std::size_t listed = 0;
    while (moved < capacity && event_head_ < events_.size()) {
      const BranchingEvent& event = events_[event_head_];
      const std::size_t entries = static_cast<std::size_t>(event.dropped_triggers + event.dropped_branches + event.replaced);
      if (listed + entries > list_capacity) break;
      BranchingEvent copy = event;
      for (std::size_t entry = 0; entry < entries; ++entry) {
        out_list[listed + entry] = lists_[static_cast<std::size_t>(event.list_begin) + entry];
      }
      copy.list_begin = static_cast<long long>(listed);
      listed += entries;
      out[moved++] = copy;
      ++event_head_;
    }
    if (event_head_ == events_.size() && !in_tick_) {
      // Everything drained: the queues start over (their capacity stays reserved).
      events_.clear();
      lists_.clear();
      event_head_ = 0;
    }
    return moved;
  }

  std::size_t event_count() const { return events_.size() - event_head_; }

  // Every caller reference still held (names, triggers, branches, events), so the caller can forget the
  // others. Writes at most `capacity`; returns how many there are.
  std::size_t live_refs(long long* out, std::size_t capacity) const {
    std::size_t count = 0;
    auto add = [&](long long ref) {
      if (count < capacity) out[count] = ref;
      ++count;
    };
    add(raised_ref_);
    for (const Segment& segment : slots_) add(segment.name);
    if (has_splice_) {
      add(splice_name_);
      for (long long ref : splice_replaced_) add(ref);
    }
    for (const auto& node : pool_) add_node_refs(*node, add);
    for (const auto& node : staged_) add_node_refs(*node, add);
    for (std::size_t index = event_head_; index < events_.size(); ++index) {
      const BranchingEvent& event = events_[index];
      add(event.name);
      add(event.segment);
      add(event.aux);
      const int entries = event.dropped_triggers + event.dropped_branches + event.replaced;
      for (int entry = 0; entry < entries; ++entry) add(lists_[static_cast<std::size_t>(event.list_begin) + static_cast<std::size_t>(entry)]);
    }
    return count;
  }

  // The tags of every trajectory still read: the active one and every adopted or staged plan's.
  std::size_t live_tags(long long* out, std::size_t capacity) const {
    std::size_t count = 0;
    auto add = [&](long long tag) {
      if (count < capacity) out[count] = tag;
      ++count;
    };
    if (loaded_) add(active_.tag);
    for (const auto& node : pool_) {
      if (!node->bad && !node->holder) add(node->sampler.tag);
    }
    for (const auto& node : staged_) {
      if (!node->bad && !node->holder) add(node->sampler.tag);
    }
    return count;
  }

  void report(BranchingReport* out) const {
    const Segment& segment = active();
    BranchingReport report;
    report.loaded = loaded_ ? 1 : 0;
    report.status = static_cast<int>(status_);
    report.active_input = static_cast<int>(active_input_);
    report.hold = hold_latched_ ? 1 : 0;
    report.has_splice = has_splice_ ? 1 : 0;
    report.active = loaded_ ? segment.name : 0;
    report.pending_splice = has_splice_ ? splice_name_ : 0;
    report.pending_triggers =
        loaded_ ? static_cast<long long>(segment.node->triggers.size() - segment.trigger_cursor) : 0;
    report.pending_branches = loaded_ ? static_cast<long long>(segment.branches.size()) : 0;
    report.time_s = time_s_;
    report.clock_s = loaded_ ? segment.clock : 0.0;
    report.end_time = active_.end_time;
    *out = report;
  }

  // The command of the last tick, one value per joint in the trajectory's order.
  const double* position() const { return position_.data(); }
  const double* velocity() const { return velocity_.data(); }
  const double* feedforward_effort() const { return effort_.data(); }
  const double* max_effort() const { return has_max_effort_ ? max_effort_.data() : nullptr; }

  bool loaded() const { return loaded_; }
  Status status() const { return status_; }
  std::size_t joints() const { return joints_; }
  double time_s() const { return time_s_; }
  double clock_s() const { return loaded_ ? active().clock : 0.0; }
  double end_time() const { return active_.end_time; }
  int active_input() const { return static_cast<int>(active_input_); }
  long long active_tag() const { return active_.tag; }
  long long active_name() const { return loaded_ ? active().name : 0; }
  int worst_joint() const { return worst_joint_; }
  double worst_error() const { return worst_error_; }
  bool switched() const { return switched_; }
  bool hold_latched() const { return hold_latched_; }

 private:
  Segment& active() { return slots_[active_slot_]; }
  const Segment& active() const { return slots_[active_slot_]; }

  bool staged(int index) const { return index >= 0 && static_cast<std::size_t>(index) < staged_.size(); }

  bool pending(double at_s) const {
    const Segment& segment = active();
    return segment.fresh ? at_s >= segment.processed_to : at_s > segment.processed_to;
  }

  template <typename Add>
  static void add_node_refs(const PlanNode& node, Add& add) {
    add(node.bad_ref);
    add(node.bad_triggers);
    for (const TriggerDef& trigger : node.triggers) {
      add(trigger.ref);
      add(trigger.name);
    }
    for (const BranchDef& branch : node.branches) {
      add(branch.ref);
      add(branch.name);
      add(branch.error_ref);
    }
  }

  void finish_staging() {
    for (auto& node : staged_) {
      if (node->finished) continue;
      std::stable_sort(node->triggers.begin(), node->triggers.end(),
                       [](const TriggerDef& a, const TriggerDef& b) { return a.at_s < b.at_s; });
      node->sorted_branches.clear();
      for (const BranchDef& branch : node->branches) node->sorted_branches.push_back(&branch);
      std::stable_sort(node->sorted_branches.begin(), node->sorted_branches.end(),
                       [](const BranchDef* a, const BranchDef* b) { return a->at_s < b->at_s; });
      node->finished = true;
    }
  }

  PlanError refuse(PlanError error, PlanCheck* check) {
    check->error = static_cast<int>(error);
    staged_.clear();
    return error;
  }

  // The staged nodes become the controller's: the plans its segments, branches and splice refer to.
  void adopt() {
    for (auto& node : staged_) pool_.push_back(std::move(node));
    staged_.clear();
  }

  // After an accepted input: forget the plans nothing refers to and reserve for every tick to come, unless a tick
  // is running (a guard's call): then at the tick's end, so nothing the tick holds is freed under it.
  void after_input() {
    if (in_tick_) {
      collect_pending_ = true;
      reserve_events();  // the call itself may allocate; the tick's own code then does not
      return;
    }
    collect();
  }

  int end_tick(int code) {
    in_tick_ = false;
    for (Segment& segment : slots_) {
      if (&segment != &active()) segment.node = nullptr;  // the segment a guard's load left behind: done with
    }
    if (collect_pending_) {
      collect_pending_ = false;
      collect();
    }
    if (code < 0) return code;
    return code | backlog_flag();
  }

  // Forget the plans nothing refers to any more, and reserve the pending-branch lists for the largest list a
  // tick can switch to and the event queues for every event the plans held can fire, so no tick allocates.
  void collect() {
    for (const auto& node : pool_) node->marked = false;
    if (loaded_) {
      const Segment& segment = active();
      mark(segment.node);
      for (const BranchDef* branch : segment.branches) mark(branch->owner);
    }
    if (has_splice_) mark(splice_node_);
    pool_.erase(std::remove_if(pool_.begin(), pool_.end(), [](const std::unique_ptr<PlanNode>& node) { return !node->marked; }),
                pool_.end());
    reserve_for_ticks();
  }

  void reserve_for_ticks() {
    std::size_t largest = active().branches.size();
    for (const auto& node : pool_) largest = std::max(largest, node->sorted_branches.size());
    for (Segment& segment : slots_) segment.branches.reserve(largest);
    due_.reserve(largest);
    reserve_events();
  }

  // Room for every event and list entry the held plans can still produce in ticks: each plan node starts a
  // segment at most once (a branch is decided once, a splice taken once), firing each of its triggers once,
  // deciding each branch once, and ending once; a switch drops each pending name at most once.
  void reserve_events() {
    std::size_t events = 4;
    std::size_t entries = splice_replaced_.size() + 1;
    for (const auto& node : pool_) {
      events += node->triggers.size() + 2 * node->branches.size() + 2;
      entries += node->triggers.size() + node->branches.size();
    }
    grow(events_, events_.size() + events);
    grow(lists_, lists_.size() + entries);
  }

  template <typename T>
  static void grow(std::vector<T>& queue, std::size_t needed) {
    if (queue.capacity() < needed) queue.reserve(std::max(needed, 2 * queue.capacity()));
  }

  void mark(const PlanNode* root) {
    if (root == nullptr || root->marked) return;
    // WHY a stack and not recursion: a plan may nest decision points thousands deep (the Python law takes them).
    mark_stack_.clear();
    mark_stack_.push_back(root);
    root->marked = true;
    while (!mark_stack_.empty()) {
      const PlanNode* node = mark_stack_.back();
      mark_stack_.pop_back();
      for (const BranchDef& branch : node->branches) {
        if (branch.then != nullptr && !branch.then->marked) {
          branch.then->marked = true;
          mark_stack_.push_back(branch.then);
        }
      }
    }
  }

  // _check_starts_at: the candidate's first sample (TrajectorySampler.sample at its start, not held) against the
  // state it joins, on the same joints, within the continuity tolerances.
  bool check_starts_at(const PlanNode& candidate, long long expected_names, const double* expected_position,
                       const double* expected_velocity, PlanCheck* check) const {
    if (candidate.names != expected_names) {
      check->error = static_cast<int>(PlanError::kOtherJoints);
      check->names = candidate.names;
      check->expected_names = expected_names;
      return false;
    }
    const Sampler& sampler = candidate.sampler;
    JointVector position, velocity, effort;
    sampler.sample(sampler.start_time, position.data(), velocity.data(), effort.data());
    if (python_effects.fault != 0) {  // numpy raised sampling it (or an IndexError): nothing changes
      check->error = static_cast<int>(PlanError::kFault);
      return false;
    }
    const std::size_t joints = sampler.joints();
    std::array<JointVector, 2> limits;
    const double* tolerances[2] = {nullptr, nullptr};
    unsigned unbroadcastable = 0;
    for (int quantity = 0; quantity < 2; ++quantity) {
      const ContinuityTolerance& setting = tolerances_[quantity];
      if (setting.mode == 0) continue;
      if (setting.mode == 2 && setting.count != 1 && setting.count != joints) {
        unbroadcastable |= 1u << quantity;
        continue;
      }
      const bool one = setting.mode == 1 || setting.count == 1;
      for (std::size_t joint = 0; joint < joints; ++joint) limits[quantity][joint] = setting.values[one ? 0 : joint];
      tolerances[quantity] = limits[quantity].data();
    }
    const StartMismatch mismatch = start_mismatch(joints, position.data(), velocity.data(), expected_position,
                                                  expected_velocity, tolerances[0], tolerances[1], unbroadcastable);
    if (python_effects.fault != 0) {
      check->error = static_cast<int>(PlanError::kFault);
      return false;
    }
    if (mismatch.unbroadcastable != 0) {
      check->error = static_cast<int>(PlanError::kTolerance);
      check->joint = mismatch.unbroadcastable;
      check->names = static_cast<long long>(joints);
      return false;
    }
    if (!mismatch.found) return true;
    check->error = static_cast<int>(PlanError::kOffStart);
    check->quantity = static_cast<int>(mismatch.quantity);
    check->joint = mismatch.joint;
    check->error_value = mismatch.error;
    check->tolerance = mismatch.tolerance;
    check->names = candidate.names;
    return false;
  }

  static bool deferred(PlanCheck* check, long long name, long long error_ref) {
    check->error = static_cast<int>(PlanError::kBadTrajectory);
    check->branch = name;
    check->bad_ref = error_ref;
    return false;
  }

  // _check_branches: each branch of `root` (in the order given), and each nested one on its own clock, starts at
  // its owner's state at its at_s. The first failure wins, depth first, as the Python recursion raises; a member
  // that could not be read raises where the Python reads it.
  bool check_branches(const Sampler& owner, long long owner_names, const PlanNode& root, PlanCheck* check) const {
    struct Frame {
      const PlanNode* node;
      const Sampler* owner;
      long long names;
      std::size_t next;
    };
    // WHY a stack and not recursion: the Python law checks plans nested about a thousand deep.
    std::vector<Frame> stack;
    stack.push_back(Frame{&root, &owner, owner_names, 0});
    while (!stack.empty()) {
      Frame& frame = stack.back();
      if (frame.next >= frame.node->branches.size()) {
        stack.pop_back();
        continue;
      }
      const BranchDef& branch = frame.node->branches[frame.next++];
      if (branch.error == kBranchBadAt) return deferred(check, 0, branch.error_ref);
      const Sampler& branch_owner = *frame.owner;
      const long long names = frame.names;
      JointVector position, velocity, effort;
      sample_held(branch_owner, branch_owner.start_time + branch.at_s, position.data(), velocity.data(), effort.data());
      if (python_effects.fault != 0) {
        check->error = static_cast<int>(PlanError::kFault);
        return false;
      }
      const PlanNode& then = *branch.then;
      if (then.bad) return deferred(check, 0, then.bad_ref);
      if (branch.error == kBranchBadName) return deferred(check, 0, branch.error_ref);
      if (!check_starts_at(then, names, position.data(), velocity.data(), check)) {
        check->branch = branch.name;
        return false;
      }
      if (branch.error == kBranchBadNested) return deferred(check, 0, branch.error_ref);
      stack.push_back(Frame{&then, &then.sampler, then.names, 0});
    }
    return true;
  }

  // _start_segment: the JTC's own load of the node's trajectory (status running, no hold), the next input, and a
  // segment whose pending events are the node's. While a decision is in progress the segment it decides stays
  // as it is (the Python's local `segment`), so the new one goes to the other slot. False (the trajectory loaded
  // and the input counted, as Python's, the segment unchanged) when a trigger of the node could not be read.
  bool start_segment(const PlanNode& node, long long name, double clock, bool fresh) {
    active_ = node.sampler;
    ++starts_;
    // WHY the joints too: a switch joins the segment it was checked against, which a guard's load may have
    // replaced meanwhile (the Python's _load re-reads the joints every time); the per-joint settings were
    // checked for every load, so only a scalar setting can be in force across joint sets.
    joints_ = node.sampler.joints();
    active_names_ = node.names;
    hold_latched_ = false;
    worst_joint_ = -1;
    worst_error_ = 0.0;
    status_ = Status::kRunning;
    ++active_input_;
    switched_ = true;
    if (node.bad_triggers != 0) {
      // WHY the trajectory is loaded but no segment made: the Python's _start_segment loads, counts the input,
      // then raises sorting the triggers; the segment before it (None before the first load) stays.
      raised_ref_ = node.bad_triggers;
      return false;
    }
    loaded_ = true;
    if (deciding_ == active_slot_) active_slot_ = 1 - active_slot_;
    Segment& segment = active();
    segment.name = name;
    segment.start_time = node.sampler.start_time;
    segment.node = &node;
    segment.trigger_cursor = 0;
    segment.branches.assign(node.sorted_branches.begin(), node.sorted_branches.end());
    segment.clock = clock;
    segment.fresh = fresh;
    segment.processed_to = clock;
    segment.done = false;
    return true;
  }

  // _process_events: fire every event the clock crossed this tick, in time order, following switches into the
  // new segment with the overshoot. Returns 0, or the tick's negative code where the Python's raised.
  int process_events(bool inclusive, GuardFn guard, TriggerFn trigger_fn, void* context) {
    for (;;) {
      Segment& segment = active();
      const double reach = segment.clock + kCrossingToleranceS;
      const double lowest = segment.processed_to;
      const auto crossed = [inclusive, lowest, reach](double at_s) {
        return (inclusive ? at_s >= lowest : at_s > lowest) && at_s <= reach;
      };
      double best_at = 0.0;
      int best = -1;
      // WHY this comparison: Python's min over (at_s, order) tuples keeps the first candidate unless a later one
      // is less, comparing at_s by == first (so -0.0 and 0.0 tie and the order decides).
      const auto offer = [&best_at, &best](double at_s, int order) {
        const bool less = best < 0 || ((at_s == best_at) ? order < best : at_s < best_at);
        if (less) {
          best_at = at_s;
          best = order;
        }
      };
      const auto& triggers = segment.node->triggers;
      if (segment.trigger_cursor < triggers.size() && crossed(triggers[segment.trigger_cursor].at_s)) {
        offer(triggers[segment.trigger_cursor].at_s, 0);
      }
      if (!segment.branches.empty() && crossed(segment.branches.front()->at_s)) offer(segment.branches.front()->at_s, 1);
      double unused = 0.0;
      if (has_splice_ && overshoot_s(segment.clock, splice_at_, &unused)) offer(splice_at_, 2);
      if (best < 0) {
        // WHY not std::max: Python's max(processed_to, clock) keeps its first argument unless the second is greater.
        segment.processed_to = (segment.clock > segment.processed_to) ? segment.clock : segment.processed_to;
        return 0;
      }
      double late_s = 0.0;
      overshoot_s(segment.clock, best_at, &late_s);
      if (best == 0) {
        const TriggerDef fired = triggers[segment.trigger_cursor++];
        long long payload = fired.ref;
        // WHY asked as it fires: the Python law copies the payload into the event right here.
        if (trigger_fn != nullptr) {
          int asked;
          {
            const EffectsShield shield;  // what the caller's code does in it is not this tick's
            asked = trigger_fn(context, fired.ref, late_s, &payload);
          }
          if (asked < 0) return kGuardRaised;
        }
        emit(BranchingEventKind::kTrigger, fired.name, best_at, late_s, payload);
        continue;
      }
      if (best == 1) {
        int taken = 0;
        const int decided = decide_branches(best_at, late_s, guard, context, &taken);
        if (decided < 0) return decided;
        if (taken) inclusive = true;  // the new segment's events at its t = 0 are pending
        continue;
      }
      const PlanNode& node = *splice_node_;
      const long long name = splice_name_;
      has_splice_ = false;
      const long long begin = static_cast<long long>(lists_.size());
      int dropped_triggers = 0, dropped_branches = 0;
      drop_after(segment, &dropped_triggers, &dropped_branches);
      int replaced = 0;
      for (long long ref : splice_replaced_) {
        push_list(ref);
        ++replaced;
      }
      if (!start_segment(node, name, late_s, false)) return kPlanRaised;
      // WHY the new segment's at_s == 0 events still fire: the switch instant is its t = 0.
      active().processed_to = 0.0;
      inclusive = true;
      emit(BranchingEventKind::kSplice, name, best_at, late_s, 0, 0, begin, dropped_triggers, dropped_branches, replaced);
    }
  }

  // _decide_branches: every branch at this instant in arm order; the first true guard switches, the others are
  // declined. A guard may call this controller's inputs: the segment being decided stays the one it began on.
  int decide_branches(double at_s, double late_s, GuardFn guard, void* context, int* taken_out) {
    const int slot = active_slot_;
    Segment& segment = slots_[slot];
    due_.clear();
    std::size_t kept = 0;
    for (std::size_t index = 0; index < segment.branches.size(); ++index) {
      const BranchDef* branch = segment.branches[index];
      if (branch->at_s == at_s) {
        due_.push_back(branch);
      } else {
        segment.branches[kept++] = branch;
      }
    }
    segment.branches.resize(kept);
    segment.processed_to = (at_s > segment.processed_to) ? at_s : segment.processed_to;
    deciding_ = slot;
    const BranchDef* taken = nullptr;
    const std::size_t due = due_.size();
    for (std::size_t index = 0; index < due; ++index) {
      const BranchDef* branch = due_[index];
      if (taken != nullptr) {
        emit(BranchingEventKind::kBranchDeclined, branch->name, at_s, 0.0, taken->name, BranchingEvent::kTakenReason);
        continue;
      }
      int answer = 0;
      if (guard != nullptr) {
        const EffectsShield shield;  // what the guard does (another controller's calls) is not this tick's
        answer = guard(context, branch->ref);
      }
      if (answer < 0) {
        deciding_ = -1;
        return kGuardRaised;
      }
      if (answer) {
        taken = branch;
        // Triggers at this very instant were already fired (they sort first); later ones go.
        const long long begin = static_cast<long long>(lists_.size());
        int dropped_triggers = 0, dropped_branches = 0;
        drop_after(slots_[slot], &dropped_triggers, &dropped_branches);
        const bool dropped_splice = has_splice_;
        const long long splice_name = splice_name_;
        has_splice_ = false;
        if (!start_segment(*branch->then, branch->name, late_s, false)) {
          deciding_ = -1;
          return kPlanRaised;
        }
        active().processed_to = 0.0;
        // WHY the splice is dropped: it was planned without knowing the guard's outcome, on a clock that is no
        // longer running.
        emit(BranchingEventKind::kBranchTaken, branch->name, at_s, late_s, dropped_splice ? splice_name : 0,
             dropped_splice ? BranchingEvent::kDroppedSplice : 0, begin, dropped_triggers, dropped_branches, 0);
      } else {
        emit(BranchingEventKind::kBranchDeclined, branch->name, at_s);
      }
    }
    deciding_ = -1;
    *taken_out = taken != nullptr ? 1 : 0;
    return 0;
  }

  // _drop_after: the segment's pending triggers' and branches' names go to the list queue; it keeps none.
  void drop_after(Segment& segment, int* dropped_triggers, int* dropped_branches) {
    const auto& triggers = segment.node->triggers;
    for (std::size_t index = segment.trigger_cursor; index < triggers.size(); ++index) {
      push_list(triggers[index].name);
      ++*dropped_triggers;
    }
    segment.trigger_cursor = triggers.size();
    for (const BranchDef* branch : segment.branches) {
      push_list(branch->name);
      ++*dropped_branches;
    }
    segment.branches.clear();
  }

  // The command at the active segment's clock and its done event: the end of a tick.
  int finish(const double* measured, int state) {
    Segment& segment = active();
    // WHY the segment's start time (Python `segment.start_time + segment.clock`): after a load whose plan raised,
    // the segment before it runs on over the trajectory that load put in.
    const int commanded = command_at(segment.start_time + segment.clock, measured, state);
    if (commanded < 0) return commanded;  // WHY no done event: the Python tick raised before it
    if (status_ == Status::kDone && !segment.done) {
      segment.done = true;
      emit(BranchingEventKind::kDone, segment.name, segment.clock);
    }
    return static_cast<int>(status_) | (switched_ ? kSwitched : 0) | (hold_latched_ ? kHold : 0);
  }

  // The JTC's _command_at without a fade (this controller never blends): the hold, or the trajectory at `time`
  // with its end at rest, then the path-tolerance guard. The state is checked where the Python reads it.
  int command_at(double time, const double* measured, int state) {
    if (hold_latched_) {
      if ((state & kStateCheckOk) == 0) return kStateCheck;
      for (std::size_t joint = 0; joint < joints_; ++joint) {
        position_[joint] = hold_[joint];
        velocity_[joint] = 0.0;
        effort_[joint] = 0.0;
      }
      return 0;
    }
    active_.sample(time, position_.data(), velocity_.data(), effort_.data());
    if (python_effects.fault != 0) return kFaultRaised;
    if (time + kEndToleranceS >= active_.end_time) {
      // WHY at rest: the hold after the end must not carry the last sample's velocity into the board's PD.
      for (std::size_t joint = 0; joint < joints_; ++joint) velocity_[joint] = 0.0;
      if (status_ == Status::kRunning) status_ = Status::kDone;
    }
    if (has_tolerance_) {
      if ((state & kStatePositionsOk) == 0) return (state & kStateCheckOk) != 0 ? kStatePositions : kStateCheck;
      return path_guard(measured, state);
    } else if ((state & kStateCheckOk) == 0) {
      return kStateCheck;
    }
    return 0;
  }

  // Path tolerance: any joint off the path (or a NaN measurement) aborts and latches the hold. Returns 0, or where
  // the Python's raises: numpy in the subtraction (nothing aborted), or the hold it cannot build (aborted only).
  int path_guard(const double* measured, int state) {
    JointVector error{};
    std::array<bool, kMaxJoints> off_path{};
    bool any_off = false;
    unsigned flags = 0;
    for (std::size_t joint = 0; joint < joints_; ++joint) {
      const double difference = position_[joint] - measured[joint];
      flags |= np_flags(position_[joint], measured[joint], difference);
      error[joint] = std::fabs(difference);
      off_path[joint] = !(error[joint] <= tolerance_[joint]);
      any_off = any_off || off_path[joint];
    }
    report_numpy(kSitePathGuard, kNpSubtract, flags);  // np.abs(position - measured)
    if (python_effects.fault != 0) return kFaultRaised;
    if (!any_off) return 0;
    const int worst = worst_of(joints_, error.data(), off_path.data());
    worst_joint_ = worst;
    worst_error_ = error[static_cast<std::size_t>(worst)];
    status_ = Status::kAborted;
    if ((state & kStateHoldRaises) != 0) return kHoldRaises;  // the Python's _abort: status, then the hold
    // WHY latched once (bam_homing H3), feed-forward 0 (bam_controllers v1's fault hold): the JTC's own rule.
    for (std::size_t joint = 0; joint < joints_; ++joint) {
      hold_[joint] = measured[joint];
      position_[joint] = measured[joint];
      velocity_[joint] = 0.0;
      effort_[joint] = 0.0;
    }
    hold_latched_ = true;
    return 0;
  }

  int backlog_flag() const { return event_head_ < events_.size() ? kBacklog : 0; }

  void push_list(long long ref) { lists_.push_back(ref); }  // capacity reserved: see reserve_events

  void emit(BranchingEventKind kind, long long name, double clock_s, double late_s = 0.0, long long aux = 0,
            int flags = 0, long long list_begin = -1, int dropped_triggers = 0, int dropped_branches = 0,
            int replaced = 0) {
    BranchingEvent event;
    event.kind = static_cast<int>(kind);
    event.flags = flags;
    event.dropped_triggers = dropped_triggers;
    event.dropped_branches = dropped_branches;
    event.replaced = replaced;
    event.name = name;
    event.segment = loaded_ ? active().name : 0;
    event.aux = aux;
    event.list_begin = list_begin < 0 ? static_cast<long long>(lists_.size()) : list_begin;
    event.time_s = time_s_;
    event.pad = time_mark_;  // the value the caller wrote, when it was not a float
    event.clock_s = clock_s;
    event.late_s = late_s;
    if (!in_tick_) grow(events_, events_.size() + 1);  // a load, outside any tick, may allocate
    events_.push_back(event);                           // in a tick: capacity reserved (reserve_events)
  }

  std::array<ContinuityTolerance, 2> tolerances_{};
  static constexpr long long kSaveMagic = 0x726362746a630001LL;  // "rcbtjc", version 1

  // Bytes in and out for save / restore (trivially copyable values, and vectors of them).
  struct Writer {
    std::vector<unsigned char> bytes;
    template <typename T>
    void put(const T& value) {
      static_assert(std::is_trivially_copyable<T>::value, "saved as bytes");
      const auto* begin = reinterpret_cast<const unsigned char*>(&value);
      bytes.insert(bytes.end(), begin, begin + sizeof(T));
    }
    template <typename T>
    void list(const std::vector<T>& values) {
      put(static_cast<long long>(values.size()));
      for (const T& value : values) put(value);
    }
  };
  struct Reader {
    const unsigned char* data;
    std::size_t size;
    std::size_t at = 0;
    template <typename T>
    bool get(T* value) {
      static_assert(std::is_trivially_copyable<T>::value, "saved as bytes");
      if (size - at < sizeof(T)) return false;
      std::memcpy(value, data + at, sizeof(T));
      at += sizeof(T);
      return true;
    }
    template <typename T>
    bool list(std::vector<T>* values) {
      long long count = 0;
      if (!get(&count) || count < 0 || static_cast<std::size_t>(count) > (size - at) / sizeof(T)) return false;
      values->resize(static_cast<std::size_t>(count));
      for (T& value : *values) {
        if (!get(&value)) return false;
      }
      return true;
    }
  };

  // The controller.
  Sampler active_{};
  std::size_t joints_ = 0;
  long long active_names_ = 0;
  Status status_ = Status::kRunning;
  bool loaded_ = false;
  bool has_tolerance_ = false;
  bool has_max_effort_ = false;
  bool hold_latched_ = false;
  bool switched_ = false;
  long long active_input_ = -1;  // 0 at the first load, as the JTC's "the one it was built with"
  long long starts_ = 0;         // segments started
  int time_mark_ = 0;
  int worst_joint_ = -1;
  double worst_error_ = 0.0;
  double time_s_ = 0.0;
  JointVector tolerance_{};
  JointVector max_effort_{};
  JointVector position_{};
  JointVector velocity_{};
  JointVector effort_{};
  JointVector hold_{};
  // The segments: the active one, and the one a decision in progress began on when a guard's load replaced it.
  std::array<Segment, 2> slots_{};
  int active_slot_ = 0;
  int deciding_ = -1;  // the slot a decision is in progress on
  std::vector<const BranchDef*> due_;  // scratch: the branches decided at one instant
  // The tick in progress.
  bool in_tick_ = false;
  bool paused_ = false;
  bool collect_pending_ = false;
  unsigned long long loads_ = 0;
  long long raised_ref_ = 0;
  // The pending splice.
  bool has_splice_ = false;
  const PlanNode* splice_node_ = nullptr;
  double splice_at_ = 0.0;
  long long splice_name_ = 0;
  std::vector<long long> splice_replaced_;
  // Plans.
  std::vector<std::unique_ptr<PlanNode>> staged_;
  std::vector<std::unique_ptr<PlanNode>> pool_;
  std::vector<const PlanNode*> mark_stack_;
  // Events, oldest first from event_head_, and their list entries (names); unbounded as the Python's list.
  std::vector<BranchingEvent> events_;
  std::size_t event_head_ = 0;
  std::vector<long long> lists_;
};

}  // namespace robot_controllers
