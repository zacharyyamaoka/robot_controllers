// robot_controllers: the branching joint trajectory controller law in C++17, header-only (pick loop v1, contract
// C1; CONTRACT amendment 10).
//
// The same black box as controllers/branching_jtc.py:BranchingJointTrajectoryController, a second
// implementation: the JTC law (a clock that adds each tick's dt, the first tick after a load sampling t = 0, the
// end held at rest, the optional path tolerance that aborts and latches a hold) plus three things on the
// trajectory's own clock: splices (switch to a new trajectory when the clock crosses at_s), branches (at a
// decision point a guard decides whether to switch) and triggers (an event when the clock crosses at_s). A tick
// that crosses several fires them in time order (triggers, then branches, then the splice at one instant) and
// carries its overshoot into every switch. tests/test_cpp_parity_branching.py holds it to the Python law bit for
// bit, after every call.
//
// What is the caller's: words and Python objects. The plan (triggers, branches and their nested plans) arrives
// as data through the staging calls and is checked and adopted by load / splice / arm; every name, trigger and
// branch is an integer reference the caller spells, and joint-name tuples are integer ids the caller interns. A
// guard is a callback the law asks with the branch's reference (`GuardFn`), so the caller runs the guard object
// with the tick's own state and signals, in the order and as often as the Python law asks it.
//
// WHY header-only and allocation-free in tick(): the same contract as joint_trajectory_controller.hpp. Plans are
// allocated when they are staged (load, splice, arm_branch, never in a tick), the pending-branch lists are
// reserved to the largest list a tick can switch to, and events go to fixed rings sized at construction.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "robot_controllers/joint_trajectory_controller.hpp"
#include "robot_controllers/sampling.hpp"
#include "robot_controllers/switching.hpp"

namespace robot_controllers {

// Asks the caller's guard of the branch referenced `branch`: 1 switch, 0 not, < 0 the guard raised (the tick
// stops there, as the Python law's does, and the caller re-raises).
using GuardFn = int (*)(void* context, long long branch);

enum class BranchingEventKind : int {
  kTrigger = 0,
  kBranchTaken = 1,
  kBranchDeclined = 2,
  kSplice = 3,
  kLoad = 4,
  kDone = 5,
};

// Why a load, splice or arm_branch was refused (nothing changed); kNone = accepted.
enum class PlanError : int {
  kNone = 0,
  kBadTrajectory = 1,  // the caller could not sample a trajectory: `bad_ref` names why (it re-raises it)
  kOtherJoints = 2,    // a start on other joints than the state it joins
  kOffStart = 3,       // a start off the state it joins beyond the continuity tolerance
  kIdle = 4,           // no trajectory loaded
  kAborted = 5,        // splice after an abort
  kBadTime = 6,        // the caller could not read at_s as a float (it re-raises why)
  kPast = 7,           // splice at_s not finite, or before the clock
  kSettings = 8,       // the caller's per-joint settings do not fit the trajectory (it re-raises why)
  kNotPending = 9,     // arm_branch at a decision point already passed
  kBadPlan = 10,       // a staging index out of range (a caller bug)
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
  long long aux = 0;      // trigger: its reference (payload); declined: the taken branch's name; taken: dropped splice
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
  long long branch = 0;  // the caller's reference for the branch at fault; 0 = the trajectory itself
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
};

// A trajectory with its plan: triggers and branches on its own clock (Python: a load's or a splice's arguments,
// or a Branch). A holder has no trajectory: it carries the one branch an arm_branch call checks.
struct PlanNode {
  Sampler sampler{};
  bool bad = false;
  bool holder = false;
  long long bad_ref = 0;
  long long names = 0;
  std::vector<TriggerDef> triggers;  // sorted by at_s, stable (as _Segment sorts them)
  std::vector<BranchDef> branches;   // in the order given: the order the start checks run
  std::vector<const BranchDef*> sorted_branches;  // stable by at_s: a segment's pending order
  bool finished = false;
  mutable bool marked = false;
};

class BranchingJointTrajectoryController {
 public:
  static constexpr std::size_t kMaxJoints = kMaxTrajectoryJoints;
  static constexpr std::size_t kEventCapacity = 8192;
  static constexpr std::size_t kListCapacity = std::size_t{1} << 16;
  // tick() return: the status (0 running, 1 done, 2 aborted) | these, or a negative code.
  static constexpr int kSwitched = 4;  // a segment started this tick
  static constexpr int kHold = 8;      // the command is the latched hold
  static constexpr int kIdle = 16;     // nothing loaded: only time_s moved
  static constexpr int kBacklog = 32;  // the event rings are over half full: the caller should drain
  static constexpr int kBadDt = -1;
  static constexpr int kGuardRaised = -2;

  explicit BranchingJointTrajectoryController(double continuity_tol_rad = 2e-3, double continuity_tol_rad_s = 2e-2)
      : tol_rad_(continuity_tol_rad), tol_rad_s_(continuity_tol_rad_s), events_(kEventCapacity),
        lists_(kListCapacity) {}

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

  bool stage_branch(int node, double at_s, long long ref, long long name, int then) {
    if (!staged(node) || !staged(then) || then == node) return false;
    PlanNode* owner = staged_[static_cast<std::size_t>(node)].get();
    owner->branches.push_back(BranchDef{at_s, ref, name, staged_[static_cast<std::size_t>(then)].get(), owner});
    return true;
  }

  // --- inputs -----------------------------------------------------------------------------------------------

  // Hard replace: the staged node `root` runs from the next tick (its t = 0), dropping any pending splice and the
  // old segment's events. Accepted in any status. `path_tolerance_rad` / `max_effort_nm`: one per joint or null.
  // `settings_error`: the caller's per-joint settings did not fit; refused once the branches are checked, as the
  // Python law's _load raises after _check_branches.
  PlanError load(int root, long long name, const double* path_tolerance_rad, const double* max_effort_nm,
                 bool settings_error, PlanCheck* check) {
    *check = PlanCheck{};
    if (!staged(root)) return refuse(PlanError::kBadPlan, check);
    finish_staging();
    const PlanNode& node = *staged_[static_cast<std::size_t>(root)];
    if (node.bad || node.holder || node.sampler.joints() == 0 || node.sampler.joints() > kMaxJoints) {
      return refuse(PlanError::kBadPlan, check);
    }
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
    active_names_ = node.names;
    adopt();
    start_segment(node, name, 0.0, true);
    has_splice_ = false;
    emit(BranchingEventKind::kLoad, name, 0.0);
    collect();
    return PlanError::kNone;
  }

  // Switch to the staged node `root` when the active clock crosses `at_s` (its t = 0 maps there); replaces a
  // pending splice. Refused, changing nothing, in the Python law's order of checks.
  PlanError splice(int root, bool bad_time, double at_s, long long name, PlanCheck* check) {
    *check = PlanCheck{};
    if (!staged(root)) return refuse(PlanError::kBadPlan, check);
    finish_staging();
    check->clock_s = clock_;
    if (!loaded_) return refuse(PlanError::kIdle, check);
    if (status_ == Status::kAborted) return refuse(PlanError::kAborted, check);
    if (bad_time) return refuse(PlanError::kBadTime, check);
    if (!std::isfinite(at_s) || at_s < clock_) return refuse(PlanError::kPast, check);
    const PlanNode& node = *staged_[static_cast<std::size_t>(root)];
    if (node.holder) return refuse(PlanError::kBadPlan, check);
    if (node.bad) {
      check->error = static_cast<int>(PlanError::kBadTrajectory);
      check->bad_ref = node.bad_ref;
      return refuse(PlanError::kBadTrajectory, check);
    }
    JointVector position, velocity, effort;
    sample_held(active_, active_.start_time + at_s, position.data(), velocity.data(), effort.data());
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
    collect();
    return PlanError::kNone;
  }

  // Attach the one branch of the staged holder `holder` to the active segment.
  PlanError arm(int holder, PlanCheck* check) {
    *check = PlanCheck{};
    if (!staged(holder)) return refuse(PlanError::kBadPlan, check);
    finish_staging();
    check->clock_s = clock_;
    const PlanNode& node = *staged_[static_cast<std::size_t>(holder)];
    if (!node.holder || node.branches.size() != 1) return refuse(PlanError::kBadPlan, check);
    if (!loaded_) return refuse(PlanError::kIdle, check);
    const BranchDef& branch = node.branches.front();
    const bool pending = fresh_ ? branch.at_s >= processed_to_ : branch.at_s > processed_to_;
    if (!pending) return refuse(PlanError::kNotPending, check);
    if (!check_branches(active_, active_names_, node, check)) return refuse(static_cast<PlanError>(check->error), check);
    adopt();
    reserve_lists(branches_.size() + 1);
    // WHY at the upper bound: the Python law appends and stable-sorts by at_s, which puts it after every pending
    // branch at the same instant (arm order decides the first true guard).
    const auto at = std::upper_bound(branches_.begin(), branches_.end(), branch.at_s,
                                     [](double at_s, const BranchDef* pending_branch) { return at_s < pending_branch->at_s; });
    branches_.insert(at, &branch);
    collect();
    return PlanError::kNone;
  }

  // The active segment's pending branches' names, in their order (the caller decides which `disarm` drops).
  std::size_t branch_names(long long* out, std::size_t capacity) const {
    std::size_t count = 0;
    for (const BranchDef* branch : branches_) {
      if (count < capacity) out[count] = branch->name;
      ++count;
    }
    return loaded_ ? count : 0;
  }

  // Remove the pending branches whose `drop` flag is set; false when there was none.
  bool disarm(const unsigned char* drop, std::size_t count) {
    if (!loaded_) return false;
    const std::size_t before = branches_.size();
    std::size_t kept = 0;
    for (std::size_t index = 0; index < before; ++index) {
      if (index < count && drop[index]) continue;
      branches_[kept++] = branches_[index];
    }
    branches_.resize(kept);
    return kept < before;
  }

  // --- prediction -------------------------------------------------------------------------------------------

  // What the active segment commands at `at_s` on its clock (at rest from its end on). False when idle.
  bool predicted_state(double at_s, double* position, double* velocity) const {
    if (!loaded_) return false;
    JointVector effort;
    sample_held(active_, active_.start_time + at_s, position, velocity, effort.data());
    return true;
  }

  bool predicted_accel(double at_s, double* acceleration) const {
    if (!loaded_) return false;
    acceleration_at(active_, active_.start_time + at_s, acceleration);
    return true;
  }

  // --- the tick ---------------------------------------------------------------------------------------------

  // One control tick. `measured_positions` (one per joint, the trajectory's order) is read only when a path
  // tolerance is set. `guard` is asked for each branch decided this tick (null: every guard is false).
  int tick(const double* measured_positions, double dt, GuardFn guard, void* context) {
    if (!valid_dt(dt)) return kBadDt;
    switched_ = false;
    time_s_ += dt;
    if (!loaded_) return kIdle | backlog_flag();
    bool inclusive;
    if (fresh_) {
      fresh_ = false;  // the first tick after a load samples t = 0 (TrajectoryClock)
      inclusive = true;
    } else {
      clock_ += dt;
      inclusive = false;
    }
    if (status_ != Status::kAborted) {
      if (!process_events(inclusive, guard, context)) return kGuardRaised;
    }
    command_at(active_.start_time + clock_, measured_positions);
    if (status_ == Status::kDone && !segment_done_) {
      segment_done_ = true;
      emit(BranchingEventKind::kDone, segment_name_, clock_);
    }
    return code();
  }

  // --- events and references ----------------------------------------------------------------------------------

  // Moves up to `capacity` events (oldest first) into `out` and their list entries into `out_list` (room for
  // `list_capacity`); each moved event's list_begin becomes its offset in `out_list`. Returns how many moved.
  std::size_t drain_events(BranchingEvent* out, std::size_t capacity, long long* out_list, std::size_t list_capacity) {
    std::size_t moved = 0;
    std::size_t listed = 0;
    while (moved < capacity && event_count_ > 0) {
      const BranchingEvent& event = events_[event_head_];
      const std::size_t entries = static_cast<std::size_t>(event.dropped_triggers + event.dropped_branches + event.replaced);
      if (listed + entries > list_capacity) break;
      BranchingEvent copy = event;
      for (std::size_t entry = 0; entry < entries; ++entry) {
        out_list[listed + entry] = lists_[(static_cast<std::uint64_t>(event.list_begin) + entry) % kListCapacity];
      }
      copy.list_begin = static_cast<long long>(listed);
      listed += entries;
      out[moved++] = copy;
      event_head_ = (event_head_ + 1) % kEventCapacity;
      --event_count_;
    }
    return moved;
  }

  std::size_t event_count() const { return event_count_; }

  // Every caller reference still held (names, triggers, branches, events), so the caller can forget the
  // others. Writes at most `capacity`; returns how many there are.
  std::size_t live_refs(long long* out, std::size_t capacity) const {
    std::size_t count = 0;
    auto add = [&](long long ref) {
      if (count < capacity) out[count] = ref;
      ++count;
    };
    add(segment_name_);
    if (has_splice_) {
      add(splice_name_);
      for (long long ref : splice_replaced_) add(ref);
    }
    for (const auto& node : pool_) {
      add(node->bad_ref);
      for (const TriggerDef& trigger : node->triggers) {
        add(trigger.ref);
        add(trigger.name);
      }
      for (const BranchDef& branch : node->branches) {
        add(branch.ref);
        add(branch.name);
      }
    }
    for (std::size_t index = 0; index < event_count_; ++index) {
      const BranchingEvent& event = events_[(event_head_ + index) % kEventCapacity];
      add(event.name);
      add(event.segment);
      add(event.aux);
      const int entries = event.dropped_triggers + event.dropped_branches + event.replaced;
      for (int entry = 0; entry < entries; ++entry) {
        add(lists_[(static_cast<std::uint64_t>(event.list_begin) + static_cast<std::uint64_t>(entry)) % kListCapacity]);
      }
    }
    return count;
  }

  // The tags of every trajectory still read: the active one and every adopted plan's.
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
    return count;
  }

  void report(BranchingReport* out) const {
    BranchingReport report;
    report.loaded = loaded_ ? 1 : 0;
    report.status = static_cast<int>(status_);
    report.active_input = active_input_;
    report.hold = hold_latched_ ? 1 : 0;
    report.has_splice = has_splice_ ? 1 : 0;
    report.active = loaded_ ? segment_name_ : 0;
    report.pending_splice = has_splice_ ? splice_name_ : 0;
    report.pending_triggers = loaded_ ? static_cast<long long>(segment_node_->triggers.size() - trigger_cursor_) : 0;
    report.pending_branches = loaded_ ? static_cast<long long>(branches_.size()) : 0;
    report.time_s = time_s_;
    report.clock_s = loaded_ ? clock_ : 0.0;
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
  double clock_s() const { return loaded_ ? clock_ : 0.0; }
  double end_time() const { return active_.end_time; }
  int active_input() const { return active_input_; }
  long long active_tag() const { return active_.tag; }
  long long active_name() const { return loaded_ ? segment_name_ : 0; }
  int worst_joint() const { return worst_joint_; }
  double worst_error() const { return worst_error_; }

 private:
  bool staged(int index) const { return index >= 0 && static_cast<std::size_t>(index) < staged_.size(); }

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

  // Forget the plans nothing refers to any more, and reserve the pending-branch lists for the largest list a
  // tick can switch to, so no tick allocates.
  void collect() {
    for (const auto& node : pool_) node->marked = false;
    if (loaded_) {
      mark(segment_node_);
      for (const BranchDef* branch : branches_) mark(branch->owner);
    }
    if (has_splice_) mark(splice_node_);
    pool_.erase(std::remove_if(pool_.begin(), pool_.end(), [](const std::unique_ptr<PlanNode>& node) { return !node->marked; }),
                pool_.end());
    std::size_t largest = branches_.size();
    for (const auto& node : pool_) largest = std::max(largest, node->sorted_branches.size());
    reserve_lists(largest);
  }

  static void mark(const PlanNode* node) {
    if (node == nullptr || node->marked) return;
    node->marked = true;
    for (const BranchDef& branch : node->branches) mark(branch.then);
  }

  void reserve_lists(std::size_t size) {
    branches_.reserve(size);
    due_.reserve(size);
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
    JointVector position, velocity, effort, tol_rad, tol_rad_s;
    sampler.sample(sampler.start_time, position.data(), velocity.data(), effort.data());
    const std::size_t joints = sampler.joints();
    for (std::size_t joint = 0; joint < joints; ++joint) {
      tol_rad[joint] = tol_rad_;
      tol_rad_s[joint] = tol_rad_s_;
    }
    const StartMismatch mismatch = start_mismatch(joints, position.data(), velocity.data(), expected_position,
                                                  expected_velocity, tol_rad.data(), tol_rad_s.data());
    if (!mismatch.found) return true;
    check->error = static_cast<int>(PlanError::kOffStart);
    check->quantity = static_cast<int>(mismatch.quantity);
    check->joint = mismatch.joint;
    check->error_value = mismatch.error;
    check->tolerance = mismatch.tolerance;
    check->names = candidate.names;
    return false;
  }

  // _check_branches: each branch of `node` (in the order given), and each nested one on its own clock, starts at
  // its owner's state at its at_s. The first failure wins, depth first, as the Python recursion raises.
  bool check_branches(const Sampler& owner, long long owner_names, const PlanNode& node, PlanCheck* check) const {
    for (const BranchDef& branch : node.branches) {
      JointVector position, velocity, effort;
      sample_held(owner, owner.start_time + branch.at_s, position.data(), velocity.data(), effort.data());
      const PlanNode& then = *branch.then;
      if (then.bad) {
        check->error = static_cast<int>(PlanError::kBadTrajectory);
        check->branch = branch.ref;
        check->bad_ref = then.bad_ref;
        return false;
      }
      if (!check_starts_at(then, owner_names, position.data(), velocity.data(), check)) {
        check->branch = branch.ref;
        return false;
      }
      if (!check_branches(then.sampler, then.names, then, check)) return false;
    }
    return true;
  }

  // _start_segment: the JTC's own load of the node's trajectory (status running, no hold), the next input, and a
  // segment whose pending events are the node's.
  void start_segment(const PlanNode& node, long long name, double clock, bool fresh) {
    active_ = node.sampler;
    hold_latched_ = false;
    worst_joint_ = -1;
    worst_error_ = 0.0;
    status_ = Status::kRunning;
    ++active_input_;
    loaded_ = true;
    segment_name_ = name;
    segment_node_ = &node;
    trigger_cursor_ = 0;
    branches_.assign(node.sorted_branches.begin(), node.sorted_branches.end());
    clock_ = clock;
    fresh_ = fresh;
    processed_to_ = clock;
    segment_done_ = false;
    switched_ = true;
  }

  // _process_events: fire every event the clock crossed this tick, in time order, following switches into the
  // new segment with the overshoot. False when a guard raised (the tick stops there, as the Python's does).
  bool process_events(bool inclusive, GuardFn guard, void* context) {
    for (;;) {
      const double reach = clock_ + kCrossingToleranceS;
      const double lowest = processed_to_;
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
      if (trigger_cursor_ < segment_node_->triggers.size() && crossed(segment_node_->triggers[trigger_cursor_].at_s)) {
        offer(segment_node_->triggers[trigger_cursor_].at_s, 0);
      }
      if (!branches_.empty() && crossed(branches_.front()->at_s)) offer(branches_.front()->at_s, 1);
      double unused = 0.0;
      if (has_splice_ && overshoot_s(clock_, splice_at_, &unused)) offer(splice_at_, 2);
      if (best < 0) {
        // WHY not std::max: Python's max(processed_to, clock) keeps its first argument unless the second is greater.
        processed_to_ = (clock_ > processed_to_) ? clock_ : processed_to_;
        return true;
      }
      double late_s = 0.0;
      overshoot_s(clock_, best_at, &late_s);
      if (best == 0) {
        const TriggerDef& trigger = segment_node_->triggers[trigger_cursor_++];
        emit(BranchingEventKind::kTrigger, trigger.name, best_at, late_s, trigger.ref);
        continue;
      }
      if (best == 1) {
        int taken = 0;
        if (!decide_branches(best_at, late_s, guard, context, &taken)) return false;
        if (taken) inclusive = true;  // the new segment's events at its t = 0 are pending
        continue;
      }
      const PlanNode& node = *splice_node_;
      const long long name = splice_name_;
      has_splice_ = false;
      const long long begin = static_cast<long long>(list_written_);
      int dropped_triggers = 0, dropped_branches = 0;
      drop_after(&dropped_triggers, &dropped_branches);
      int replaced = 0;
      for (long long ref : splice_replaced_) {
        push_list(ref);
        ++replaced;
      }
      start_segment(node, name, late_s, false);
      // WHY the new segment's at_s == 0 events still fire: the switch instant is its t = 0.
      processed_to_ = 0.0;
      inclusive = true;
      emit(BranchingEventKind::kSplice, name, best_at, late_s, 0, 0, begin, dropped_triggers, dropped_branches, replaced);
    }
  }

  // _decide_branches: every branch at this instant in arm order; the first true guard switches, the others are
  // declined.
  bool decide_branches(double at_s, double late_s, GuardFn guard, void* context, int* taken_out) {
    due_.clear();
    std::size_t kept = 0;
    for (std::size_t index = 0; index < branches_.size(); ++index) {
      const BranchDef* branch = branches_[index];
      if (branch->at_s == at_s) {
        due_.push_back(branch);
      } else {
        branches_[kept++] = branch;
      }
    }
    branches_.resize(kept);
    processed_to_ = (at_s > processed_to_) ? at_s : processed_to_;
    const BranchDef* taken = nullptr;
    for (const BranchDef* branch : due_) {
      if (taken != nullptr) {
        emit(BranchingEventKind::kBranchDeclined, branch->name, at_s, 0.0, taken->name, BranchingEvent::kTakenReason);
        continue;
      }
      const int answer = guard == nullptr ? 0 : guard(context, branch->ref);
      if (answer < 0) return false;
      if (answer) {
        taken = branch;
        // Triggers at this very instant were already fired (they sort first); later ones go.
        const long long begin = static_cast<long long>(list_written_);
        int dropped_triggers = 0, dropped_branches = 0;
        drop_after(&dropped_triggers, &dropped_branches);
        const bool dropped_splice = has_splice_;
        const long long splice_name = splice_name_;
        has_splice_ = false;
        start_segment(*branch->then, branch->name, late_s, false);
        processed_to_ = 0.0;
        // WHY the splice is dropped: it was planned without knowing the guard's outcome, on a clock that is no
        // longer running.
        emit(BranchingEventKind::kBranchTaken, branch->name, at_s, late_s, dropped_splice ? splice_name : 0,
             dropped_splice ? BranchingEvent::kDroppedSplice : 0, begin, dropped_triggers, dropped_branches, 0);
      } else {
        emit(BranchingEventKind::kBranchDeclined, branch->name, at_s);
      }
    }
    *taken_out = taken != nullptr ? 1 : 0;
    return true;
  }

  // _drop_after: the segment's pending triggers' and branches' names go to the list ring; the segment keeps none.
  void drop_after(int* dropped_triggers, int* dropped_branches) {
    const auto& triggers = segment_node_->triggers;
    for (std::size_t index = trigger_cursor_; index < triggers.size(); ++index) {
      push_list(triggers[index].name);
      ++*dropped_triggers;
    }
    trigger_cursor_ = triggers.size();
    for (const BranchDef* branch : branches_) {
      push_list(branch->name);
      ++*dropped_branches;
    }
    branches_.clear();
  }

  // The JTC's _command_at without a fade (this controller never blends): the hold, or the trajectory at `time`
  // with its end at rest, then the path-tolerance guard.
  void command_at(double time, const double* measured) {
    if (hold_latched_) {
      for (std::size_t joint = 0; joint < joints_; ++joint) {
        position_[joint] = hold_[joint];
        velocity_[joint] = 0.0;
        effort_[joint] = 0.0;
      }
      return;
    }
    active_.sample(time, position_.data(), velocity_.data(), effort_.data());
    if (time + kEndToleranceS >= active_.end_time) {
      // WHY at rest: the hold after the end must not carry the last sample's velocity into the board's PD.
      for (std::size_t joint = 0; joint < joints_; ++joint) velocity_[joint] = 0.0;
      if (status_ == Status::kRunning) status_ = Status::kDone;
    }
    if (has_tolerance_) path_guard(measured);
  }

  // Path tolerance: any joint off the path (or a NaN measurement) aborts and latches the hold.
  void path_guard(const double* measured) {
    JointVector error{};
    std::array<bool, kMaxJoints> off_path{};
    bool any_off = false;
    for (std::size_t joint = 0; joint < joints_; ++joint) {
      error[joint] = std::fabs(position_[joint] - measured[joint]);
      off_path[joint] = !(error[joint] <= tolerance_[joint]);
      any_off = any_off || off_path[joint];
    }
    if (!any_off) return;
    const int worst = worst_of(joints_, error.data(), off_path.data());
    worst_joint_ = worst;
    worst_error_ = error[static_cast<std::size_t>(worst)];
    status_ = Status::kAborted;
    // WHY latched once (bam_homing H3), feed-forward 0 (bam_controllers v1's fault hold): the JTC's own rule.
    for (std::size_t joint = 0; joint < joints_; ++joint) {
      hold_[joint] = measured[joint];
      position_[joint] = measured[joint];
      velocity_[joint] = 0.0;
      effort_[joint] = 0.0;
    }
    hold_latched_ = true;
  }

  int backlog_flag() const {
    const std::uint64_t floor = event_count_ > 0 ? static_cast<std::uint64_t>(events_[event_head_].list_begin) : list_written_;
    const bool high = event_count_ > kEventCapacity / 2 || list_written_ - floor > kListCapacity / 2;
    return high ? kBacklog : 0;
  }

  int code() const {
    return static_cast<int>(status_) | (switched_ ? kSwitched : 0) | (hold_latched_ ? kHold : 0) | backlog_flag();
  }

  void drop_oldest_event() {
    event_head_ = (event_head_ + 1) % kEventCapacity;
    --event_count_;
  }

  void push_list(long long ref) {
    // Full: the oldest events go (their entries with them). A caller that drains never gets here.
    while (event_count_ > 0 &&
           list_written_ - static_cast<std::uint64_t>(events_[event_head_].list_begin) >= kListCapacity) {
      drop_oldest_event();
    }
    lists_[list_written_ % kListCapacity] = ref;
    ++list_written_;
  }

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
    event.segment = segment_name_;
    event.aux = aux;
    event.list_begin = list_begin < 0 ? static_cast<long long>(list_written_) : list_begin;
    event.time_s = time_s_;
    event.clock_s = clock_s;
    event.late_s = late_s;
    if (event_count_ == kEventCapacity) drop_oldest_event();  // full: the oldest goes
    events_[(event_head_ + event_count_) % kEventCapacity] = event;
    ++event_count_;
  }

  double tol_rad_;
  double tol_rad_s_;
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
  int active_input_ = -1;  // 0 at the first load, as the JTC's "the one it was built with"
  int worst_joint_ = -1;
  double worst_error_ = 0.0;
  double time_s_ = 0.0;
  JointVector tolerance_{};
  JointVector max_effort_{};
  JointVector position_{};
  JointVector velocity_{};
  JointVector effort_{};
  JointVector hold_{};
  // The active segment.
  long long segment_name_ = 0;
  const PlanNode* segment_node_ = nullptr;  // its triggers
  std::size_t trigger_cursor_ = 0;          // the first trigger not fired yet
  std::vector<const BranchDef*> branches_;  // its pending branches, in at_s order
  std::vector<const BranchDef*> due_;       // scratch: the branches decided at one instant
  double clock_ = 0.0;
  bool fresh_ = true;
  double processed_to_ = 0.0;
  bool segment_done_ = false;
  // The pending splice.
  bool has_splice_ = false;
  const PlanNode* splice_node_ = nullptr;
  double splice_at_ = 0.0;
  long long splice_name_ = 0;
  std::vector<long long> splice_replaced_;
  // Plans.
  std::vector<std::unique_ptr<PlanNode>> staged_;
  std::vector<std::unique_ptr<PlanNode>> pool_;
  // Events: a ring of events and a ring of their list entries (names).
  std::vector<BranchingEvent> events_;
  std::size_t event_head_ = 0;
  std::size_t event_count_ = 0;
  std::vector<long long> lists_;
  std::uint64_t list_written_ = 0;
};

}  // namespace robot_controllers
