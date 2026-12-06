// robot_controllers: the joint_trajectory_controller law in C++17, header-only (CONTRACT §2, amendments 2 and 9).
//
// The same black box as controllers/joint_trajectory.py:JointTrajectoryController, a second implementation:
// a time-driven clock (each tick adds the measured dt; the first tick after an input samples t = 0), the
// trajectory sampled there (linear in position, velocity and effort between samples, the ends held), the end
// held at rest with status done, and the optional path tolerance that aborts and latches a hold at the
// measured position. On top of that, contract v2 (CONTRACT amendment 8): `submit` hands over the next
// trajectory ahead of time, starting at a time on the active clock, checked and refused as data; one pending
// slot, `cancel_pending`, `predicted_state`, `time_remaining_s`, a bounded backlog of events, and the opt-in
// cross-fade of switching.hpp. Amendment 14: per-trajectory path-tolerance windows (ToleranceWindow), dwell exits
// (DwellExit: a rest that ends early when a caller's condition holds on the tick's signals) and a frozen
// `Prediction`. tests/test_cpp_parity.py, tests/test_cpp_parity_submit.py and tests/test_cpp_parity_windows.py hold
// it to the Python law bit for bit, after every call.
//
// WHY header-only and allocation-free: the same header runs inside a real-time control thread (the moteus
// controller node in bam_ws) and behind the ctypes shim (jtc_capi.cpp). Storage is fixed capacity
// (kMaxJoints, kMaxFades, kEventBacklog), trajectories are non-owning views, and tick() never allocates, locks
// or does I/O. Words (messages, event details, names) are the caller's: an event carries numbers and the
// caller's integer references, and the adapter spells them.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

#include "robot_controllers/sampling.hpp"
#include "robot_controllers/switching.hpp"

namespace robot_controllers {

// kOther: a status the caller wrote that is none of the three (the Python law's `status` is a plain attribute,
// and its tick compares it with "running" and "aborted"): the law leaves it as it is until it goes done or aborted.
enum class Status : int { kRunning = 0, kDone = 1, kAborted = 2, kOther = 3 };

inline const char* status_name(Status status) {
  switch (status) {
    case Status::kRunning: return "running";
    case Status::kDone: return "done";
    case Status::kAborted: return "aborted";
    case Status::kOther: return "other";
  }
  return "unknown";
}

enum class LoadError : int {
  kNone = 0,
  kEmpty = 1,          // no samples: nothing to follow
  kNoJoints = 2,       // no longer returned: a trajectory of zero joints runs (every command is empty), as Python's
  kTooManyJoints = 3,  // more than kMaxJoints
  kMissingArray = 4,   // times or positions null
};

// Why `submit` refused a trajectory (Python's RefusalReason); kNone = accepted.
enum class Refusal : int {
  kNone = 0,
  kInThePast = 1,
  kDiscontinuousPosition = 2,
  kDiscontinuousVelocity = 3,
  kStartFarFromMeasured = 4,
  kAborted = 5,
  kBadTrajectory = 6,
  kDeferredError = 7,  // the measured state raised while being read: the caller re-raises, nothing changed
  kFault = 8,          // the Python law would raise here (python_effects says what): nothing changed
  kBadTolerance = 9,   // a malformed ToleranceWindow (amendment 14): the caller's words
  kBadDwellExit = 10,  // a malformed DwellExit (amendment 14): the caller's words
};

// What a tick knows of the measured state the caller could not read in advance (the Python law reads it only
// after the clock, the switch and the sample, so a tick that cannot read it raises there, not before).
enum StateRead : int {
  kStateCheckOk = 1,      // the state names every joint (JointSelector.check)
  kStatePositionsOk = 2,  // ... and its positions are readable (JointSelector.positions)
  kStateReadable = 3,
  kStateHoldRaises = 4,   // the measured position cannot make a hold (not one value per joint): an abort raises
};

// tick_checked's codes below zero (nothing after the point named was done).
enum TickError : int {
  kTickBadDt = -1,          // dt invalid or nothing loaded: nothing changed
  kTickStateCheck = -3,     // the state could not be checked where the Python law checks it
  kTickStatePositions = -4, // its positions could not be read where the Python law reads them
  kTickFault = -5,          // the Python law raises here (python_effects says what)
  kTickHoldRaises = -6,     // aborted (status and worst joint set), and the hold could not be built: raise
  kTickConditionRaised = -7, // a dwell exit's condition raised when asked (ConditionFn < 0): the caller re-raises
};

// A trajectory's path-tolerance windows (Python `_Window`s, CONTRACT amendment 14), a view of the caller's rows:
// row i is [start_s, end_s, checked (1 or 0), tolerance of each joint ...], `stride` = 3 + joints doubles. On the
// trajectory's own clock; the first window holding t replaces the config's tolerance (checked 0: unchecked there).
struct WindowsView {
  const double* rows = nullptr;
  std::size_t count = 0;
  std::size_t stride = 0;
};

// A trajectory's dwell exits (Python `_Exit`s), a view of the caller's rows: row i is [start_s, end_s]. The
// condition is the caller's, asked through ConditionFn with the trajectory's tag and the exit's index.
struct ExitsView {
  const double* rows = nullptr;
  std::size_t count = 0;
};

// Asks the caller whether dwell exit `index` of trajectory `tag` holds on the tick's signals: 1 it holds (and
// `text` is the caller's reference for the event's words), 0 not, < 0 it raised (the tick stops there).
using ConditionFn = int (*)(void* context, long long tag, long long index, long long* text);

enum class EventKind : int { kActivated = 0, kReplaced = 1, kRefused = 2, kDone = 3, kAborted = 4, kDwellEnded = 5 };

// What an event's detail is made of; the caller spells it.
enum class EventDetail : int {
  kText = 0,                // `ref`: a text the caller handed in with the call
  kActivated = 1,           // `value`: how far in the new trajectory was on the tick that switched (s)
  kDone = 2,                // `value`: the end time of the trajectory that ended (s)
  kPathAbort = 3,           // `joint` was `value` rad off the path (tolerance `limit`); `ref`: the joint names
  kAbortedBeforeSwitch = 4, // a pending trajectory dropped because the controller aborted
  kDroppedByReplace = 5,    // a pending trajectory dropped by replace_input
  kReplacedBy = 6,          // `ref`: the name of the submit that replaced the pending trajectory
  kDwellEnded = 7,          // at `value` s, jumped to `limit` s; `ref`: the caller's words for the condition
};

struct Event {
  int kind = 0;    // EventKind
  int reason = 0;  // Refusal (kRefused only)
  int detail = 0;  // EventDetail
  int joint = -1;
  long long name = 0;  // the caller's reference for the trajectory's name
  long long ref = 0;
  double clock_s = 0.0;  // the active clock when it happened
  double value = 0.0;
  double limit = 0.0;
  int window = -1;  // kPathAbort: the tolerance window the abort was in (-1: the config's tolerance)
  int pad = 0;
};

// What measured state a submit carries for the start check.
enum class MeasuredMode : int { kNone = 0, kPositions = 1, kUnreadable = 2, kRaises = 3 };

// What a submit's windows or dwell exits came to, resolved by the caller (amendment 14): none given, resolved,
// malformed (refused with the caller's words), or raising (the caller re-raises, nothing changed). The law
// applies them in the Python's order, after every other check.
enum class ExtraMode : int { kNone = 0, kResolved = 1, kRefused = 2, kRaises = 3 };

struct SubmitRequest {
  const Sampler* trajectory = nullptr;  // null: the caller found it bad (`bad_ref` names why)
  long long bad_ref = 0;
  bool has_at = false;  // false: the next tick
  double at_s = 0.0;
  long long name = 0;
  const double* continuity_tol_rad = nullptr;    // per joint, null = off
  const double* continuity_tol_rad_s = nullptr;  // per joint, null = off
  const double* start_tolerance_rad = nullptr;   // per joint, null = off (then `measured` is not read)
  MeasuredMode measured_mode = MeasuredMode::kNone;
  const double* measured = nullptr;  // per joint in the trajectory's order (kPositions)
  long long text_ref = 0;            // the caller's text for a refusal (bad trajectory, unreadable state)
  long long detail_ref = 0;          // the reference a refused event's detail is stored under
  ExtraMode windows_mode = ExtraMode::kNone;
  WindowsView windows{};
  long long windows_text = 0;  // kRefused: the words
  ExtraMode exits_mode = ExtraMode::kNone;
  ExitsView exits{};
  long long exits_text = 0;
};

struct SubmitResult {
  int accepted = 0;
  int reason = 0;    // Refusal
  int quantity = 0;  // Quantity of a mismatch
  int joint = -1;
  long long replaced = -1;  // the name of the pending trajectory this one replaced, -1 = none
  double error = 0.0;
  double tolerance = 0.0;
  double clock_s = 0.0;  // the active clock the submit was checked against
  int deferred = 0;      // kDeferredError: what raised (0 the measured state, 1 the windows, 2 the dwell exits)
  int pad = 0;
};

// What `predicted_state` reads, frozen at one instant (Python `Prediction`, amendment 14): a value the caller
// keeps and may ask from any thread while the controller moves on. Trivially copyable; its samplers are views
// of the caller's arrays, which the caller keeps alive (and `rebind`s after a copy into another process).
struct Prediction {
  double clock_s = 0.0;
  bool has_pending = false;
  bool pending_has_at = false;
  double pending_at_s = 0.0;
  Sampler pending{};
  Sampler active{};
  FadeChain fade{};
  bool hold_latched = false;
  JointVector hold{};
  std::size_t joints = 0;
  double blend_s = 0.0;

  void predicted_state(double at_s, double* position, double* velocity, double* acceleration) const;

  void rebind(long long tag, const double* times, const double* positions, const double* velocities,
              const double* accelerations, const double* effort) {
    rebind_sampler(pending, tag, times, positions, velocities, accelerations, effort);
    rebind_sampler(active, tag, times, positions, velocities, accelerations, effort);
    for (FadeNode& node : fade.nodes) rebind_sampler(node.sampler, tag, times, positions, velocities, accelerations, effort);
  }

  static void rebind_sampler(Sampler& sampler, long long tag, const double* times, const double* positions,
                             const double* velocities, const double* accelerations, const double* effort) {
    if (sampler.tag != tag) return;
    sampler.view.times = times;
    sampler.view.positions = positions;
    sampler.view.velocities = velocities;
    sampler.view.effort = effort;
    sampler.accelerations = accelerations;
  }
};

namespace detail {

// The cross-fade a switch at `switch_s` begins: none for the exact switch and after an abort (Python _fade_from).
inline FadeChain fade_for_switch(const Sampler& active, const FadeChain& fade, double switch_s, double blend_s,
                                 bool hold_latched) {
  if (blend_s <= 0.0 || hold_latched) return FadeChain{};
  return fade_from(active, fade, switch_s, blend_s);
}

inline void predicted(const Sampler& sampler, const FadeChain& fade, double time, double* position, double* velocity,
                      double* acceleration) {
  JointVector effort;
  commanded_at(sampler, fade, 0, time, position, velocity, effort.data());
  acceleration_commanded_at(sampler, fade, 0, time, acceleration);
}

}  // namespace detail

// Python `Prediction.predicted_state`: the very code of JointTrajectoryController::predicted_state, on the
// frozen values.
inline void Prediction::predicted_state(double at_s, double* position, double* velocity, double* acceleration) const {
  begin_law_call();
  if (has_pending) {
    const double switch_s = pending_has_at ? pending_at_s : clock_s;
    if (at_s >= switch_s) {
      const FadeChain chain = detail::fade_for_switch(active, fade, switch_s, blend_s, hold_latched);
      detail::predicted(pending, chain, at_s - switch_s, position, velocity, acceleration);
      return;
    }
  }
  if (hold_latched) {
    for (std::size_t joint = 0; joint < joints; ++joint) {
      position[joint] = hold[joint];
      velocity[joint] = 0.0;
      acceleration[joint] = 0.0;
    }
    return;
  }
  detail::predicted(active, fade, at_s, position, velocity, acceleration);
}

class JointTrajectoryController {
 public:
  static constexpr std::size_t kMaxJoints = kMaxTrajectoryJoints;
  static constexpr std::size_t kEventBacklog = 1024;  // drain_events keeps the newest this many

  // Build on a trajectory (Python: `JointTrajectoryController(trajectory, config)`): active_input stays 0.
  // `path_tolerance_rad` and `max_effort_nm` are one value per joint in the trajectory's order, or null
  // (no guard / the board's own cap). A refused input changes nothing.
  LoadError load(const TrajectoryView& trajectory, const double* path_tolerance_rad, const double* max_effort_nm) {
    return load(trajectory, nullptr, 0, path_tolerance_rad, max_effort_nm, 0);
  }

  // The same, with the trajectory's accelerations (may be null), the caller's tag for it and its reference
  // for the joint names (what a path-abort event names).
  LoadError load(const TrajectoryView& trajectory, const double* accelerations, long long tag,
                 const double* path_tolerance_rad, const double* max_effort_nm, long long names_ref) {
    begin_law_call();
    const LoadError error = check(trajectory);
    if (error != LoadError::kNone) return error;
    joints_ = trajectory.joints;
    has_tolerance_ = path_tolerance_rad != nullptr;
    has_max_effort_ = max_effort_nm != nullptr;
    for (std::size_t joint = 0; joint < joints_; ++joint) {
      tolerance_[joint] = has_tolerance_ ? path_tolerance_rad[joint] : 0.0;
      max_effort_[joint] = has_max_effort_ ? max_effort_nm[joint] : 0.0;
      position_[joint] = 0.0;
      velocity_[joint] = 0.0;
      effort_[joint] = 0.0;
    }
    names_ref_ = names_ref;
    activate(Sampler::of(trajectory, accelerations, tag));
    loaded_ = true;
    return LoadError::kNone;
  }

  // Run `trajectory` from now: its t = 0 is the next tick. Accepted in any status (an abort included). A hard
  // switch, never blended; a pending submit was timed on the clock this restarts, so it is dropped.
  LoadError replace_input(const TrajectoryView& trajectory, const double* path_tolerance_rad,
                          const double* max_effort_nm) {
    return replace_input(trajectory, nullptr, 0, path_tolerance_rad, max_effort_nm, 0);
  }

  LoadError replace_input(const TrajectoryView& trajectory, const double* accelerations, long long tag,
                          const double* path_tolerance_rad, const double* max_effort_nm, long long names_ref) {
    const LoadError error = load(trajectory, accelerations, tag, path_tolerance_rad, max_effort_nm, names_ref);
    if (error != LoadError::kNone) return error;
    clock_.restart();
    ++active_input_;
    active_name_ = 0;
    if (has_pending_) {
      has_pending_ = false;
      emit(EventKind::kReplaced, pending_name_, Refusal::kNone, EventDetail::kDroppedByReplace);
    }
    return LoadError::kNone;
  }

  // How long a submitted trajectory is cross-faded in (s); 0 = switch exactly at its at_s.
  void set_blend_s(double blend_s) { blend_s_ = blend_s; }

  // What the caller wrote into the Python law's plain attributes, which its law reads: the active trajectory's
  // name (the done and aborted events carry it) and the status (a tick compares it, a timed submit refuses it).
  void set_active_name(long long name) { active_name_ = name; }
  void set_status(Status status) { status_ = status; }

  // One control tick. `measured_positions` (one per joint, the trajectory's order) is read only when a path
  // tolerance is set; it may be null otherwise. Returns false, changing nothing, on an invalid dt.
  bool tick(const double* measured_positions, double dt) {
    return tick_checked(measured_positions, dt, kStateReadable) >= 0;
  }

  // The active trajectory's tolerance windows (Python: `path_tolerance=` of the constructor and replace_input,
  // set right after the load that cleared them). A view: the rows stay the caller's.
  void set_windows(const WindowsView& windows) { windows_ = windows; }

  // tick() for a caller that reads the measured state in advance and may fail to (`state`: StateRead bits):
  // returns 0, or a TickError at the very point the Python law raises, with what came before it done.
  // With signals (`has_signals`), a dwell exit whose window holds the clock asks `condition` (amendment 14).
  int tick_checked(const double* measured_positions, double dt, int state, bool has_signals = false,
                   ConditionFn condition = nullptr, void* context = nullptr) {
    begin_law_call();
    if (!valid_dt(dt) || !loaded_) return kTickBadDt;
    switched_ = false;
    double time = clock_.advance(dt);
    if (has_pending_ && !switch_if_due(&time)) return kTickFault;
    if (exits_.count > 0 && has_signals && !hold_latched_ && condition != nullptr) {
      const int ended = exit_dwell(&time, condition, context);
      if (ended < 0) return ended;
    }
    const Status before = status_;
    const int commanded = command_at(time, measured_positions, state);
    if (commanded < 0) return commanded;  // WHY no report_end: the Python tick raised before reporting
    if (status_ != before) report_end();
    return 0;
  }

  // --- the next trajectory, handed over ahead of time (CONTRACT amendment 8) ---------------------------

  // Checks a submit and, when every check passes, makes it the pending trajectory (replacing the one
  // waiting). A refusal changes nothing but the event it adds. The order of the checks is the Python law's.
  bool submit(const SubmitRequest& request, SubmitResult* result) {
    begin_law_call();
    *result = SubmitResult{};
    const double clock = clock_.time();
    result->clock_s = clock;
    Refusal reason = Refusal::kNone;
    long long detail = request.detail_ref;
    if (request.has_at && status_ == Status::kAborted) {
      reason = Refusal::kAborted;
    } else if (request.trajectory == nullptr) {
      reason = Refusal::kBadTrajectory;
      detail = request.bad_ref;
    } else {
      const Sampler& candidate = *request.trajectory;
      JointVector position, velocity, effort;
      sample_held(candidate, 0.0, position.data(), velocity.data(), effort.data());  // what it commands at t = 0
      if (python_effects.fault != 0) return fault(result);  // numpy raised sampling it: nothing changes
      if (request.has_at) {
        const double at_s = request.at_s;
        // WHY the crossing tolerance: the switch counts a time within kCrossingToleranceS of the clock as crossed, so a submit for such a
        // time is due on this tick, not in the past (joint_trajectory.py's submit, tests/test_submit_at_the_clock_tie.py).
        if (!(at_s >= clock - kCrossingToleranceS) || at_s == std::numeric_limits<double>::infinity()) {
          reason = Refusal::kInThePast;
        } else {
          // WHY against the active trajectory alone (not the pending one): accepting this drops the pending
          // one, so the active trajectory, or its hold, is what the arm will be on at at_s.
          JointVector expected_position, expected_velocity, expected_effort;
          commanded_at(active_, fade_, 0, at_s, expected_position.data(), expected_velocity.data(),
                       expected_effort.data());
          if (python_effects.fault != 0) return fault(result);  // the Python's commanded_at raised: nothing changes
          const StartMismatch mismatch =
              start_mismatch(joints_, position.data(), velocity.data(), expected_position.data(),
                             expected_velocity.data(), request.continuity_tol_rad, request.continuity_tol_rad_s);
          if (python_effects.fault != 0) return fault(result);
          if (mismatch.found) {
            reason = mismatch.quantity == Quantity::kPosition ? Refusal::kDiscontinuousPosition
                                                              : Refusal::kDiscontinuousVelocity;
            fill(result, mismatch);
          }
        }
      }
      if (reason == Refusal::kNone && request.measured_mode != MeasuredMode::kNone) {
        if (request.measured_mode == MeasuredMode::kRaises) return deferred(result, 0);
        if (request.measured_mode == MeasuredMode::kUnreadable) {
          reason = Refusal::kStartFarFromMeasured;
          detail = request.text_ref;
        } else {
          const StartMismatch mismatch = start_mismatch(joints_, position.data(), nullptr, request.measured,
                                                        nullptr, request.start_tolerance_rad, nullptr);
          if (python_effects.fault != 0) return fault(result);
          if (mismatch.found) {
            reason = Refusal::kStartFarFromMeasured;
            fill(result, mismatch);
          }
        }
      }
      // Amendment 14, in the Python's order: the windows, then the dwell exits, each only once all else passed.
      if (reason == Refusal::kNone && request.windows_mode == ExtraMode::kRaises) return deferred(result, 1);
      if (reason == Refusal::kNone && request.windows_mode == ExtraMode::kRefused) {
        reason = Refusal::kBadTolerance;
        detail = request.windows_text;
      }
      if (reason == Refusal::kNone && request.exits_mode == ExtraMode::kRaises) return deferred(result, 2);
      if (reason == Refusal::kNone && request.exits_mode == ExtraMode::kRefused) {
        reason = Refusal::kBadDwellExit;
        detail = request.exits_text;
      }
    }
    if (reason != Refusal::kNone) {
      result->reason = static_cast<int>(reason);
      emit(EventKind::kRefused, request.name, reason, EventDetail::kText, -1, detail);
      return false;
    }
    if (has_pending_) {
      result->replaced = pending_name_;
      emit(EventKind::kReplaced, pending_name_, Refusal::kNone, EventDetail::kReplacedBy, -1, request.name);
    }
    has_pending_ = true;
    pending_ = *request.trajectory;
    pending_has_at_ = request.has_at;
    pending_at_s_ = request.at_s;
    pending_name_ = request.name;
    pending_windows_ = request.windows_mode == ExtraMode::kResolved ? request.windows : WindowsView{};
    pending_exits_ = request.exits_mode == ExtraMode::kResolved ? request.exits : ExitsView{};
    result->accepted = 1;
    return true;
  }

  // Drop the pending trajectory: true when there was one.
  bool cancel_pending() {
    begin_law_call();
    const bool had = has_pending_;
    has_pending_ = false;
    return had;
  }

  // What the controller will command at `at_s` on the active clock, as things stand (a query: changes
  // nothing): the pending trajectory from its switch time on, any blend mixed in, the hold after an abort.
  void predicted_state(double at_s, double* position, double* velocity, double* acceleration) const {
    begin_law_call();
    if (has_pending_) {
      const double switch_s = pending_has_at_ ? pending_at_s_ : clock_.time();
      if (at_s >= switch_s) {
        const FadeChain fade = fade_for_switch(switch_s);
        detail::predicted(pending_, fade, at_s - switch_s, position, velocity, acceleration);
        return;
      }
    }
    if (hold_latched_) {
      for (std::size_t joint = 0; joint < joints_; ++joint) {
        position[joint] = hold_[joint];
        velocity[joint] = 0.0;
        acceleration[joint] = 0.0;
      }
      return;
    }
    detail::predicted(active_, fade_, at_s, position, velocity, acceleration);
  }

  // `predicted_state` frozen at this instant (Python `prediction()`, amendment 14): writes what it reads into
  // `out`. Changes nothing; allocates nothing.
  void take_prediction(Prediction* out) const {
    out->clock_s = clock_.time();
    out->has_pending = has_pending_;
    out->pending_has_at = pending_has_at_;
    out->pending_at_s = pending_at_s_;
    out->pending = pending_;
    out->active = active_;
    out->fade = fade_;
    out->hold_latched = hold_latched_;
    out->hold = hold_;
    out->joints = joints_;
    out->blend_s = blend_s_;
  }

  // Seconds until the active trajectory is done (a blend still fading in included); 0 once done or aborted.
  double time_remaining_s() const {
    if (status_ != Status::kRunning) return 0.0;
    double end = active_.end_time;
    // WHY these comparisons and not std::max: Python's max keeps its first argument unless a later one is
    // greater, which decides -0.0 and NaN.
    if (fade_.depth > 0 && fade_.nodes[0].duration_s > end) end = fade_.nodes[0].duration_s;
    const double remaining = end - clock_.time();
    return (0.0 > remaining) ? 0.0 : remaining;
  }

  // Copies the events since the last call, oldest first, into `out` (room for `capacity`) and forgets them.
  std::size_t drain_events(Event* out, std::size_t capacity) {
    const std::size_t count = std::min(capacity, event_count_);
    for (std::size_t index = 0; index < count; ++index) out[index] = events_[(event_head_ + index) % kEventBacklog];
    event_head_ = 0;
    event_count_ = 0;
    return count;
  }

  // Every caller reference still held (names, texts), so the caller can forget the others.
  std::size_t live_refs(long long* out, std::size_t capacity) const {
    std::size_t count = 0;
    auto add = [&](long long ref) {
      if (count < capacity) out[count++] = ref;
    };
    add(active_name_);
    add(names_ref_);
    if (has_pending_) add(pending_name_);
    for (std::size_t index = 0; index < event_count_; ++index) {
      const Event& event = events_[(event_head_ + index) % kEventBacklog];
      add(event.name);
      add(event.ref);
    }
    return count;
  }

  // The tags of every trajectory still read (the active one, the pending one, the old sides of the fades).
  std::size_t live_tags(long long* out, std::size_t capacity) const {
    std::size_t count = 0;
    auto add = [&](long long tag) {
      if (count < capacity) out[count++] = tag;
    };
    add(active_.tag);
    if (has_pending_) add(pending_.tag);
    for (int index = 0; index < fade_.depth; ++index) add(fade_.nodes[static_cast<std::size_t>(index)].sampler.tag);
    return count;
  }

  // After the state was copied from another controller (a deep copy or an unpickle, through the C ABI): point
  // every sampler of trajectory `tag` at that trajectory's arrays in this process.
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
    point(pending_);
    for (FadeNode& node : fade_.nodes) point(node.sampler);
  }

  // The same for the rows of trajectory `tag`'s tolerance windows and dwell exits (amendment 14).
  void rebind_extras(long long tag, const double* windows, const double* exits) {
    if (active_.tag == tag) {
      windows_.rows = windows;
      exits_.rows = exits;
    }
    if (pending_.tag == tag) {
      pending_windows_.rows = windows;
      pending_exits_.rows = exits;
    }
  }

  // The command of the last tick, one value per joint in the trajectory's order.
  const double* position() const { return position_.data(); }
  const double* velocity() const { return velocity_.data(); }
  const double* feedforward_effort() const { return effort_.data(); }
  const double* max_effort() const { return has_max_effort_ ? max_effort_.data() : nullptr; }

  Status status() const { return status_; }
  bool loaded() const { return loaded_; }
  bool hold_latched() const { return hold_latched_; }
  bool switched() const { return switched_; }  // the last tick switched to the pending trajectory
  std::size_t joints() const { return joints_; }
  double clock_s() const { return clock_.time(); }
  double end_time() const { return active_.end_time; }
  int active_input() const { return active_input_; }
  long long active_name() const { return active_name_; }
  long long active_tag() const { return active_.tag; }
  bool has_pending() const { return has_pending_; }
  bool pending_has_at() const { return pending_has_at_; }
  double pending_at_s() const { return pending_at_s_; }
  long long pending_name() const { return pending_name_; }
  int fade_depth() const { return fade_.depth; }
  // Set when the path tolerance aborted: the joint furthest off the path and its error (rad).
  int worst_joint() const { return worst_joint_; }
  double worst_error() const { return worst_error_; }
  // ... the tolerance it broke there (rad) and the window it was in (-1: the config's tolerance).
  double worst_limit() const { return abort_limit_; }
  int abort_window() const { return abort_window_; }

 private:
  static LoadError check(const TrajectoryView& trajectory) {
    if (trajectory.samples == 0) return LoadError::kEmpty;
    // WHY no floor of one joint: the Python law runs a trajectory of zero joints (every command is empty).
    if (trajectory.joints > kMaxJoints) return LoadError::kTooManyJoints;
    if (trajectory.times == nullptr || (trajectory.positions == nullptr && trajectory.joints > 0)) {
      return LoadError::kMissingArray;
    }
    return LoadError::kNone;
  }

  // Python `_load` once its checks passed: a hard switch, nothing of the trajectory before it faded out.
  void activate(const Sampler& sampler) {
    active_ = sampler;
    hold_latched_ = false;
    fade_.depth = 0;
    windows_ = WindowsView{};  // windows and dwell exits belong to the trajectory they came with
    exits_ = ExitsView{};
    worst_joint_ = -1;
    worst_error_ = 0.0;
    abort_limit_ = 0.0;
    abort_window_ = -1;
    status_ = Status::kRunning;
  }

  static bool deferred(SubmitResult* result, int what) {
    result->reason = static_cast<int>(Refusal::kDeferredError);
    result->deferred = what;
    return false;
  }

  static bool fault(SubmitResult* result) {
    result->reason = static_cast<int>(Refusal::kFault);
    return false;
  }

  static void fill(SubmitResult* result, const StartMismatch& mismatch) {
    result->quantity = static_cast<int>(mismatch.quantity);
    result->joint = mismatch.joint;
    result->error = mismatch.error;
    result->tolerance = mismatch.tolerance;
  }

  // The cross-fade a switch at `switch_s` begins: none for the exact switch and after an abort.
  FadeChain fade_for_switch(double switch_s) const {
    return detail::fade_for_switch(active_, fade_, switch_s, blend_s_, hold_latched_);
  }

  // Switch to the pending trajectory on the tick whose clock crosses its at_s; `time` becomes the time to sample
  // at. False, changing nothing, where the Python law raises (the fade it begins sampled at a NaN time).
  bool switch_if_due(double* time) {
    double switch_s = *time;
    double late_s = 0.0;
    if (pending_has_at_) {
      if (!overshoot_s(*time, pending_at_s_, &late_s)) return true;
      switch_s = pending_at_s_;
    }
    const FadeChain fade = fade_for_switch(switch_s);
    if (python_effects.fault != 0) return false;
    has_pending_ = false;
    activate(pending_);
    fade_ = fade;
    windows_ = pending_windows_;  // on the new trajectory's clock, which starts here
    exits_ = pending_exits_;
    // WHY the overshoot and not 0 (ARCHITECTURE D3): the trajectory's t = 0 is at_s, not the tick that
    // noticed, so the switch costs no timing error. From here the clock is the new trajectory's.
    clock_.set_time(late_s);
    ++active_input_;
    active_name_ = pending_name_;
    switched_ = true;
    emit(EventKind::kActivated, pending_name_, Refusal::kNone, EventDetail::kActivated, -1, 0, late_s);
    *time = late_s;
    return true;
  }

  // Python `_exit_dwell`: jump the clock to the end of the dwell it is in when that dwell's condition holds;
  // capped at a pending switch time inside the span (that trajectory must start at its own t = 0). Returns 0, or
  // the TickError where the Python's raises (the condition, or the switch's fade).
  int exit_dwell(double* time, ConditionFn condition, void* context) {
    const double now = *time;
    for (std::size_t index = 0; index < exits_.count; ++index) {
      const double start_s = exits_.rows[2 * index];
      const double end_s = exits_.rows[2 * index + 1];
      if (!(start_s - 1e-9 <= now && now < end_s - 1e-9)) continue;
      long long text = 0;
      int holds = 0;
      {
        const EffectsShield shield;  // whatever the caller does in it leaves this call's fault as it was
        holds = condition(context, active_.tag, static_cast<long long>(index), &text);
      }
      if (holds < 0) return kTickConditionRaised;
      if (holds == 0) continue;
      double target = end_s;
      if (has_pending_ && pending_has_at_ && now < pending_at_s_ && pending_at_s_ < target) target = pending_at_s_;
      emit(EventKind::kDwellEnded, active_name_, Refusal::kNone, EventDetail::kDwellEnded, -1, text, now, target);
      clock_.set_time(target);
      if (has_pending_ && !switch_if_due(&target)) return kTickFault;
      *time = target;
      return 0;
    }
    return 0;
  }

  // Python `_command_at`: the hold, or the trajectory there with its end at rest and a fade mixed in, then
  // the path-tolerance guard on the reference actually commanded.
  // Returns 0, or the TickError where the Python's _command_at raises (what came before it done, as Python's).
  int command_at(double time, const double* measured, int state) {
    if (hold_latched_) {
      if ((state & kStateCheckOk) == 0) return kTickStateCheck;  // Python checks the state, then returns the hold
      for (std::size_t joint = 0; joint < joints_; ++joint) {
        position_[joint] = hold_[joint];
        velocity_[joint] = 0.0;
        effort_[joint] = 0.0;
      }
      return 0;
    }
    active_.sample(time, position_.data(), velocity_.data(), effort_.data());
    if (python_effects.fault != 0) return kTickFault;
    if (fade_.depth > 0 && time >= fade_.nodes[0].duration_s) fade_.depth = 0;  // faded in
    if (time + kEndToleranceS >= active_.end_time) {
      // WHY at rest: the hold after the end must not carry the last sample's velocity into the board's PD.
      for (std::size_t joint = 0; joint < joints_; ++joint) velocity_[joint] = 0.0;
      if (status_ == Status::kRunning && fade_.depth == 0) status_ = Status::kDone;  // not while it fades
    }
    if (fade_.depth > 0) {
      fade_mix(fade_, 0, time, position_.data(), velocity_.data(), effort_.data());
      if (python_effects.fault != 0) return kTickFault;
    }
    const double* tolerance = has_tolerance_ ? tolerance_.data() : nullptr;
    int window = -1;
    if (windows_.count > 0 && time + kEndToleranceS < active_.end_time) {
      // WHY (Zach, 2026-12-03): a grasp-phase deviation is not a fault. The first window holding t replaces the
      // config's tolerance; the hold after the end is back on the config's.
      for (std::size_t index = 0; index < windows_.count; ++index) {
        const double* row = windows_.rows + index * windows_.stride;
        if (row[0] <= time && time < row[1]) {
          tolerance = row[2] != 0.0 ? row + 3 : nullptr;
          window = static_cast<int>(index);
          break;
        }
      }
    }
    if (tolerance != nullptr) {
      if ((state & kStatePositionsOk) == 0) return (state & kStateCheckOk) != 0 ? kTickStatePositions : kTickStateCheck;
      return guard(measured, state, tolerance, window);
    } else if ((state & kStateCheckOk) == 0) {
      return kTickStateCheck;
    }
    return 0;
  }

  // Path tolerance: any joint off the path (or a NaN measurement) aborts and latches the hold. Returns 0, or the
  // TickError where the Python's raises: numpy in the subtraction (nothing aborted), or the hold it cannot build
  // (aborted, no hold, no event).
  int guard(const double* measured, int state, const double* tolerance, int window) {
    JointVector error{};
    std::array<bool, kMaxJoints> off_path{};
    bool any_off = false;
    unsigned flags = 0;
    for (std::size_t joint = 0; joint < joints_; ++joint) {
      const double difference = position_[joint] - measured[joint];
      flags |= np_flags(position_[joint], measured[joint], difference);
      error[joint] = std::fabs(difference);
      off_path[joint] = !(error[joint] <= tolerance[joint]);  // a NaN measurement counts as off the path
      any_off = any_off || off_path[joint];
    }
    report_numpy(kSitePathGuard, kNpSubtract, flags);  // np.abs(position - measured)
    if (python_effects.fault != 0) return kTickFault;
    if (!any_off) return 0;
    const int worst = worst_of(joints_, error.data(), off_path.data());
    worst_joint_ = worst;
    worst_error_ = error[static_cast<std::size_t>(worst)];
    abort_limit_ = tolerance[static_cast<std::size_t>(worst)];
    abort_window_ = window;
    status_ = Status::kAborted;
    // WHY before the hold: the Python's _abort sets status and message, then builds the hold's ServoCommand.
    if ((state & kStateHoldRaises) != 0) return kTickHoldRaises;
    // WHY latched once, not re-read each tick: re-latching at the measured (sagging) pose walks the arm down
    // one sag per tick (bam_homing H3). Feed-forward 0 as bam_controllers v1's fault hold.
    for (std::size_t joint = 0; joint < joints_; ++joint) {
      hold_[joint] = measured[joint];
      position_[joint] = measured[joint];
      velocity_[joint] = 0.0;
      effort_[joint] = 0.0;
    }
    hold_latched_ = true;
    return 0;
  }

  // This tick the active trajectory went done or aborted: say so, once.
  void report_end() {
    if (status_ == Status::kDone) {
      emit(EventKind::kDone, active_name_, Refusal::kNone, EventDetail::kDone, -1, 0, active_.end_time);
    } else if (status_ == Status::kAborted) {
      emit(EventKind::kAborted, active_name_, Refusal::kNone, EventDetail::kPathAbort, worst_joint_, names_ref_,
           worst_error_, abort_limit_, abort_window_);
      if (has_pending_) {
        // WHY dropped: it was timed on a trajectory the arm has left; switching later would pull the arm off
        // its hold with nobody deciding to.
        has_pending_ = false;
        emit(EventKind::kRefused, pending_name_, Refusal::kAborted, EventDetail::kAbortedBeforeSwitch);
      }
    }
  }

  void emit(EventKind kind, long long name, Refusal reason, EventDetail detail, int joint = -1, long long ref = 0,
            double value = 0.0, double limit = 0.0, int window = -1) {
    Event event;
    event.kind = static_cast<int>(kind);
    event.reason = static_cast<int>(reason);
    event.detail = static_cast<int>(detail);
    event.joint = joint;
    event.name = name;
    event.ref = ref;
    event.clock_s = clock_.time();
    event.value = value;
    event.limit = limit;
    event.window = window;
    if (event_count_ < kEventBacklog) {
      events_[(event_head_ + event_count_) % kEventBacklog] = event;
      ++event_count_;
    } else {  // full: the oldest goes
      events_[event_head_] = event;
      event_head_ = (event_head_ + 1) % kEventBacklog;
    }
  }

  Sampler active_{};
  std::size_t joints_ = 0;
  TrajectoryClock clock_{};
  Status status_ = Status::kRunning;
  bool loaded_ = false;
  bool has_tolerance_ = false;
  bool has_max_effort_ = false;
  bool hold_latched_ = false;
  bool switched_ = false;
  int active_input_ = 0;
  int worst_joint_ = -1;
  double worst_error_ = 0.0;
  double abort_limit_ = 0.0;
  int abort_window_ = -1;
  double blend_s_ = 0.0;
  long long active_name_ = 0;
  long long names_ref_ = 0;
  JointVector tolerance_{};
  JointVector max_effort_{};
  JointVector position_{};
  JointVector velocity_{};
  JointVector effort_{};
  JointVector hold_{};
  FadeChain fade_{};
  bool has_pending_ = false;
  bool pending_has_at_ = false;
  double pending_at_s_ = 0.0;
  long long pending_name_ = 0;
  Sampler pending_{};
  WindowsView windows_{};
  ExitsView exits_{};
  WindowsView pending_windows_{};
  ExitsView pending_exits_{};
  std::array<Event, kEventBacklog> events_{};
  std::size_t event_head_ = 0;
  std::size_t event_count_ = 0;
};

}  // namespace robot_controllers
