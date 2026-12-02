// robot_controllers: what the trajectory controllers share, in C++17 (controllers/_sampling.py).
//
// A non-owning view of one robot_msgs JointTrajectory, the time-driven sampler over it (linear between
// samples, the ends held), and the clock. Header-only and allocation-free: everything here runs inside a
// real-time tick.
//
// WHY `(1 - w) * a + w * b` with -ffp-contract=off: it is the Python sampler's form, and both endpoints come
// back bit-exact; a fused multiply-add would round differently and break parity with the reference law.
//
// What the Python law does beside its numbers (`PythonEffects`, below): where it would raise (an index out of
// range, a float division by zero or a float power that overflows) and which numpy operations would warn
// (overflow, invalid value, divide by zero). The C++ law computes on and records them; the Python adapters
// raise and warn from the record, so the twin raises and warns exactly where the reference does. A C++ caller
// that does not care (the bam_ws moteus node) never reads it.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace robot_controllers {

// A clock this close to the trajectory's end counts as at the end (summed dts carry float round-off).
inline constexpr double kEndToleranceS = 1e-9;

// The most joints any law here holds: storage is fixed capacity so a tick never allocates.
inline constexpr std::size_t kMaxTrajectoryJoints = 64;

using JointVector = std::array<double, kMaxTrajectoryJoints>;

// --- what the Python law does beside its numbers -------------------------------------------------------------

// Where the Python law raises: the first one wins (Python stops there).
enum class Fault : int {
  kNone = 0,
  kIndex = 1,         // bisect_right(times, nan) runs off the end: IndexError('list index out of range')
  kZeroDivision = 2,  // `curvature / duration**2` with the square underflowed to 0: ZeroDivisionError
  kOverflow = 3,      // `duration**2` past the largest double: OverflowError (the float power)
};

// The numpy ufunc an operation is (numpy names its warnings after it); a Python float op never warns.
enum NumpyOp : unsigned {
  kNpAdd = 0,
  kNpSubtract = 1,
  kNpMultiply = 2,
  kNpDivide = 3,
  kNpScalarAdd = 4,  // numpy float64 scalars (numpy 2 says "scalar subtract" etc.)
  kNpScalarSubtract = 5,
  kNpScalarMultiply = 6,
  kNpScalarDivide = 7,
};

// numpy's floating-point error kinds, in the order numpy reports them for one ufunc call.
enum NumpyFlag : unsigned { kNpDivideByZero = 1, kNpOverflow = 2, kNpUnderflow = 4, kNpInvalid = 8 };

// Per thread: the effects recorded since the C ABI call began (see EffectsCall in the shims).
struct PythonEffects {
  static constexpr int kCapacity = 512;
  int fault = 0;           // Fault
  int fault_at = 0;        // how many entries were recorded when it faulted (Python warned those, then raised)
  double fault_value = 0;  // kIndex: the time; kZeroDivision / kOverflow: the fade's duration (s)
  int count = 0;
  unsigned short entries[kCapacity] = {};  // (NumpyOp << 8) | NumpyFlag bits, one per ufunc call that flagged
};

inline thread_local PythonEffects python_effects{};

inline void report_fault(Fault fault, double value) {
  PythonEffects& effects = python_effects;
  if (effects.fault != 0) return;
  effects.fault = static_cast<int>(fault);
  effects.fault_value = value;
  effects.fault_at = effects.count;
}

inline void report_numpy(unsigned op, unsigned flags) {
  if (flags == 0) return;
  PythonEffects& effects = python_effects;
  if (effects.count < PythonEffects::kCapacity) {
    effects.entries[effects.count++] = static_cast<unsigned short>((op << 8) | flags);
  }
}

// The flags IEEE raises for r = a + b, a - b or a * b, as numpy reports them (underflow is not tracked: numpy
// ignores it by default). An infinite result of finite operands overflowed; a NaN of non-NaN operands is invalid.
inline unsigned np_flags(double a, double b, double r) {
  if (std::isfinite(r)) return 0;
  if (std::isnan(r)) return (std::isnan(a) || std::isnan(b)) ? 0u : static_cast<unsigned>(kNpInvalid);
  return (std::isfinite(a) && std::isfinite(b)) ? static_cast<unsigned>(kNpOverflow) : 0u;
}

// ... and for r = a / b: x / 0 is a division by zero (0 / 0 and inf / inf are invalid, inf / 0 raises nothing).
inline unsigned np_div_flags(double a, double b, double r) {
  if (std::isfinite(r)) return 0;
  if (std::isnan(r)) return (std::isnan(a) || std::isnan(b)) ? 0u : static_cast<unsigned>(kNpInvalid);
  if (b == 0.0) return std::isfinite(a) ? static_cast<unsigned>(kNpDivideByZero) : 0u;
  return (std::isfinite(a) && std::isfinite(b)) ? static_cast<unsigned>(kNpOverflow) : 0u;
}

// out = keep * low + weight * high, as numpy evaluates it: two multiplies, then the add (three ufunc calls).
inline void np_blend(std::size_t count, double keep, const double* low, double weight, const double* high,
                     double* out) {
  unsigned first = 0, second = 0, sum = 0;
  for (std::size_t index = 0; index < count; ++index) {
    const double kept = keep * low[index];
    const double weighted = weight * high[index];
    const double total = kept + weighted;
    first |= np_flags(keep, low[index], kept);
    second |= np_flags(weight, high[index], weighted);
    sum |= np_flags(kept, weighted, total);
    out[index] = total;
  }
  report_numpy(kNpMultiply, first);
  report_numpy(kNpMultiply, second);
  report_numpy(kNpAdd, sum);
}

// --- the trajectory -----------------------------------------------------------------------------------------------

// One robot_msgs JointTrajectory, not owned: `times` has `samples` entries; each per-sample block is
// `samples * joints` doubles, sample-major (robot_msgs' (N, J) C-order array, `positions.ravel()`).
// `velocities` and `effort` may be null (absent); the caller keeps every array alive while it is loaded.
struct TrajectoryView {
  const double* times = nullptr;
  const double* positions = nullptr;
  const double* velocities = nullptr;
  const double* effort = nullptr;
  std::size_t samples = 0;
  std::size_t joints = 0;
};

// TrajectorySampler: one trajectory sampled at a time on its own `t` axis, the first and last samples held
// outside it. `accelerations` (may be null) is read only by `acceleration_at`; `tag` is the caller's handle
// on the trajectory (the Python adapter keeps the arrays alive by it).
struct Sampler {
  TrajectoryView view{};
  const double* accelerations = nullptr;
  long long tag = 0;
  double start_time = 0.0;
  double end_time = 0.0;

  static Sampler of(const TrajectoryView& view, const double* accelerations, long long tag) {
    Sampler sampler;
    sampler.view = view;
    sampler.accelerations = accelerations;
    sampler.tag = tag;
    sampler.start_time = view.times[0];
    sampler.end_time = view.times[view.samples - 1];
    return sampler;
  }

  std::size_t joints() const { return view.joints; }

  // TrajectorySampler.sample(time) -> (position, velocity, effort), each `joints()` long.
  void sample(double time, double* position, double* velocity, double* effort) const {
    const std::size_t samples = view.samples;
    const std::size_t joints = view.joints;
    if (time >= end_time || samples == 1) {
      row(samples - 1, position, velocity, effort);
      return;
    }
    if (time < start_time) {
      row(0, position, velocity, effort);
      return;
    }
    // start <= time < end, so lower is in [0, N - 2]: Python's bisect_right(times, time) - 1.
    const double* times = view.times;
    std::size_t lower = static_cast<std::size_t>(std::upper_bound(times, times + samples, time) - times) - 1;
    if (lower > samples - 2) {
      // WHY a fault: a NaN time is the one way past the bracket, and there Python's bisect_right returns
      // len(times) and times[upper] raises IndexError. Clamped so nothing is read out of bounds; the adapter
      // raises the IndexError.
      report_fault(Fault::kIndex, time);
      lower = samples - 2;
    }
    const std::size_t upper = lower + 1;
    // WHY plain doubles here (no numpy report): the sampler's times are a Python list of floats.
    const double span = times[upper] - times[lower];
    const double weight = (time - times[lower]) / span;
    const double keep = 1.0 - weight;
    const double* positions_lower = view.positions + lower * joints;
    const double* positions_upper = view.positions + upper * joints;
    np_blend(joints, keep, positions_lower, weight, positions_upper, position);
    if (view.velocities == nullptr) {
      // WHY the segment slope, not zero: a zero velocity target makes the board's damping brake the motion.
      unsigned difference_flags = 0, quotient_flags = 0;
      for (std::size_t joint = 0; joint < joints; ++joint) {
        const double difference = positions_upper[joint] - positions_lower[joint];
        const double slope = difference / span;
        difference_flags |= np_flags(positions_upper[joint], positions_lower[joint], difference);
        quotient_flags |= np_div_flags(difference, span, slope);
        velocity[joint] = slope;
      }
      report_numpy(kNpSubtract, difference_flags);
      report_numpy(kNpDivide, quotient_flags);
    } else {
      np_blend(joints, keep, view.velocities + lower * joints, weight, view.velocities + upper * joints, velocity);
    }
    if (view.effort == nullptr) {
      for (std::size_t joint = 0; joint < joints; ++joint) effort[joint] = 0.0;
    } else {
      np_blend(joints, keep, view.effort + lower * joints, weight, view.effort + upper * joints, effort);
    }
  }

 private:
  void row(std::size_t index, double* position, double* velocity, double* effort) const {
    const std::size_t joints = view.joints;
    const double* source = view.positions + index * joints;
    for (std::size_t joint = 0; joint < joints; ++joint) position[joint] = source[joint];
    if (view.velocities != nullptr) {
      source = view.velocities + index * joints;
      for (std::size_t joint = 0; joint < joints; ++joint) velocity[joint] = source[joint];
    } else {
      for (std::size_t joint = 0; joint < joints; ++joint) velocity[joint] = 0.0;
    }
    if (view.effort != nullptr) {
      source = view.effort + index * joints;
      for (std::size_t joint = 0; joint < joints; ++joint) effort[joint] = source[joint];
    } else {
      for (std::size_t joint = 0; joint < joints; ++joint) effort[joint] = 0.0;
    }
  }
};

// Time since the active input began (s). Each tick adds its measured dt, except the first tick after an
// input arrives, which samples t = 0 (CONTRACT amendment 1.6: that dt elapsed before the input began).
class TrajectoryClock {
 public:
  void restart() {
    time_ = 0.0;
    fresh_ = true;
  }

  double advance(double dt) {
    if (fresh_) {
      fresh_ = false;
    } else {
      time_ += dt;
    }
    return time_;
  }

  double time() const { return time_; }

  // A switch carries the overshoot past its switch time onto the new trajectory's clock (CONTRACT
  // amendment 8): the clock is set, and stays not fresh.
  void set_time(double time) { time_ = time; }

 private:
  double time_ = 0.0;
  bool fresh_ = true;
};

// The measured period must be finite and not negative (NaN fails `>=`).
inline bool valid_dt(double dt) { return dt >= 0.0 && dt != std::numeric_limits<double>::infinity(); }

// What a C ABI call hands back of `python_effects`: the effects of this call alone (nested calls, e.g. a guard
// that predicts on another controller mid-tick, report their own).
struct EffectsOut {
  int fault = 0;
  int fault_at = 0;
  double fault_value = 0.0;
  int count = 0;
  int pad = 0;
  unsigned short entries[PythonEffects::kCapacity] = {};
};

// RAII for a C ABI entry point: the effects recorded inside it start empty, and the caller's (an outer call in
// progress on this thread) are put back when it ends.
class EffectsCall {
 public:
  EffectsCall() {
    PythonEffects& effects = python_effects;
    base_ = effects.count;
    fault_ = effects.fault;
    fault_at_ = effects.fault_at;
    fault_value_ = effects.fault_value;
    effects.fault = 0;
  }
  EffectsCall(const EffectsCall&) = delete;
  EffectsCall& operator=(const EffectsCall&) = delete;

  // True when this call recorded anything.
  bool any() const { return python_effects.fault != 0 || python_effects.count > base_; }

  void write(EffectsOut* out) const {
    if (out == nullptr) return;
    const PythonEffects& effects = python_effects;
    out->fault = effects.fault;
    out->fault_value = effects.fault_value;
    out->fault_at = effects.fault != 0 ? effects.fault_at - base_ : 0;
    out->count = effects.count - base_;
    for (int index = 0; index < out->count; ++index) out->entries[index] = effects.entries[base_ + index];
  }

  ~EffectsCall() {
    PythonEffects& effects = python_effects;
    effects.count = base_;
    effects.fault = fault_;
    effects.fault_at = fault_at_;
    effects.fault_value = fault_value_;
  }

 private:
  int base_ = 0;
  int fault_ = 0;
  int fault_at_ = 0;
  double fault_value_ = 0.0;
};

}  // namespace robot_controllers
