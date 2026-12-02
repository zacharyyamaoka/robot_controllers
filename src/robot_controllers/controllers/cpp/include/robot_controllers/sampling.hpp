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
// range, a float division by zero or a float power that overflows), and every numpy operation that raises a
// floating-point flag, handed as it happens to the adapters' sink (`numpy_sink`), which warns or raises as numpy
// would; a raise there stops the law at that operation, as it stops the Python law (CONTRACT amendment 12). A C++
// caller that does not care (the bam_ws moteus node) installs no sink and pays a few comparisons per operation.
#pragma once

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
  kNumpy = 4,         // a numpy operation the caller's numpy error state made raise (the sink said so)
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

// The line of the Python law a numpy call is on: numpy warns from the law's own line, and Python's warning
// filters ("default", "module", "once") count warnings per line, so the adapter warns from that line too.
enum NumpySite : unsigned {
  kSiteSamplePosition = 0,     // _sampling.py: position = keep * positions[lower] + weight * positions[upper]
  kSiteSampleSlope = 1,        //   velocity = (positions[upper] - positions[lower]) / span
  kSiteSampleVelocity = 2,     //   velocity = keep * velocities[lower] + weight * velocities[upper]
  kSiteSampleEffort = 3,       //   keep * effort[lower] + weight * effort[upper]
  kSiteAccelWeight = 4,        // _switching.py acceleration_at: weight = (time - times[lower]) / (...)
  kSiteAccelBlend = 5,         //   (1.0 - weight) * accelerations[lower] + weight * accelerations[lower + 1]
  kSiteAccelSpan = 6,          //   span = times[lower + 1] - times[lower]
  kSiteAccelSlope = 7,         //   (velocities[lower + 1] - velocities[lower]) / span
  kSiteFadeShift = 8,          // Fade.old: position + self.shift[0], effort + self.shift[1]
  kSiteMixPosition = 9,        // Fade.mix: keep * old_position + weight * position
  kSiteMixVelocity = 10,       //   keep * old_velocity + weight * velocity + (slope / d) * (position - old)
  kSiteMixEffort = 11,         //   keep * old_effort + weight * effort
  kSiteStartMismatch = 12,     // start_mismatch: error = np.abs(start - expected)
  kSiteFadeFromShift = 13,     // fade_from: shift=(position - kept_position, effort - kept_effort)
  kSiteFadeAccelKept = 14,     // acceleration_commanded_at: (1.0 - weight) * old_acceleration (and the adds)
  kSiteFadeAccelWeighted = 15, //   + weight * acceleration
  kSiteFadeAccelRate = 16,     //   + 2.0 * (slope / d) * (velocity - old_velocity)
  kSiteFadeAccelBend = 17,     //   + (curvature / d**2) * (position - old_position)
  kSitePathGuard = 18,         // joint_trajectory.py _command_at: error = np.abs(position - measured)
};

// What numpy does with a ufunc call that raised floating-point flags is the caller's (numpy.errstate, the
// warning filters): the Python adapters install a sink that does exactly that, as the call happens, and
// answers nonzero when it raised. The law then stops where the Python law stops: a raise inside a numpy call
// is a fault like any other. Per library (the adapters set it once); called only inside an EffectsCall.
using NumpySink = int (*)(unsigned site, unsigned op, unsigned flags);
inline NumpySink numpy_sink = nullptr;

// Per thread: where the Python law would have raised in the call in progress.
struct PythonEffects {
  int fault = 0;           // Fault
  double fault_value = 0;  // kIndex: the time; kZeroDivision / kOverflow: the fade's duration (s)
  bool sink_on = false;    // an adapter's call (EffectsCall) is in progress: numpy calls go to numpy_sink
};

inline thread_local PythonEffects python_effects{};

inline void report_fault(Fault fault, double value) {
  PythonEffects& effects = python_effects;
  if (effects.fault != 0) return;
  effects.fault = static_cast<int>(fault);
  effects.fault_value = value;
}

// A numpy call that raised `flags`. WHY nothing after a fault: the Python law stopped at it, so the numpy calls
// after it never happened.
inline void report_numpy(unsigned site, unsigned op, unsigned flags) {
  if (flags == 0) return;
  PythonEffects& effects = python_effects;
  if (effects.fault != 0 || !effects.sink_on) return;
  const NumpySink sink = numpy_sink;
  if (sink != nullptr && sink(site, op, flags) != 0) report_fault(Fault::kNumpy, 0.0);
}

// Every public call of a law begins here: where an earlier call (a prediction at NaN) would have raised is not
// this call's. WHY: the fault is a thread_local; left set it would stop every later tick on the thread.
inline void begin_law_call() {
  python_effects.fault = 0;
  python_effects.fault_value = 0.0;
}

// Around a callback into the caller (a guard, a trigger's payload): whatever the caller does in it (another
// controller's calls, through the header) leaves this call's fault as it was.
class EffectsShield {
 public:
  EffectsShield() : saved_(python_effects) {}
  EffectsShield(const EffectsShield&) = delete;
  EffectsShield& operator=(const EffectsShield&) = delete;
  ~EffectsShield() { python_effects = saved_; }

 private:
  PythonEffects saved_;
};

namespace detail {

inline bool is_signaling(double value) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof bits);
  return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL && (bits & 0x000fffffffffffffULL) != 0 &&
         (bits & 0x0008000000000000ULL) == 0;
}

inline unsigned nan_flags(double a, double b) {
  // A NaN result: invalid when an operand is a signaling NaN (the FPU raises it for any), or when no operand
  // was a NaN (inf - inf, 0 * inf, 0 / 0); a quiet NaN passing through raises nothing.
  if (is_signaling(a) || is_signaling(b)) return kNpInvalid;
  return (std::isnan(a) || std::isnan(b)) ? 0u : static_cast<unsigned>(kNpInvalid);
}

// The FPU's own flags for one operation (0 add, 1 subtract, 2 multiply, 3 divide), as numpy reads them. Only
// for a tiny result, where underflow depends on whether it was exact: rare, so a slow path is fine.
// WHY volatile: the operation must happen between clearing and reading the flags; the caller's flags are put
// back.
#if defined(__GNUC__)
__attribute__((noinline))
#endif
inline unsigned hardware_flags(int operation, double a, double b) {
  std::fexcept_t saved;
  std::fegetexceptflag(&saved, FE_ALL_EXCEPT);
  std::feclearexcept(FE_ALL_EXCEPT);
  volatile double left = a;
  volatile double right = b;
  double result;
  switch (operation) {
    case 0: result = left + right; break;
    case 1: result = left - right; break;
    case 2: result = left * right; break;
    default: result = left / right; break;
  }
  volatile double kept = result;
  (void)kept;
  const int raised = std::fetestexcept(FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INVALID);
  std::fesetexceptflag(&saved, FE_ALL_EXCEPT);
  unsigned flags = 0;
  if (raised & FE_DIVBYZERO) flags |= kNpDivideByZero;
  if (raised & FE_OVERFLOW) flags |= kNpOverflow;
  if (raised & FE_UNDERFLOW) flags |= kNpUnderflow;
  if (raised & FE_INVALID) flags |= kNpInvalid;
  return flags;
}

}  // namespace detail

// The flags IEEE raises for r = a + b or a - b, as numpy reports them. A finite sum never raised anything (a
// tiny one is exact: no underflow); an infinite one of finite operands overflowed.
inline unsigned np_flags(double a, double b, double r) {
  if (std::isfinite(r)) return 0;
  if (std::isnan(r)) return detail::nan_flags(a, b);
  return (std::isfinite(a) && std::isfinite(b)) ? static_cast<unsigned>(kNpOverflow) : 0u;
}

// ... for r = a * b: a product in the normal range raised nothing; a tiny one underflowed if it was inexact.
inline unsigned np_mul_flags(double a, double b, double r) {
  const double magnitude = std::fabs(r);
  if (magnitude > std::numeric_limits<double>::min() && magnitude <= std::numeric_limits<double>::max()) return 0;
  if (std::isnan(r)) return detail::nan_flags(a, b);
  if (std::isinf(r)) return (std::isfinite(a) && std::isfinite(b)) ? static_cast<unsigned>(kNpOverflow) : 0u;
  if (r == 0.0 && (a == 0.0 || b == 0.0)) return 0;  // a zero factor: exact
  return detail::hardware_flags(2, a, b);
}

// ... and for r = a / b: x / 0 is a division by zero (0 / 0 and inf / inf are invalid, inf / 0 raises nothing).
inline unsigned np_div_flags(double a, double b, double r) {
  const double magnitude = std::fabs(r);
  if (magnitude > std::numeric_limits<double>::min() && magnitude <= std::numeric_limits<double>::max()) return 0;
  if (std::isnan(r)) return detail::nan_flags(a, b);
  if (std::isinf(r)) {
    if (b == 0.0) return std::isfinite(a) ? static_cast<unsigned>(kNpDivideByZero) : 0u;
    return (std::isfinite(a) && std::isfinite(b)) ? static_cast<unsigned>(kNpOverflow) : 0u;
  }
  if (r == 0.0 && (a == 0.0 || std::isinf(b))) return 0;  // exact
  return detail::hardware_flags(3, a, b);
}

// out = keep * low + weight * high, as numpy evaluates it: two multiplies, then the add (three ufunc calls).
inline void np_blend(unsigned site, std::size_t count, double keep, const double* low, double weight,
                     const double* high, double* out) {
  unsigned first = 0, second = 0, sum = 0;
  for (std::size_t index = 0; index < count; ++index) {
    const double kept = keep * low[index];
    const double weighted = weight * high[index];
    const double total = kept + weighted;
    first |= np_mul_flags(keep, low[index], kept);
    second |= np_mul_flags(weight, high[index], weighted);
    sum |= np_flags(kept, weighted, total);
    out[index] = total;
  }
  report_numpy(site, kNpMultiply, first);
  report_numpy(site, kNpMultiply, second);
  report_numpy(site, kNpAdd, sum);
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
    np_blend(kSiteSamplePosition, joints, keep, positions_lower, weight, positions_upper, position);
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
      report_numpy(kSiteSampleSlope, kNpSubtract, difference_flags);
      report_numpy(kSiteSampleSlope, kNpDivide, quotient_flags);
    } else {
      np_blend(kSiteSampleVelocity, joints, keep, view.velocities + lower * joints, weight, view.velocities + upper * joints, velocity);
    }
    if (view.effort == nullptr) {
      for (std::size_t joint = 0; joint < joints; ++joint) effort[joint] = 0.0;
    } else {
      np_blend(kSiteSampleEffort, joints, keep, view.effort + lower * joints, weight, view.effort + upper * joints, effort);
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

// What a C ABI call hands back of `python_effects`: where the Python law raised in this call. WHY `count` and
// `entries` stay (always 0 now; numpy calls go to the sink as they happen): the layout the adapters check.
struct EffectsOut {
  static constexpr int kCapacity = 512;
  int fault = 0;
  int fault_at = 0;
  double fault_value = 0.0;
  int count = 0;
  int pad = 0;
  unsigned short entries[kCapacity] = {};
};

// RAII for a C ABI entry point of the adapters: the call starts with no fault and with numpy calls going to
// the sink, and the caller's (an outer call in progress on this thread, e.g. the tick whose guard called this)
// is put back when it ends.
class EffectsCall {
 public:
  EffectsCall() : saved_(python_effects) {
    PythonEffects& effects = python_effects;
    effects.fault = 0;
    effects.fault_value = 0.0;
    effects.sink_on = numpy_sink != nullptr;
  }
  EffectsCall(const EffectsCall&) = delete;
  EffectsCall& operator=(const EffectsCall&) = delete;

  // True when this call raised.
  bool any() const { return python_effects.fault != 0; }

  void write(EffectsOut* out) const {
    if (out == nullptr) return;
    const PythonEffects& effects = python_effects;
    out->fault = effects.fault;
    out->fault_value = effects.fault_value;
    out->fault_at = 0;
    out->count = 0;
  }

  ~EffectsCall() { python_effects = saved_; }

 private:
  PythonEffects saved_;
};

}  // namespace robot_controllers
