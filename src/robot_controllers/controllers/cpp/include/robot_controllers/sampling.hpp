// robot_controllers: what the trajectory controllers share, in C++17 (controllers/_sampling.py).
//
// A non-owning view of one robot_msgs JointTrajectory, the time-driven sampler over it (linear between
// samples, the ends held), and the clock. Header-only and allocation-free: everything here runs inside a
// real-time tick.
//
// WHY `(1 - w) * a + w * b` with -ffp-contract=off: it is the Python sampler's form, and both endpoints come
// back bit-exact; a fused multiply-add would round differently and break parity with the reference law.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace robot_controllers {

// A clock this close to the trajectory's end counts as at the end (summed dts carry float round-off).
inline constexpr double kEndToleranceS = 1e-9;

// The most joints any law here holds: storage is fixed capacity so a tick never allocates.
inline constexpr std::size_t kMaxTrajectoryJoints = 64;

using JointVector = std::array<double, kMaxTrajectoryJoints>;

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
    // A NaN time is the one way past the bracket (Python raises IndexError there); clamped, never read out
    // of bounds. No scenario samples at NaN: the clock is a sum of finite dts.
    if (lower > samples - 2) lower = samples - 2;
    const std::size_t upper = lower + 1;
    const double span = times[upper] - times[lower];
    const double weight = (time - times[lower]) / span;
    const double keep = 1.0 - weight;
    const double* positions_lower = view.positions + lower * joints;
    const double* positions_upper = view.positions + upper * joints;
    for (std::size_t joint = 0; joint < joints; ++joint) {
      position[joint] = keep * positions_lower[joint] + weight * positions_upper[joint];
    }
    if (view.velocities == nullptr) {
      // WHY the segment slope, not zero: a zero velocity target makes the board's damping brake the motion.
      for (std::size_t joint = 0; joint < joints; ++joint) {
        velocity[joint] = (positions_upper[joint] - positions_lower[joint]) / span;
      }
    } else {
      const double* velocities_lower = view.velocities + lower * joints;
      const double* velocities_upper = view.velocities + upper * joints;
      for (std::size_t joint = 0; joint < joints; ++joint) {
        velocity[joint] = keep * velocities_lower[joint] + weight * velocities_upper[joint];
      }
    }
    if (view.effort == nullptr) {
      for (std::size_t joint = 0; joint < joints; ++joint) effort[joint] = 0.0;
    } else {
      const double* effort_lower = view.effort + lower * joints;
      const double* effort_upper = view.effort + upper * joints;
      for (std::size_t joint = 0; joint < joints; ++joint) {
        effort[joint] = keep * effort_lower[joint] + weight * effort_upper[joint];
      }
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

}  // namespace robot_controllers
