// robot_controllers: what a switch from one trajectory to the next shares, in C++17 (controllers/_switching.py).
//
// The state a trajectory commands at a time (its end held at rest), its acceleration there, the continuity
// check on a new trajectory's start, the overshoot a tick carries past a switch time, and the cross-fade of
// an opt-in blend, bounded at kMaxFades. The joint trajectory controller's `submit` and the branching
// controller's `splice` both use it, as their Python originals share _switching.py.
//
// A Python `Fade` is an immutable linked list (`under`); here a `FadeChain` holds it by value, top first:
// `nodes[i + 1]` is `nodes[i].under`, and "a fade" is a chain and an index into it (index == depth is None).
// Allocation-free: a chain is at most kMaxFades nodes of fixed capacity.
//
// Every operation keeps the Python expression's order, e.g. ((keep * old) + (weight * new)); with
// -ffp-contract=off nothing is fused, so each double rounds exactly as numpy's elementwise kernel.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>

#include "robot_controllers/sampling.hpp"

namespace robot_controllers {

// A switch time this close ahead of the clock counts as crossed (summed dts carry float round-off).
inline constexpr double kCrossingToleranceS = kEndToleranceS;

// The most cross-fades that run at once, however often a blended switch comes (see `fade_from`).
inline constexpr int kMaxFades = 4;

// overshoot_s: how far the clock is past `at_s` (>= 0 s) into `late`, or false while `at_s` is still ahead.
inline bool overshoot_s(double clock_s, double at_s, double* late) {
  if (at_s > clock_s + kCrossingToleranceS) return false;
  const double over = clock_s - at_s;
  // WHY `0.0 > over ? 0.0 : over` and not std::max: Python's max(over, 0.0) keeps its first argument unless
  // the second is greater, so -0.0 and NaN pass through unchanged.
  *late = (0.0 > over) ? 0.0 : over;
  return true;
}

// sample_held: the trajectory's sample at `time`, at rest from its end on (the hold).
inline void sample_held(const Sampler& sampler, double time, double* position, double* velocity, double* effort) {
  sampler.sample(time, position, velocity, effort);
  if (time + kEndToleranceS >= sampler.end_time) {
    for (std::size_t joint = 0; joint < sampler.joints(); ++joint) velocity[joint] = 0.0;
  }
}

// acceleration_at: the trajectory's accelerations if it has them, else the slope of its velocities (zero for
// positions alone), zero before its start and from its end on.
// WHY numpy scalars in the report: here Python reads `times` from the trajectory's numpy array, so `time -
// times[lower]` and the weight are numpy float64 scalar operations (they warn as "scalar subtract" etc.).
inline void acceleration_at(const Sampler& sampler, double time, double* out) {
  const std::size_t joints = sampler.joints();
  const std::size_t count = sampler.view.samples;
  if (count < 2 || time + kEndToleranceS >= sampler.end_time || time < sampler.start_time) {
    for (std::size_t joint = 0; joint < joints; ++joint) out[joint] = 0.0;
    return;
  }
  const double* times = sampler.view.times;
  // numpy.searchsorted(times, time, side="right") - 1, clipped to [0, count - 2] (a NaN time sorts last).
  const std::ptrdiff_t found = std::upper_bound(times, times + count, time) - times - 1;
  const std::ptrdiff_t highest = static_cast<std::ptrdiff_t>(count) - 2;
  const std::size_t lower = static_cast<std::size_t>(std::min(std::max(found, std::ptrdiff_t{0}), highest));
  if (sampler.accelerations != nullptr) {
    const double into = time - times[lower];
    report_numpy(kSiteAccelWeight, kNpScalarSubtract, np_flags(time, times[lower], into));
    const double span = times[lower + 1] - times[lower];
    report_numpy(kSiteAccelWeight, kNpScalarSubtract, np_flags(times[lower + 1], times[lower], span));
    const double weight = into / span;
    report_numpy(kSiteAccelWeight, kNpScalarDivide, np_div_flags(into, span, weight));
    const double keep = 1.0 - weight;
    report_numpy(kSiteAccelBlend, kNpScalarSubtract, np_flags(1.0, weight, keep));
    const double* low = sampler.accelerations + lower * joints;
    np_blend(kSiteAccelBlend, joints, keep, low, weight, low + joints, out);
    return;
  }
  if (sampler.view.velocities != nullptr) {
    const double span = times[lower + 1] - times[lower];
    report_numpy(kSiteAccelSpan, kNpScalarSubtract, np_flags(times[lower + 1], times[lower], span));
    const double* low = sampler.view.velocities + lower * joints;
    const double* high = low + joints;
    unsigned difference_flags = 0, quotient_flags = 0;
    for (std::size_t joint = 0; joint < joints; ++joint) {
      const double difference = high[joint] - low[joint];
      const double slope = difference / span;
      difference_flags |= np_flags(high[joint], low[joint], difference);
      quotient_flags |= np_div_flags(difference, span, slope);
      out[joint] = slope;
    }
    report_numpy(kSiteAccelSlope, kNpSubtract, difference_flags);
    report_numpy(kSiteAccelSlope, kNpDivide, quotient_flags);
    return;
  }
  for (std::size_t joint = 0; joint < joints; ++joint) out[joint] = 0.0;
}

enum class Quantity : int { kPosition = 0, kVelocity = 1 };

// Where a new trajectory's start is off the state it has to join, beyond the tolerance.
struct StartMismatch {
  bool found = false;
  Quantity quantity = Quantity::kPosition;
  int joint = -1;
  double error = 0.0;      // rad or rad/s
  double tolerance = 0.0;
  int unbroadcastable = 0;  // 1 + the quantity whose tolerance numpy could not broadcast to the joints (it raised)
};

// numpy.argmax(numpy.where(off, numpy.nan_to_num(error, nan=inf), -1.0)): the first of the largest.
// WHY +inf becomes DBL_MAX: nan_to_num maps NaN to inf and inf to the largest finite double, so a NaN error
// outranks an infinite one, exactly as the Python law picks the joint it names.
inline int worst_of(std::size_t joints, const double* error, const bool* off) {
  double worst_value = 0.0;
  int worst = -1;
  for (std::size_t joint = 0; joint < joints; ++joint) {
    double value = -1.0;
    if (off[joint]) {
      value = error[joint];
      if (std::isnan(value)) {
        value = std::numeric_limits<double>::infinity();
      } else if (value == std::numeric_limits<double>::infinity()) {
        value = std::numeric_limits<double>::max();
      }
    }
    if (worst < 0 || value > worst_value) {
      worst_value = value;
      worst = static_cast<int>(joint);
    }
  }
  return worst;
}

// start_mismatch: none when every joint's |start - expected| <= its tolerance, else the joint furthest off,
// position before velocity. A null tolerance switches that check off; a NaN counts as off.
// `unbroadcastable`: bit q set when quantity q's tolerance has a shape numpy cannot compare with the joints'
// errors: the subtraction happens (and may warn), then the comparison raises.
inline StartMismatch start_mismatch(std::size_t joints, const double* position, const double* velocity,
                                    const double* expected_position, const double* expected_velocity,
                                    const double* tol_rad, const double* tol_rad_s, unsigned unbroadcastable = 0) {
  const double* starts[2] = {position, velocity};
  const double* expected[2] = {expected_position, expected_velocity};
  const double* tolerances[2] = {tol_rad, tol_rad_s};
  for (int quantity = 0; quantity < 2; ++quantity) {
    const double* tolerance = tolerances[quantity];
    const bool broadcasts = (unbroadcastable & (1u << quantity)) == 0;
    if (tolerance == nullptr && broadcasts) continue;
    JointVector error{};
    std::array<bool, kMaxTrajectoryJoints> off{};
    bool any = false;
    unsigned flags = 0;
    for (std::size_t joint = 0; joint < joints; ++joint) {
      const double difference = starts[quantity][joint] - expected[quantity][joint];
      flags |= np_flags(starts[quantity][joint], expected[quantity][joint], difference);
      error[joint] = std::fabs(difference);
      if (broadcasts) {
        off[joint] = !(error[joint] <= tolerance[joint]);
        any = any || off[joint];
      }
    }
    report_numpy(kSiteStartMismatch, kNpSubtract, flags);  // np.abs(start - expected): the subtraction may warn, abs never does
    if (!broadcasts) {
      StartMismatch refused;
      refused.unbroadcastable = quantity + 1;
      return refused;
    }
    if (!any) continue;
    const int worst = worst_of(joints, error.data(), off.data());
    StartMismatch mismatch;
    mismatch.found = true;
    mismatch.quantity = static_cast<Quantity>(quantity);
    mismatch.joint = worst;
    mismatch.error = error[static_cast<std::size_t>(worst)];
    mismatch.tolerance = tolerance[worst];
    return mismatch;
  }
  return StartMismatch{};
}

// The C2 smoothstep weight w(s) = 10 s^3 - 15 s^4 + 6 s^5 with dw/ds and d2w/ds2.
inline void smoothstep(double s, double* weight, double* slope, double* curvature) {
  // WHY these groupings: they are the Python expressions' own, evaluated left to right.
  *weight = s * s * s * (10.0 + s * (6.0 * s - 15.0));
  *slope = 30.0 * s * s * (1.0 - s) * (1.0 - s);
  *curvature = 60.0 * s * (1.0 - s) * (1.0 - 2.0 * s);
}

// One blended switch still in progress: `sampler` running on from `switch_s` on its own clock (holding its
// end at rest) is the old side, cross-faded out over `duration_s`; `shift` is the constant (position, effort)
// `fade_from` adds to the old side when it lets a fade go.
struct FadeNode {
  Sampler sampler{};
  double switch_s = 0.0;
  double duration_s = 0.0;
  bool has_shift = false;
  JointVector shift_position{};
  JointVector shift_effort{};
};

struct FadeChain {
  int depth = 0;  // 0 = no fade
  std::array<FadeNode, kMaxFades> nodes{};
};

inline void fade_mix(const FadeChain& chain, int index, double tau, double* position, double* velocity,
                     double* effort);

// commanded_at: (position, velocity, effort) at `time` on a trajectory switched to through the fade at
// `chain.nodes[index]` (index == depth: none), its end held at rest, a fade still in progress mixed in.
inline void commanded_at(const Sampler& sampler, const FadeChain& chain, int index, double time, double* position,
                         double* velocity, double* effort) {
  sample_held(sampler, time, position, velocity, effort);
  if (index < chain.depth && time < chain.nodes[static_cast<std::size_t>(index)].duration_s) {
    fade_mix(chain, index, time, position, velocity, effort);
  }
}

// Fade.old: the old side `tau` s after the switch, what was being commanded, running on.
inline void fade_old(const FadeChain& chain, int index, double tau, double* position, double* velocity,
                     double* effort) {
  const FadeNode& node = chain.nodes[static_cast<std::size_t>(index)];
  commanded_at(node.sampler, chain, index + 1, node.switch_s + tau, position, velocity, effort);
  if (node.has_shift) {
    unsigned position_flags = 0, effort_flags = 0;
    for (std::size_t joint = 0; joint < node.sampler.joints(); ++joint) {
      const double shifted = position[joint] + node.shift_position[joint];
      const double shifted_effort = effort[joint] + node.shift_effort[joint];
      position_flags |= np_flags(position[joint], node.shift_position[joint], shifted);
      effort_flags |= np_flags(effort[joint], node.shift_effort[joint], shifted_effort);
      position[joint] = shifted;
      effort[joint] = shifted_effort;
    }
    report_numpy(kSiteFadeShift, kNpAdd, position_flags);
    report_numpy(kSiteFadeShift, kNpAdd, effort_flags);
  }
}

// Fade.mix: q = (1 - w) q_old + w q_new, v = (1 - w) v_old + w v_new + dw/dtau (q_new - q_old), effort as q.
// In place: (position, velocity, effort) come in as the new trajectory's own sample and leave mixed.
inline void fade_mix(const FadeChain& chain, int index, double tau, double* position, double* velocity,
                     double* effort) {
  const FadeNode& node = chain.nodes[static_cast<std::size_t>(index)];
  JointVector old_position, old_velocity, old_effort;
  fade_old(chain, index, tau, old_position.data(), old_velocity.data(), old_effort.data());
  double weight, slope, curvature;
  smoothstep(tau / node.duration_s, &weight, &slope, &curvature);
  const double keep = 1.0 - weight;
  const double rate = slope / node.duration_s;
  // numpy's ufunc calls in the Python's order: position (2 multiplies, add), velocity (2 multiplies, add,
  // subtract, multiply, add), effort (2 multiplies, add).
  unsigned flags[12] = {};
  for (std::size_t joint = 0; joint < node.sampler.joints(); ++joint) {
    const double new_position = position[joint];
    const double new_velocity = velocity[joint];
    const double new_effort = effort[joint];
    const double kept_position = keep * old_position[joint];
    const double weighted_position = weight * new_position;
    const double mixed_position = kept_position + weighted_position;
    const double kept_velocity = keep * old_velocity[joint];
    const double weighted_velocity = weight * new_velocity;
    const double mixed_velocity = kept_velocity + weighted_velocity;
    const double gap = new_position - old_position[joint];
    const double fading = rate * gap;
    const double total_velocity = mixed_velocity + fading;
    const double kept_effort = keep * old_effort[joint];
    const double weighted_effort = weight * new_effort;
    const double mixed_effort = kept_effort + weighted_effort;
    flags[0] |= np_mul_flags(keep, old_position[joint], kept_position);
    flags[1] |= np_mul_flags(weight, new_position, weighted_position);
    flags[2] |= np_flags(kept_position, weighted_position, mixed_position);
    flags[3] |= np_mul_flags(keep, old_velocity[joint], kept_velocity);
    flags[4] |= np_mul_flags(weight, new_velocity, weighted_velocity);
    flags[5] |= np_flags(kept_velocity, weighted_velocity, mixed_velocity);
    flags[6] |= np_flags(new_position, old_position[joint], gap);
    flags[7] |= np_mul_flags(rate, gap, fading);
    flags[8] |= np_flags(mixed_velocity, fading, total_velocity);
    flags[9] |= np_mul_flags(keep, old_effort[joint], kept_effort);
    flags[10] |= np_mul_flags(weight, new_effort, weighted_effort);
    flags[11] |= np_flags(kept_effort, weighted_effort, mixed_effort);
    position[joint] = mixed_position;
    velocity[joint] = total_velocity;
    effort[joint] = mixed_effort;
  }
  static constexpr unsigned kOps[12] = {kNpMultiply, kNpMultiply, kNpAdd, kNpMultiply, kNpMultiply, kNpAdd,
                                        kNpSubtract, kNpMultiply, kNpAdd, kNpMultiply, kNpMultiply, kNpAdd};
  static constexpr unsigned kSites[12] = {kSiteMixPosition, kSiteMixPosition, kSiteMixPosition,
                                          kSiteMixVelocity, kSiteMixVelocity, kSiteMixVelocity,
                                          kSiteMixVelocity, kSiteMixVelocity, kSiteMixVelocity,
                                          kSiteMixEffort,   kSiteMixEffort,   kSiteMixEffort};
  for (int call = 0; call < 12; ++call) report_numpy(kSites[call], kOps[call], flags[call]);
}

// Fade.still_running_at: the fade at `index` as seen from `time` after its switch on, without the fades
// under it that have finished by then; empty once it is over.
inline FadeChain still_running_at(const FadeChain& chain, int index, double time) {
  FadeChain running;
  double local = time;
  for (int at = index; at < chain.depth; ++at) {
    const FadeNode& node = chain.nodes[static_cast<std::size_t>(at)];
    if (local >= node.duration_s) break;
    running.nodes[static_cast<std::size_t>(running.depth++)] = node;
    local = node.switch_s + local;
  }
  return running;
}

// fade_from: the cross-fade a blended switch at `switch_s` begins, from what was being commanded (`sampler`,
// itself switched to through `fade`), faded out over `duration_s`. At most kMaxFades run at once: with that
// many still running the fade this switch interrupts is let go (_switching.py says which side, and why).
inline FadeChain fade_from(const Sampler& sampler, const FadeChain& fade, double switch_s, double duration_s) {
  const FadeChain running = still_running_at(fade, 0, switch_s);
  FadeChain result;
  if (running.depth < kMaxFades) {
    FadeNode& top = result.nodes[0];
    top.sampler = sampler;
    top.switch_s = switch_s;
    top.duration_s = duration_s;
    for (int at = 0; at < running.depth; ++at) {
      result.nodes[static_cast<std::size_t>(at + 1)] = running.nodes[static_cast<std::size_t>(at)];
    }
    result.depth = running.depth + 1;
    return result;
  }
  const FadeNode& interrupted = running.nodes[0];
  double weight, slope, curvature;
  smoothstep(switch_s / interrupted.duration_s, &weight, &slope, &curvature);
  FadeNode& kept = result.nodes[0];
  if (weight < 0.5) {
    kept.sampler = interrupted.sampler;
    kept.switch_s = interrupted.switch_s + switch_s;
    for (int at = 1; at < running.depth; ++at) result.nodes[static_cast<std::size_t>(at)] = running.nodes[static_cast<std::size_t>(at)];
    result.depth = running.depth;
  } else {
    kept.sampler = sampler;
    kept.switch_s = switch_s;
    result.depth = 1;
  }
  kept.duration_s = duration_s;
  kept.has_shift = false;
  JointVector position, velocity, effort, kept_position, kept_velocity, kept_effort;
  commanded_at(sampler, running, 0, switch_s, position.data(), velocity.data(), effort.data());
  fade_old(result, 0, 0.0, kept_position.data(), kept_velocity.data(), kept_effort.data());
  unsigned position_flags = 0, effort_flags = 0;
  for (std::size_t joint = 0; joint < sampler.joints(); ++joint) {
    kept.shift_position[joint] = position[joint] - kept_position[joint];
    kept.shift_effort[joint] = effort[joint] - kept_effort[joint];
    position_flags |= np_flags(position[joint], kept_position[joint], kept.shift_position[joint]);
    effort_flags |= np_flags(effort[joint], kept_effort[joint], kept.shift_effort[joint]);
  }
  report_numpy(kSiteFadeFromShift, kNpSubtract, position_flags);
  report_numpy(kSiteFadeFromShift, kNpSubtract, effort_flags);
  kept.has_shift = true;
  return result;
}

// WHY through a volatile pointer: Python's `d**2` on a float is a libm pow() call; a compiler is free to fold
// std::pow(d, 2.0) into d * d, which may round differently. The call keeps the very glibc routine.
inline double python_float_pow(double base, double exponent) {
  double (*volatile power)(double, double) = &::pow;
  return power(base, exponent);
}

// acceleration_commanded_at: the time derivative of commanded_at's velocity; inside a fade
//   a = (1 - w) a_old + w a_new + 2 dw/dtau (v_new - v_old) + d2w/dtau2 (q_new - q_old).
inline void acceleration_commanded_at(const Sampler& sampler, const FadeChain& chain, int index, double time,
                                      double* out) {
  acceleration_at(sampler, time, out);
  if (index >= chain.depth) return;
  const FadeNode& node = chain.nodes[static_cast<std::size_t>(index)];
  if (time >= node.duration_s) return;
  JointVector position, velocity, effort, old_position, old_velocity, old_effort, old_acceleration;
  sample_held(sampler, time, position.data(), velocity.data(), effort.data());
  fade_old(chain, index, time, old_position.data(), old_velocity.data(), old_effort.data());
  acceleration_commanded_at(node.sampler, chain, index + 1, node.switch_s + time, old_acceleration.data());
  double weight, slope, curvature;
  smoothstep(time / node.duration_s, &weight, &slope, &curvature);
  const double keep = 1.0 - weight;
  // WHY `2.0 * (slope / d)` first: Python multiplies left to right, the two scalars before the array.
  const double rate = 2.0 * (slope / node.duration_s);
  // Python evaluates ((keep a_old + w a) + rate (v - v_old)) + bend (q - q_old) left to right; the bend's float
  // power comes after the first three terms' numpy calls (which warned by then).
  JointVector partial;
  unsigned flags[9] = {};
  for (std::size_t joint = 0; joint < sampler.joints(); ++joint) {
    const double kept = keep * old_acceleration[joint];
    const double weighted = weight * out[joint];
    const double mixed = kept + weighted;
    const double difference = velocity[joint] - old_velocity[joint];
    const double term = rate * difference;
    partial[joint] = mixed + term;
    flags[0] |= np_mul_flags(keep, old_acceleration[joint], kept);
    flags[1] |= np_mul_flags(weight, out[joint], weighted);
    flags[2] |= np_flags(kept, weighted, mixed);
    flags[3] |= np_flags(velocity[joint], old_velocity[joint], difference);
    flags[4] |= np_mul_flags(rate, difference, term);
    flags[5] |= np_flags(mixed, term, partial[joint]);
  }
  static constexpr unsigned kFirst[6] = {kNpMultiply, kNpMultiply, kNpAdd, kNpSubtract, kNpMultiply, kNpAdd};
  // WHY these lines: a numpy warning names the line its operator starts on, and a binary operator over lines
  // starts where its left operand does, so every add of this expression is on its first line.
  static constexpr unsigned kFirstSites[6] = {kSiteFadeAccelKept, kSiteFadeAccelWeighted, kSiteFadeAccelKept,
                                              kSiteFadeAccelRate, kSiteFadeAccelRate,     kSiteFadeAccelKept};
  for (int call = 0; call < 6; ++call) report_numpy(kFirstSites[call], kFirst[call], flags[call]);
  const double square = python_float_pow(node.duration_s, 2.0);
  // WHY these faults: Python's float power raises OverflowError past the largest double, and its float division
  // raises ZeroDivisionError on a square that underflowed to 0 (IEEE would answer inf or NaN).
  if (std::isinf(square) && std::isfinite(node.duration_s)) {
    report_fault(Fault::kOverflow, node.duration_s);
  } else if (square == 0.0) {
    report_fault(Fault::kZeroDivision, node.duration_s);
  }
  const double bend = curvature / square;
  for (std::size_t joint = 0; joint < sampler.joints(); ++joint) {
    const double gap = position[joint] - old_position[joint];
    const double term = bend * gap;
    const double total = partial[joint] + term;
    flags[6] |= np_flags(position[joint], old_position[joint], gap);
    flags[7] |= np_mul_flags(bend, gap, term);
    flags[8] |= np_flags(partial[joint], term, total);
    out[joint] = total;
  }
  report_numpy(kSiteFadeAccelBend, kNpSubtract, flags[6]);
  report_numpy(kSiteFadeAccelBend, kNpMultiply, flags[7]);
  report_numpy(kSiteFadeAccelKept, kNpAdd, flags[8]);
}

}  // namespace robot_controllers
