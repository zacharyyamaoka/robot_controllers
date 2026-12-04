// A C ABI over the header-only joint trajectory controller, for ctypes (controllers/joint_trajectory_cpp.py).
//
// WHY a C ABI and ctypes: no new Python dependency (pybind11/nanobind would be one) and no build backend
// change; the adapter compiles this one file on first use. Every array is caller-owned double[]; the
// trajectory arrays must stay alive while loaded (the adapter keeps references).
#include <cstring>
#include <ctime>
#include <new>
#include <type_traits>

#include "robot_controllers/joint_trajectory_controller.hpp"

namespace {

struct Handle {
  robot_controllers::JointTrajectoryController controller;
  long long law_cpu_ns = 0;  // thread CPU time of the last tick's law, measured here (an upper bound: it
                             // includes half of each clock_gettime call)
};

// WHY trivially copyable: a deep copy or an unpickle copies the law's state as bytes (rc_jtc_save / restore),
// then points its samplers at the new process's arrays (rc_jtc_rebind).
static_assert(std::is_trivially_copyable<robot_controllers::JointTrajectoryController>::value,
              "the law's state is copied as bytes");
static_assert(std::is_trivially_copyable<robot_controllers::Prediction>::value, "a prediction is copied as bytes");

long long thread_cpu_ns() {
  timespec now{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now);
  return static_cast<long long>(now.tv_sec) * 1000000000LL + now.tv_nsec;
}

}  // namespace

extern "C" {

// Bumped whenever a signature below changes; the adapter refuses a library of another version. Symbols are
// only ever added under the same version: see rc_jtc_features for what a library has.
int rc_jtc_abi_version(void) { return 1; }

// 2 = contract v2 (CONTRACT amendment 9): the rc_jtc_*2 functions, submit and the rest below. A library
// without this symbol is contract v1 only. 3 = the Python law's effects too (rc_jtc_tick4, rc_jtc_predict2,
// rc_jtc_submit2; CONTRACT amendment 11). 4 = numpy's errors as they happen (rc_jtc_set_numpy_sink), written
// attributes (rc_jtc_set_active_name, rc_jtc_set_status) and copies (rc_jtc_save / restore / rebind; amendment 12).
// 5 = tolerance windows, dwell exits and the frozen prediction (amendment 14): rc_jtc_set_windows, rc_jtc_tick5,
// rc_jtc_submit3, rc_jtc_worst_limit, rc_jtc_abort_window, rc_jtc_rebind_extras and rc_jtc_prediction_*; the event
// and submit-result layouts grew (rc_jtc_event_size, rc_jtc_submit_result_size).
int rc_jtc_features(void) { return 5; }

int rc_jtc_max_joints(void) { return static_cast<int>(robot_controllers::JointTrajectoryController::kMaxJoints); }

void* rc_jtc_create(void) { return new (std::nothrow) Handle(); }

void rc_jtc_destroy(void* handle) { delete static_cast<Handle*>(handle); }

// replace = 0 builds (active input stays), 1 is replace_input (clock restarts, active input + 1).
// Returns 0, or a robot_controllers::LoadError code (nothing changed).
int rc_jtc_load(void* handle, int replace, size_t samples, size_t joints, const double* times,
                const double* positions, const double* velocities, const double* effort,
                const double* path_tolerance_rad, const double* max_effort_nm) {
  auto& controller = static_cast<Handle*>(handle)->controller;
  const robot_controllers::TrajectoryView view{times, positions, velocities, effort, samples, joints};
  const auto error = replace ? controller.replace_input(view, path_tolerance_rad, max_effort_nm)
                             : controller.load(view, path_tolerance_rad, max_effort_nm);
  return static_cast<int>(error);
}

// One tick. Writes position, velocity and feed-forward (one per joint) and returns the status
// (0 running, 1 done, 2 aborted), or -1 when dt is invalid (nothing changed).
int rc_jtc_tick(void* handle, const double* measured_positions, double dt, double* out_position,
                double* out_velocity, double* out_effort) {
  auto* state = static_cast<Handle*>(handle);
  auto& controller = state->controller;
  const long long started = thread_cpu_ns();
  const bool ticked = controller.tick(measured_positions, dt);
  state->law_cpu_ns = thread_cpu_ns() - started;
  if (!ticked) return -1;
  const std::size_t joints = controller.joints();
  const double* position = controller.position();
  const double* velocity = controller.velocity();
  const double* effort = controller.feedforward_effort();
  for (std::size_t joint = 0; joint < joints; ++joint) {
    out_position[joint] = position[joint];
    out_velocity[joint] = velocity[joint];
    out_effort[joint] = effort[joint];
  }
  return static_cast<int>(controller.status());
}

int rc_jtc_status(const void* handle) {
  return static_cast<int>(static_cast<const Handle*>(handle)->controller.status());
}

double rc_jtc_clock(const void* handle) { return static_cast<const Handle*>(handle)->controller.clock_s(); }

double rc_jtc_end_time(const void* handle) { return static_cast<const Handle*>(handle)->controller.end_time(); }

int rc_jtc_active_input(const void* handle) {
  return static_cast<const Handle*>(handle)->controller.active_input();
}

int rc_jtc_worst_joint(const void* handle) { return static_cast<const Handle*>(handle)->controller.worst_joint(); }

double rc_jtc_worst_error(const void* handle) {
  return static_cast<const Handle*>(handle)->controller.worst_error();
}

long long rc_jtc_law_cpu_ns(const void* handle) { return static_cast<const Handle*>(handle)->law_cpu_ns; }

// --- contract v2 (rc_jtc_features() >= 2) ------------------------------------------------------------------

// rc_jtc_load with the trajectory's accelerations (may be null), the caller's tag for the trajectory and its
// reference for the joint names. replace = 1 also drops a pending submit (a `replaced` event).
int rc_jtc_load2(void* handle, int replace, size_t samples, size_t joints, const double* times,
                 const double* positions, const double* velocities, const double* accelerations,
                 const double* effort, long long tag, const double* path_tolerance_rad, const double* max_effort_nm,
                 long long names_ref) {
  auto& controller = static_cast<Handle*>(handle)->controller;
  const robot_controllers::TrajectoryView view{times, positions, velocities, effort, samples, joints};
  const auto error =
      replace ? controller.replace_input(view, accelerations, tag, path_tolerance_rad, max_effort_nm, names_ref)
              : controller.load(view, accelerations, tag, path_tolerance_rad, max_effort_nm, names_ref);
  return static_cast<int>(error);
}

void rc_jtc_set_blend(void* handle, double blend_s) { static_cast<Handle*>(handle)->controller.set_blend_s(blend_s); }

// One tick: writes the command and returns status | 4 when it switched to the pending trajectory | 8 when the
// command is the latched hold, or -1 when dt is invalid (nothing changed).
int rc_jtc_tick2(void* handle, const double* measured_positions, double dt, double* out_position,
                 double* out_velocity, double* out_effort) {
  auto* state = static_cast<Handle*>(handle);
  auto& controller = state->controller;
  const long long started = thread_cpu_ns();
  const bool ticked = controller.tick(measured_positions, dt);
  state->law_cpu_ns = thread_cpu_ns() - started;
  if (!ticked) return -1;
  const std::size_t joints = controller.joints();
  const double* position = controller.position();
  const double* velocity = controller.velocity();
  const double* effort = controller.feedforward_effort();
  for (std::size_t joint = 0; joint < joints; ++joint) {
    out_position[joint] = position[joint];
    out_velocity[joint] = velocity[joint];
    out_effort[joint] = effort[joint];
  }
  return static_cast<int>(controller.status()) | (controller.switched() ? 4 : 0) |
         (controller.hold_latched() ? 8 : 0);
}

// rc_jtc_tick2 with the command written as one block: position at out[0, J), velocity at out[J, 2J),
// feed-forward at out[2J, 3J). WHY: one pointer marshalled instead of three is most of a ctypes call's cost.
int rc_jtc_tick3(void* handle, const double* measured_positions, double dt, double* out) {
  const std::size_t joints = static_cast<Handle*>(handle)->controller.joints();
  return rc_jtc_tick2(handle, measured_positions, dt, out, out + joints, out + 2 * joints);
}

// submit: `times` null means the caller found the trajectory bad (`bad_ref` says why). measured_mode is a
// robot_controllers::MeasuredMode. Returns 1 when accepted; `out` holds the answer either way.
int rc_jtc_submit(void* handle, long long bad_ref, size_t samples, size_t joints, const double* times,
                  const double* positions, const double* velocities, const double* accelerations,
                  const double* effort, long long tag, int has_at, double at_s, long long name,
                  const double* continuity_tol_rad, const double* continuity_tol_rad_s,
                  const double* start_tolerance_rad, int measured_mode, const double* measured, long long text_ref,
                  long long detail_ref, robot_controllers::SubmitResult* out) {
  auto& controller = static_cast<Handle*>(handle)->controller;
  robot_controllers::Sampler candidate;
  robot_controllers::SubmitRequest request;
  if (times != nullptr && (positions != nullptr || joints == 0) && samples > 0 && joints == controller.joints()) {
    const robot_controllers::TrajectoryView view{times, positions, velocities, effort, samples, joints};
    candidate = robot_controllers::Sampler::of(view, accelerations, tag);
    request.trajectory = &candidate;
  }
  request.bad_ref = bad_ref;
  request.has_at = has_at != 0;
  request.at_s = at_s;
  request.name = name;
  request.continuity_tol_rad = continuity_tol_rad;
  request.continuity_tol_rad_s = continuity_tol_rad_s;
  request.start_tolerance_rad = start_tolerance_rad;
  request.measured_mode = static_cast<robot_controllers::MeasuredMode>(measured_mode);
  request.measured = measured;
  request.text_ref = text_ref;
  request.detail_ref = detail_ref;
  return controller.submit(request, out) ? 1 : 0;
}

int rc_jtc_cancel_pending(void* handle) { return static_cast<Handle*>(handle)->controller.cancel_pending() ? 1 : 0; }

void rc_jtc_predict(const void* handle, double at_s, double* out_position, double* out_velocity,
                    double* out_acceleration) {
  static_cast<const Handle*>(handle)->controller.predicted_state(at_s, out_position, out_velocity, out_acceleration);
}

double rc_jtc_time_remaining(const void* handle) {
  return static_cast<const Handle*>(handle)->controller.time_remaining_s();
}

// Returns 1 when a trajectory is pending, with its name reference and switch time (has_at 0 = the next tick).
int rc_jtc_pending(const void* handle, long long* name, int* has_at, double* at_s) {
  const auto& controller = static_cast<const Handle*>(handle)->controller;
  if (!controller.has_pending()) return 0;
  *name = controller.pending_name();
  *has_at = controller.pending_has_at() ? 1 : 0;
  *at_s = controller.pending_at_s();
  return 1;
}

long long rc_jtc_active_name(const void* handle) { return static_cast<const Handle*>(handle)->controller.active_name(); }

long long rc_jtc_active_tag(const void* handle) { return static_cast<const Handle*>(handle)->controller.active_tag(); }

int rc_jtc_hold_latched(const void* handle) {
  return static_cast<const Handle*>(handle)->controller.hold_latched() ? 1 : 0;
}

size_t rc_jtc_event_size(void) { return sizeof(robot_controllers::Event); }

size_t rc_jtc_submit_result_size(void) { return sizeof(robot_controllers::SubmitResult); }

size_t rc_jtc_drain(void* handle, robot_controllers::Event* out, size_t capacity) {
  return static_cast<Handle*>(handle)->controller.drain_events(out, capacity);
}

size_t rc_jtc_live_refs(const void* handle, long long* out, size_t capacity) {
  return static_cast<const Handle*>(handle)->controller.live_refs(out, capacity);
}

size_t rc_jtc_live_tags(const void* handle, long long* out, size_t capacity) {
  return static_cast<const Handle*>(handle)->controller.live_tags(out, capacity);
}

// --- what the Python law does beside its numbers (rc_jtc_features() >= 3) --------------------------------------
// Each call below also writes, when it recorded any, where the Python law would have raised and which numpy
// operations would have warned (robot_controllers::EffectsOut), so the adapter raises and warns as the reference.

size_t rc_jtc_effects_size(void) { return sizeof(robot_controllers::EffectsOut); }

// One tick with the measured state read in advance by the caller, who may have failed to (`state`: StateRead
// bits). Writes the command as rc_jtc_tick3 does and returns its code | 16 when `effects` was written, or a
// TickError (< 0; `effects` written too) at the point the Python law raises, with what came before it done.
int rc_jtc_tick4(void* handle, const double* measured_positions, int state, double dt, double* out,
                 robot_controllers::EffectsOut* effects) {
  auto* held = static_cast<Handle*>(handle);
  auto& controller = held->controller;
  const robot_controllers::EffectsCall call;
  const long long started = thread_cpu_ns();
  const int ticked = controller.tick_checked(measured_positions, dt, state);
  held->law_cpu_ns = thread_cpu_ns() - started;
  if (ticked < 0) {
    call.write(effects);
    return ticked;
  }
  const std::size_t joints = controller.joints();
  const double* position = controller.position();
  const double* velocity = controller.velocity();
  const double* effort = controller.feedforward_effort();
  for (std::size_t joint = 0; joint < joints; ++joint) {
    out[joint] = position[joint];
    out[joints + joint] = velocity[joint];
    out[2 * joints + joint] = effort[joint];
  }
  int code = static_cast<int>(controller.status()) | (controller.switched() ? 4 : 0) |
             (controller.hold_latched() ? 8 : 0);
  if (call.any()) {
    call.write(effects);
    code |= 16;
  }
  return code;
}

// rc_jtc_predict, returning 1 when `effects` was written (a fault means the Python law raises instead).
int rc_jtc_predict2(const void* handle, double at_s, double* out_position, double* out_velocity,
                    double* out_acceleration, robot_controllers::EffectsOut* effects) {
  const robot_controllers::EffectsCall call;
  static_cast<const Handle*>(handle)->controller.predicted_state(at_s, out_position, out_velocity, out_acceleration);
  if (!call.any()) return 0;
  call.write(effects);
  return 1;
}

// rc_jtc_submit, writing `effects` (always) for the adapter to replay; out->reason == 8 is a fault.
int rc_jtc_submit2(void* handle, long long bad_ref, size_t samples, size_t joints, const double* times,
                   const double* positions, const double* velocities, const double* accelerations,
                   const double* effort, long long tag, int has_at, double at_s, long long name,
                   const double* continuity_tol_rad, const double* continuity_tol_rad_s,
                   const double* start_tolerance_rad, int measured_mode, const double* measured, long long text_ref,
                   long long detail_ref, robot_controllers::SubmitResult* out,
                   robot_controllers::EffectsOut* effects) {
  const robot_controllers::EffectsCall call;
  const int accepted = rc_jtc_submit(handle, bad_ref, samples, joints, times, positions, velocities, accelerations,
                                     effort, tag, has_at, at_s, name, continuity_tol_rad, continuity_tol_rad_s,
                                     start_tolerance_rad, measured_mode, measured, text_ref, detail_ref, out);
  call.write(effects);
  return accepted;
}

// --- amendment 12 (rc_jtc_features() >= 4) --------------------------------------------------------------------

// The function numpy's floating-point errors go to inside the effects calls above, as they happen (see
// robot_controllers::NumpySink): it warns, prints, calls or raises as numpy.errstate says, and answers nonzero
// when it raised, so the law stops there. Once per process; null turns it off.
void rc_jtc_set_numpy_sink(robot_controllers::NumpySink sink) { robot_controllers::numpy_sink = sink; }

void rc_jtc_set_active_name(void* handle, long long name) {
  static_cast<Handle*>(handle)->controller.set_active_name(name);
}

// 0 running, 1 done, 2 aborted, 3 anything else the caller wrote.
void rc_jtc_set_status(void* handle, int status) {
  static_cast<Handle*>(handle)->controller.set_status(static_cast<robot_controllers::Status>(status));
}

size_t rc_jtc_state_size(void) { return sizeof(robot_controllers::JointTrajectoryController); }

// The law's whole state as bytes (rc_jtc_state_size of them): what a copy of this controller starts from.
void rc_jtc_save(const void* handle, void* out) {
  std::memcpy(out, &static_cast<const Handle*>(handle)->controller, sizeof(robot_controllers::JointTrajectoryController));
}

// Overwrite the law's state with bytes rc_jtc_save wrote (in a library of the same build); then rc_jtc_rebind
// every trajectory it reads.
void rc_jtc_restore(void* handle, const void* state) {
  std::memcpy(&static_cast<Handle*>(handle)->controller, state, sizeof(robot_controllers::JointTrajectoryController));
}

void rc_jtc_rebind(void* handle, long long tag, const double* times, const double* positions, const double* velocities,
                   const double* accelerations, const double* effort) {
  static_cast<Handle*>(handle)->controller.rebind(tag, times, positions, velocities, accelerations, effort);
}

// --- amendment 14 (rc_jtc_features() >= 5) --------------------------------------------------------------------

// The active trajectory's tolerance windows: `count` rows of `stride` doubles (robot_controllers::WindowsView),
// kept alive by the caller while that trajectory is active. Set right after the load (build, replace_input).
void rc_jtc_set_windows(void* handle, const double* rows, size_t count, size_t stride) {
  static_cast<Handle*>(handle)->controller.set_windows(robot_controllers::WindowsView{rows, count, stride});
}

// rc_jtc_tick4 with the tick's signals: `has_signals` 0 is Python's signals=None (no dwell exit is asked);
// otherwise a dwell exit whose window holds the clock asks `condition(context, tag, index, &text)`.
int rc_jtc_tick5(void* handle, const double* measured_positions, int state, double dt, double* out,
                 robot_controllers::EffectsOut* effects, int has_signals, robot_controllers::ConditionFn condition,
                 void* context) {
  auto* held = static_cast<Handle*>(handle);
  auto& controller = held->controller;
  const robot_controllers::EffectsCall call;
  const long long started = thread_cpu_ns();
  const int ticked = controller.tick_checked(measured_positions, dt, state, has_signals != 0, condition, context);
  held->law_cpu_ns = thread_cpu_ns() - started;
  if (ticked < 0) {
    call.write(effects);
    return ticked;
  }
  const std::size_t joints = controller.joints();
  const double* position = controller.position();
  const double* velocity = controller.velocity();
  const double* effort = controller.feedforward_effort();
  for (std::size_t joint = 0; joint < joints; ++joint) {
    out[joint] = position[joint];
    out[joints + joint] = velocity[joint];
    out[2 * joints + joint] = effort[joint];
  }
  int code = static_cast<int>(controller.status()) | (controller.switched() ? 4 : 0) |
             (controller.hold_latched() ? 8 : 0);
  if (call.any()) {
    call.write(effects);
    code |= 16;
  }
  return code;
}

// rc_jtc_submit2 with the submit's windows and dwell exits, as the caller resolved them (robot_controllers::
// ExtraMode each; rows as rc_jtc_set_windows's, and [start_s, end_s] per exit). out->deferred says what raised
// when out->reason is kDeferredError.
int rc_jtc_submit3(void* handle, long long bad_ref, size_t samples, size_t joints, const double* times,
                   const double* positions, const double* velocities, const double* accelerations,
                   const double* effort, long long tag, int has_at, double at_s, long long name,
                   const double* continuity_tol_rad, const double* continuity_tol_rad_s,
                   const double* start_tolerance_rad, int measured_mode, const double* measured, long long text_ref,
                   long long detail_ref, int windows_mode, const double* windows, size_t windows_count,
                   size_t windows_stride, long long windows_text, int exits_mode, const double* exits,
                   size_t exits_count, long long exits_text, robot_controllers::SubmitResult* out,
                   robot_controllers::EffectsOut* effects) {
  const robot_controllers::EffectsCall call;
  auto& controller = static_cast<Handle*>(handle)->controller;
  robot_controllers::Sampler candidate;
  robot_controllers::SubmitRequest request;
  if (times != nullptr && (positions != nullptr || joints == 0) && samples > 0 && joints == controller.joints()) {
    const robot_controllers::TrajectoryView view{times, positions, velocities, effort, samples, joints};
    candidate = robot_controllers::Sampler::of(view, accelerations, tag);
    request.trajectory = &candidate;
  }
  request.bad_ref = bad_ref;
  request.has_at = has_at != 0;
  request.at_s = at_s;
  request.name = name;
  request.continuity_tol_rad = continuity_tol_rad;
  request.continuity_tol_rad_s = continuity_tol_rad_s;
  request.start_tolerance_rad = start_tolerance_rad;
  request.measured_mode = static_cast<robot_controllers::MeasuredMode>(measured_mode);
  request.measured = measured;
  request.text_ref = text_ref;
  request.detail_ref = detail_ref;
  request.windows_mode = static_cast<robot_controllers::ExtraMode>(windows_mode);
  request.windows = robot_controllers::WindowsView{windows, windows_count, windows_stride};
  request.windows_text = windows_text;
  request.exits_mode = static_cast<robot_controllers::ExtraMode>(exits_mode);
  request.exits = robot_controllers::ExitsView{exits, exits_count};
  request.exits_text = exits_text;
  const int accepted = controller.submit(request, out) ? 1 : 0;
  call.write(effects);
  return accepted;
}

double rc_jtc_worst_limit(const void* handle) { return static_cast<const Handle*>(handle)->controller.worst_limit(); }

int rc_jtc_abort_window(const void* handle) { return static_cast<const Handle*>(handle)->controller.abort_window(); }

// After rc_jtc_restore: point trajectory `tag`'s windows and dwell exits at this process's rows.
void rc_jtc_rebind_extras(void* handle, long long tag, const double* windows, const double* exits) {
  static_cast<Handle*>(handle)->controller.rebind_extras(tag, windows, exits);
}

size_t rc_jtc_prediction_size(void) { return sizeof(robot_controllers::Prediction); }

// `prediction()`: writes what predicted_state reads into the caller's buffer (rc_jtc_prediction_size bytes,
// aligned for a double). Allocates nothing; the controller is unchanged.
void rc_jtc_take_prediction(const void* handle, void* out) {
  static_cast<const Handle*>(handle)->controller.take_prediction(static_cast<robot_controllers::Prediction*>(out));
}

// Prediction.predicted_state on a buffer rc_jtc_take_prediction wrote; returns 1 when `effects` was written.
// Reads the buffer only, so any thread may ask it.
int rc_jtc_prediction_predict(const void* prediction, double at_s, double* out_position, double* out_velocity,
                              double* out_acceleration, robot_controllers::EffectsOut* effects) {
  const robot_controllers::EffectsCall call;
  static_cast<const robot_controllers::Prediction*>(prediction)
      ->predicted_state(at_s, out_position, out_velocity, out_acceleration);
  if (!call.any()) return 0;
  call.write(effects);
  return 1;
}

// After copying a prediction's bytes into another process: point its samplers of `tag` at that process's arrays.
void rc_jtc_prediction_rebind(void* prediction, long long tag, const double* times, const double* positions,
                              const double* velocities, const double* accelerations, const double* effort) {
  static_cast<robot_controllers::Prediction*>(prediction)
      ->rebind(tag, times, positions, velocities, accelerations, effort);
}

}  // extern "C"
