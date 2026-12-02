// A C ABI over the header-only branching joint trajectory controller, for ctypes
// (controllers/branching_jtc_cpp.py). Its own library, so the joint trajectory controller's ABI (jtc_capi.cpp,
// which the bam_ws moteus node and joint_trajectory_cpp.py rely on) is untouched.
//
// Every array is caller-owned double[]; the trajectory arrays must stay alive while the law refers to them (the
// adapter keeps them by tag and asks rc_bjtc_live_tags which those are).
#include <cstring>
#include <ctime>
#include <new>

#include "robot_controllers/branching_joint_trajectory_controller.hpp"

namespace {

using robot_controllers::BranchingJointTrajectoryController;

struct Handle {
  explicit Handle(double tol_rad, double tol_rad_s) : controller(tol_rad, tol_rad_s) {}
  BranchingJointTrajectoryController controller;
  long long law_cpu_ns = 0;  // thread CPU time of the last tick's law (guards it asked included)
};

long long thread_cpu_ns() {
  timespec now{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now);
  return static_cast<long long>(now.tv_sec) * 1000000000LL + now.tv_nsec;
}

BranchingJointTrajectoryController& law(void* handle) { return static_cast<Handle*>(handle)->controller; }
const BranchingJointTrajectoryController& law(const void* handle) {
  return static_cast<const Handle*>(handle)->controller;
}

}  // namespace

extern "C" {

// Bumped whenever a signature below changes; the adapter refuses a library of another version.
int rc_bjtc_abi_version(void) { return 1; }

int rc_bjtc_max_joints(void) { return static_cast<int>(BranchingJointTrajectoryController::kMaxJoints); }

size_t rc_bjtc_event_size(void) { return sizeof(robot_controllers::BranchingEvent); }
size_t rc_bjtc_check_size(void) { return sizeof(robot_controllers::PlanCheck); }
size_t rc_bjtc_report_size(void) { return sizeof(robot_controllers::BranchingReport); }

void* rc_bjtc_create(double continuity_tol_rad, double continuity_tol_rad_s) {
  return new (std::nothrow) Handle(continuity_tol_rad, continuity_tol_rad_s);
}

void rc_bjtc_destroy(void* handle) { delete static_cast<Handle*>(handle); }

// --- staging ----------------------------------------------------------------------------------------------------

void rc_bjtc_stage_clear(void* handle) { law(handle).stage_clear(); }

// A node for a trajectory; `times` null means the caller could not sample it (`bad_ref` says why).
int rc_bjtc_stage_node(void* handle, size_t samples, size_t joints, const double* times, const double* positions,
                       const double* velocities, const double* accelerations, const double* effort, long long tag,
                       long long names, long long bad_ref) {
  if (times == nullptr || (positions == nullptr && joints > 0) || samples == 0) {
    return law(handle).stage_node(nullptr, nullptr, 0, names, bad_ref);
  }
  const robot_controllers::TrajectoryView view{times, positions, velocities, effort, samples, joints};
  return law(handle).stage_node(&view, accelerations, tag, names, 0);
}

int rc_bjtc_stage_holder(void* handle) { return law(handle).stage_holder(); }

int rc_bjtc_stage_trigger(void* handle, int node, double at_s, long long ref, long long name) {
  return law(handle).stage_trigger(node, at_s, ref, name) ? 1 : 0;
}

int rc_bjtc_stage_branch(void* handle, int node, double at_s, long long ref, long long name, int then) {
  return law(handle).stage_branch(node, at_s, ref, name, then) ? 1 : 0;
}

// --- inputs -----------------------------------------------------------------------------------------------------
// Each returns 0 when accepted, else a robot_controllers::PlanError code with `check` saying where.

int rc_bjtc_load(void* handle, int root, long long name, const double* path_tolerance_rad,
                 const double* max_effort_nm, int settings_error, robot_controllers::PlanCheck* check) {
  return static_cast<int>(law(handle).load(root, name, path_tolerance_rad, max_effort_nm, settings_error != 0, check));
}

int rc_bjtc_splice(void* handle, int root, int bad_time, double at_s, long long name,
                   robot_controllers::PlanCheck* check) {
  return static_cast<int>(law(handle).splice(root, bad_time != 0, at_s, name, check));
}

int rc_bjtc_arm(void* handle, int holder, robot_controllers::PlanCheck* check) {
  return static_cast<int>(law(handle).arm(holder, check));
}

size_t rc_bjtc_branch_names(const void* handle, long long* out, size_t capacity) {
  return law(handle).branch_names(out, capacity);
}

int rc_bjtc_disarm(void* handle, const unsigned char* drop, size_t count) {
  return law(handle).disarm(drop, count) ? 1 : 0;
}

// --- prediction and the tick ------------------------------------------------------------------------------------

int rc_bjtc_predict(const void* handle, double at_s, double* out_position, double* out_velocity) {
  return law(handle).predicted_state(at_s, out_position, out_velocity) ? 1 : 0;
}

int rc_bjtc_predict_accel(const void* handle, double at_s, double* out_acceleration) {
  return law(handle).predicted_accel(at_s, out_acceleration) ? 1 : 0;
}

// One tick: writes the command as one block (position at out[0, J), velocity at out[J, 2J), feed-forward at
// out[2J, 3J)) and returns BranchingJointTrajectoryController::tick's code.
int rc_bjtc_tick(void* handle, const double* measured_positions, double dt, double* out,
                 robot_controllers::GuardFn guard, void* context) {
  auto* state = static_cast<Handle*>(handle);
  auto& controller = state->controller;
  const long long started = thread_cpu_ns();
  const int code = controller.tick(measured_positions, dt, guard, context);
  state->law_cpu_ns = thread_cpu_ns() - started;
  if (code < 0 || (code & BranchingJointTrajectoryController::kIdle) != 0) return code;
  const std::size_t joints = controller.joints();
  const double* position = controller.position();
  const double* velocity = controller.velocity();
  const double* effort = controller.feedforward_effort();
  for (std::size_t joint = 0; joint < joints; ++joint) {
    out[joint] = position[joint];
    out[joints + joint] = velocity[joint];
    out[2 * joints + joint] = effort[joint];
  }
  return code;
}

// --- reading ----------------------------------------------------------------------------------------------------

void rc_bjtc_report(const void* handle, robot_controllers::BranchingReport* out) { law(handle).report(out); }

long long rc_bjtc_active_tag(const void* handle) { return law(handle).active_tag(); }
long long rc_bjtc_active_name(const void* handle) { return law(handle).active_name(); }
int rc_bjtc_active_input(const void* handle) { return law(handle).active_input(); }
double rc_bjtc_time(const void* handle) { return law(handle).time_s(); }
double rc_bjtc_clock(const void* handle) { return law(handle).clock_s(); }
double rc_bjtc_end_time(const void* handle) { return law(handle).end_time(); }
int rc_bjtc_worst_joint(const void* handle) { return law(handle).worst_joint(); }
double rc_bjtc_worst_error(const void* handle) { return law(handle).worst_error(); }
long long rc_bjtc_law_cpu_ns(const void* handle) { return static_cast<const Handle*>(handle)->law_cpu_ns; }

size_t rc_bjtc_event_count(const void* handle) { return law(handle).event_count(); }

size_t rc_bjtc_drain(void* handle, robot_controllers::BranchingEvent* out, size_t capacity, long long* out_list,
                     size_t list_capacity) {
  return law(handle).drain_events(out, capacity, out_list, list_capacity);
}

size_t rc_bjtc_live_refs(const void* handle, long long* out, size_t capacity) {
  return law(handle).live_refs(out, capacity);
}

size_t rc_bjtc_live_tags(const void* handle, long long* out, size_t capacity) {
  return law(handle).live_tags(out, capacity);
}

// --- additions (CONTRACT amendment 11): the Python law's effects, the state read where Python reads it, trigger
// payloads built as they fire, plan members that raised, re-entrant guards, and an unbounded event queue -------

namespace {

void write_command(const BranchingJointTrajectoryController& controller, double* out) {
  const std::size_t joints = controller.joints();
  const double* position = controller.position();
  const double* velocity = controller.velocity();
  const double* effort = controller.feedforward_effort();
  for (std::size_t joint = 0; joint < joints; ++joint) {
    out[joint] = position[joint];
    out[joints + joint] = velocity[joint];
    out[2 * joints + joint] = effort[joint];
  }
}

// A tick's code: written command and effects as the adapter reads them (| 64: `effects` was written).
int finish_code(void* handle, int code, const robot_controllers::EffectsCall& call, double* out,
                robot_controllers::EffectsOut* effects) {
  auto& controller = law(handle);
  if (code < 0) {
    call.write(effects);
    return code;
  }
  if ((code & BranchingJointTrajectoryController::kIdle) == 0) write_command(controller, out);
  if (call.any()) {
    call.write(effects);
    code |= 64;
  }
  return code;
}

}  // namespace

size_t rc_bjtc_effects_size(void) { return sizeof(robot_controllers::EffectsOut); }

void rc_bjtc_set_tolerances(void* handle, double continuity_tol_rad, double continuity_tol_rad_s) {
  law(handle).set_tolerances(continuity_tol_rad, continuity_tol_rad_s);
}

void rc_bjtc_set_time(void* handle, double time_s) { law(handle).set_time_s(time_s); }

void rc_bjtc_set_active_input(void* handle, int active_input) { law(handle).set_active_input(active_input); }

int rc_bjtc_stage_bad_triggers(void* handle, int node, long long error_ref) {
  return law(handle).stage_bad_triggers(node, error_ref) ? 1 : 0;
}

// A branch, with `error` a robot_controllers::BranchError (`then` -1 for a branch whose at_s raised).
int rc_bjtc_stage_branch2(void* handle, int node, double at_s, long long ref, long long name, int then, int error,
                          long long error_ref) {
  return law(handle).stage_branch_checked(node, at_s, ref, name, then, error, error_ref) ? 1 : 0;
}

int rc_bjtc_splice_check(const void* handle, int bad_time, double at_s, robot_controllers::PlanCheck* check) {
  return static_cast<int>(law(handle).splice_check(bad_time != 0, at_s, check));
}

int rc_bjtc_arm_check(const void* handle, double at_s, robot_controllers::PlanCheck* check) {
  return static_cast<int>(law(handle).arm_check(at_s, check));
}

int rc_bjtc_load2(void* handle, int root, long long name, const double* path_tolerance_rad,
                  const double* max_effort_nm, int settings_error, robot_controllers::PlanCheck* check,
                  robot_controllers::EffectsOut* effects) {
  const robot_controllers::EffectsCall call;
  const int code = static_cast<int>(law(handle).load(root, name, path_tolerance_rad, max_effort_nm, settings_error != 0, check));
  call.write(effects);
  return code;
}

int rc_bjtc_splice2(void* handle, int root, int bad_time, double at_s, long long name,
                    robot_controllers::PlanCheck* check, robot_controllers::EffectsOut* effects) {
  const robot_controllers::EffectsCall call;
  const int code = static_cast<int>(law(handle).splice(root, bad_time != 0, at_s, name, check));
  call.write(effects);
  return code;
}

int rc_bjtc_arm2(void* handle, int holder, robot_controllers::PlanCheck* check, robot_controllers::EffectsOut* effects) {
  const robot_controllers::EffectsCall call;
  const int code = static_cast<int>(law(handle).arm(holder, check));
  call.write(effects);
  return code;
}

// Returns 0 when idle, else 1 | 2 when `effects` was written.
int rc_bjtc_predict2(const void* handle, double at_s, double* out_position, double* out_velocity,
                     robot_controllers::EffectsOut* effects) {
  const robot_controllers::EffectsCall call;
  if (!law(handle).predicted_state(at_s, out_position, out_velocity)) return 0;
  if (!call.any()) return 1;
  call.write(effects);
  return 3;
}

int rc_bjtc_predict_accel2(const void* handle, double at_s, double* out_acceleration,
                           robot_controllers::EffectsOut* effects) {
  const robot_controllers::EffectsCall call;
  if (!law(handle).predicted_accel(at_s, out_acceleration)) return 0;
  if (!call.any()) return 1;
  call.write(effects);
  return 3;
}

// One tick with the state read in advance (`state`: StateRead bits) and trigger payloads built by `trigger` as
// they fire. Returns BranchingJointTrajectoryController::tick's code (| 64 when `effects` was written; always
// written for a negative code). kNeedState: read the state again and call rc_bjtc_tick_finish.
int rc_bjtc_tick2(void* handle, const double* measured_positions, int state, double dt, double* out,
                  robot_controllers::GuardFn guard, robot_controllers::TriggerFn trigger, void* context,
                  robot_controllers::EffectsOut* effects) {
  auto* held = static_cast<Handle*>(handle);
  const robot_controllers::EffectsCall call;
  const long long started = thread_cpu_ns();
  const int code = held->controller.tick(measured_positions, state, dt, guard, trigger, context);
  held->law_cpu_ns = thread_cpu_ns() - started;
  return finish_code(handle, code, call, out, effects);
}

int rc_bjtc_tick_finish(void* handle, const double* measured_positions, int state, double* out,
                        robot_controllers::EffectsOut* effects) {
  const robot_controllers::EffectsCall call;
  const int code = law(handle).tick_finish(measured_positions, state);
  return finish_code(handle, code, call, out, effects);
}

long long rc_bjtc_raised_ref(const void* handle) { return law(handle).raised_ref(); }

// How many events wait and how many list entries they carry (the room rc_bjtc_drain needs).
void rc_bjtc_backlog(const void* handle, size_t* events, size_t* entries) { law(handle).backlog(events, entries); }

// --- amendment 12: numpy's errors as they happen, written attributes, copies ----------------------------------

// What this library has beyond ABI 1: 2 = the calls below.
int rc_bjtc_features(void) { return 2; }

// See rc_jtc_set_numpy_sink: numpy's floating-point errors in the effects calls go to `sink` as they happen.
void rc_bjtc_set_numpy_sink(robot_controllers::NumpySink sink) { robot_controllers::numpy_sink = sink; }

// A continuity tolerance as the attribute holds it: quantity 0 position / 1 velocity, mode 0 off (None), 1 one
// value (values[0]), 2 one per joint (`count` values).
void rc_bjtc_set_tolerance(void* handle, int quantity, int mode, size_t count, const double* values) {
  law(handle).set_tolerance(quantity, mode, count, values);
}

// time_s with a mark naming a value the caller wrote that is not a float (0: a float).
void rc_bjtc_set_time2(void* handle, double time_s, int mark) { law(handle).set_time_s(time_s, mark); }
int rc_bjtc_time_mark(const void* handle) { return law(handle).time_mark(); }

// 0 running, 1 done, 2 aborted, 3 anything else the caller wrote.
void rc_bjtc_set_status(void* handle, int status) {
  law(handle).set_status(static_cast<robot_controllers::Status>(status));
}

long long rc_bjtc_starts(const void* handle) { return law(handle).starts(); }

// The law's state as bytes: returns how many; writes them when `capacity` is enough.
size_t rc_bjtc_save(const void* handle, unsigned char* out, size_t capacity) {
  const std::vector<unsigned char> bytes = law(handle).save();
  if (out != nullptr && capacity >= bytes.size()) std::memcpy(out, bytes.data(), bytes.size());
  return bytes.size();
}

// Returns 0 when the state was replaced by `data` (then rc_bjtc_rebind every trajectory), else -1, unchanged.
int rc_bjtc_restore(void* handle, const unsigned char* data, size_t size) {
  return law(handle).restore(data, size) ? 0 : -1;
}

void rc_bjtc_rebind(void* handle, long long tag, const double* times, const double* positions,
                    const double* velocities, const double* accelerations, const double* effort) {
  law(handle).rebind(tag, times, positions, velocities, accelerations, effort);
}

}  // extern "C"
