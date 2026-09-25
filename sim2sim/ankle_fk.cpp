#include "ankle_fk.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace parallel_ankle {
namespace {

Vec3 add(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 scale(const Vec3& a, double s) { return {s * a[0], s * a[1], s * a[2]}; }
double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Vec3 mat_vec(const Mat3& m, const Vec3& v) {
  return {dot(m[0], v), dot(m[1], v), dot(m[2], v)};
}
Vec3 rotate(const Vec3& axis, double angle, const Vec3& vector) {
  const double c = std::cos(angle), s = std::sin(angle);
  return add(add(scale(vector, c), scale(cross(axis, vector), s)), scale(axis, (1.0 - c) * dot(axis, vector)));
}
Vec2 solve_vec(const Mat2& a, const Vec2& b) {
  const double det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
  if (std::abs(det) < 1e-12) throw std::runtime_error("ankle FK singular Jacobian");
  return {(b[0] * a[1][1] - a[0][1] * b[1]) / det, (a[0][0] * b[1] - b[0] * a[1][0]) / det};
}
Mat2 inverse_2x2(const Mat2& a) {
  const double det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
  if (std::abs(det) < 1e-12) throw std::runtime_error("ankle FK singular Jacobian");
  return {{{a[1][1] / det, -a[0][1] / det}, {-a[1][0] / det, a[0][0] / det}}};
}
Mat2 transpose(const Mat2& a) { return {{{a[0][0], a[1][0]}, {a[0][1], a[1][1]}}}; }
Vec2 mat_vec(const Mat2& m, const Vec2& v) { return {m[0][0] * v[0] + m[0][1] * v[1], m[1][0] * v[0] + m[1][1] * v[1]}; }

AnkleFK::Geometry geometry(bool right) {
  const Mat3 roll_rotation = {{{0.0, 0.0, 1.0}, {-1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}}};
  AnkleFK::Geometry g{
      {{{0.0, 0.12, right ? 0.007 : -0.007}, {0.0, 0.19, right ? -0.035 : 0.035}}},
      {{{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}}},
      {{{-0.04, 0.0017, right ? 0.01 : -0.01}, {-0.04, -0.0017, right ? -0.013 : 0.013}}},
      {{{0.0, right ? -0.0325 : 0.0325, -0.0545}, {0.0, right ? 0.0325 : -0.0325, -0.0545}}},
      {{0.1783, 0.1117}},
      {{0.0, 0.3, right ? -0.03 : 0.03}},
      {{0.0, 0.0, 1.0}},
      {{0.0145, 0.0, right ? 0.0145 : -0.0145}},
      roll_rotation,
      {{0.0, 0.0, right ? 1.0 : -1.0}},
      {{{-0.43, 0.52}, {-0.26, 0.26}}},
      {{{-0.43, 0.52}, {-0.52, 0.43}}},
  };
  return g;
}

}  // namespace

AnkleFK AnkleFK::left() { return AnkleFK(geometry(false)); }
AnkleFK AnkleFK::right() { return AnkleFK(geometry(true)); }

void AnkleFK::constraint_terms(const Vec2& motor_q, const Vec2& virtual_q, Vec2& residual, Mat2& fm, Mat2& fv) const {
  std::array<Vec3, 2> rocker{}, motor_derivative{}, foot{}, dp{}, dr{};
  for (int i = 0; i < 2; ++i) {
    const Vec3 arm = rotate(geometry_.motor_axis[i], motor_q[i], geometry_.rod_ball_center[i]);
    rocker[i] = add(geometry_.motor_origin[i], arm);
    motor_derivative[i] = cross(geometry_.motor_axis[i], arm);
    const Vec3 roll_arm = rotate(geometry_.roll_axis, virtual_q[1], geometry_.foot_anchor[i]);
    const Vec3 pitch_local = add(geometry_.roll_origin, mat_vec(geometry_.roll_rotation, roll_arm));
    const Vec3 pitch_arm = rotate(geometry_.pitch_axis, virtual_q[0], pitch_local);
    foot[i] = add(geometry_.pitch_origin, pitch_arm);
    dp[i] = cross(geometry_.pitch_axis, pitch_arm);
    const Vec3 dr_local = mat_vec(geometry_.roll_rotation, cross(geometry_.roll_axis, roll_arm));
    dr[i] = rotate(geometry_.pitch_axis, virtual_q[0], dr_local);
  }
  for (int i = 0; i < 2; ++i) {
    const Vec3 delta = sub(foot[i], rocker[i]);
    residual[i] = 0.5 * (dot(delta, delta) - geometry_.rod_length[i] * geometry_.rod_length[i]);
    fm[i][0] = 0.0;
    fm[i][1] = 0.0;
    fm[i][i] = -dot(delta, motor_derivative[i]);
    fv[i][0] = dot(delta, dp[i]);
    fv[i][1] = dot(delta, dr[i]);
  }
}

Vec2 AnkleFK::solve(const Vec2& motor_q, const Vec2& initial_virtual_q, int max_iterations, double tolerance) const {
  for (int i = 0; i < 2; ++i) {
    if (motor_q[i] < geometry_.motor_limits[i][0] || motor_q[i] > geometry_.motor_limits[i][1]) {
      throw std::out_of_range("motor position outside MJCF limits");
    }
  }
  Vec2 q = initial_virtual_q;
  for (int iteration = 0; iteration < max_iterations; ++iteration) {
    Vec2 residual{};
    Mat2 fm{}, fv{};
    constraint_terms(motor_q, q, residual, fm, fv);
    if (std::max(std::abs(residual[0]), std::abs(residual[1])) < tolerance) return q;
    const Vec2 step = solve_vec(fv, residual);
    for (int i = 0; i < 2; ++i) q[i] = std::clamp(q[i] - std::clamp(step[i], -0.15, 0.15), geometry_.virtual_limits[i][0], geometry_.virtual_limits[i][1]);
  }
  Vec2 residual{};
  Mat2 fm{}, fv{};
  constraint_terms(motor_q, q, residual, fm, fv);
  if (std::max(std::abs(residual[0]), std::abs(residual[1])) >= tolerance) throw std::runtime_error("ankle FK did not converge");
  return q;
}

Mat2 AnkleFK::jacobian(const Vec2& motor_q, const Vec2& virtual_q) const {
  Vec2 residual{};
  Mat2 fm{}, fv{};
  constraint_terms(motor_q, virtual_q, residual, fm, fv);
  const Mat2 inv_fv = inverse_2x2(fv);
  Mat2 result{};
  for (int r = 0; r < 2; ++r) for (int c = 0; c < 2; ++c) result[r][c] = -(inv_fv[r][0] * fm[0][c] + inv_fv[r][1] * fm[1][c]);
  return result;
}

Vec2 AnkleFK::virtual_velocity(const Vec2& motor_q, const Vec2& motor_dq, const Vec2& virtual_q) const {
  return mat_vec(jacobian(motor_q, virtual_q), motor_dq);
}

Vec2 AnkleFK::motor_torque(const Vec2& motor_q, const Vec2& virtual_q, const Vec2& virtual_torque) const {
  return mat_vec(transpose(jacobian(motor_q, virtual_q)), virtual_torque);
}

}  // namespace parallel_ankle
