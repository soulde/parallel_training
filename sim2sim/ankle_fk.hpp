#pragma once

#include <array>

namespace parallel_ankle {

using Vec2 = std::array<double, 2>;
using Vec3 = std::array<double, 3>;
using Mat2 = std::array<Vec2, 2>;
using Mat3 = std::array<Vec3, 3>;

class AnkleFK {
 public:
  struct Geometry {
    std::array<Vec3, 2> motor_origin;
    std::array<Vec3, 2> motor_axis;
    std::array<Vec3, 2> rod_ball_center;
    std::array<Vec3, 2> foot_anchor;
    Vec2 rod_length;
    Vec3 pitch_origin;
    Vec3 pitch_axis;
    Vec3 roll_origin;
    Mat3 roll_rotation;
    Vec3 roll_axis;
    Mat2 virtual_limits;
    Mat2 motor_limits;
  };

  static AnkleFK left();
  static AnkleFK right();

  Vec2 solve(const Vec2& motor_q, const Vec2& initial_virtual_q = {0.0, 0.0}, int max_iterations = 30,
             double tolerance = 1e-10) const;
  Mat2 jacobian(const Vec2& motor_q, const Vec2& virtual_q) const;
  Vec2 virtual_velocity(const Vec2& motor_q, const Vec2& motor_dq, const Vec2& virtual_q) const;
  Vec2 motor_torque(const Vec2& motor_q, const Vec2& virtual_q, const Vec2& virtual_torque) const;

 private:
  Geometry geometry_;
  explicit AnkleFK(const Geometry& geometry) : geometry_(geometry) {}
  void constraint_terms(const Vec2& motor_q, const Vec2& virtual_q, Vec2& residual, Mat2& fm, Mat2& fv) const;
};

}  // namespace parallel_ankle
