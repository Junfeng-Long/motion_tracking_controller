//
// Created by qiayuanl on 3/7/25.
//

#pragma once

#include "motion_tracking_controller/MotionOnnxPolicy.h"
#include "motion_tracking_controller/common.h"

#include <legged_rl_controllers/CommandManager.h>

#include <limits>
#include <utility>

namespace legged {

struct MotionTrackingDiagnostics {
  double jointPositionErrorNorm{std::numeric_limits<double>::quiet_NaN()};
  double jointVelocityErrorNorm{std::numeric_limits<double>::quiet_NaN()};
  double jointPositionErrorMax{std::numeric_limits<double>::quiet_NaN()};
  double anchorPositionErrorNorm{std::numeric_limits<double>::quiet_NaN()};
  double anchorOrientationErrorAngle{std::numeric_limits<double>::quiet_NaN()};
  double bodyPositionErrorNorm{std::numeric_limits<double>::quiet_NaN()};
  double bodyPositionErrorMax{std::numeric_limits<double>::quiet_NaN()};
  double bodyOrientationErrorAngleMax{std::numeric_limits<double>::quiet_NaN()};
};

class MotionCommandTerm : public CommandTerm {
 public:
  using SharedPtr = std::shared_ptr<MotionCommandTerm>;

  MotionCommandTerm(MotionCommandCfg cfg, MotionOnnxPolicy::SharedPtr motionPolicy)
      : cfg_(std::move(cfg)), motionPolicy_(std::move(motionPolicy)), anchorRobotIndex_(0), anchorMotionIndex_(0) {}

  vector_t getValue() override;

  // Safety reference blending: as blend -> 1 the reference morphs into "hold
  // holdJointPosition right where the robot is" (ref joints -> hold pose,
  // ref velocity -> 0, anchor error -> identity), so the tracking policy
  // itself produces the safe behavior instead of fighting the backup.
  void setSafetyBlend(double blend, const vector_t& holdJointPosition);
  const pinocchio::SE3& getWorldToInit() const { return worldToInit_; }
  void reset() override;

  MotionCommandCfg getCfg() const { return cfg_; }
  vector3_t getAnchorPositionLocal() const;
  vector_t getAnchorOrientationLocal() const;
  vector_t getRobotBodyPositionLocal() const;
  vector_t getRobotBodyOrientationLocal() const;
  MotionTrackingDiagnostics getDiagnostics(const vector_t& jointPosition,
                                           const vector_t& jointVelocity) const;

 protected:
  size_t getSize() const override { return 2 * model_->getNumJoints(); }

  MotionCommandCfg cfg_;
  MotionOnnxPolicy::SharedPtr motionPolicy_;

  size_t anchorRobotIndex_, anchorMotionIndex_;
  std::vector<size_t> bodyIndices_{};
  pinocchio::SE3 worldToInit_;
  double safetyBlend_{0.0};
  vector_t safetyHoldJointPosition_;
};

template <typename Scalar>
Eigen::Quaternion<Scalar> yawQuaternion(const Eigen::Quaternion<Scalar>& q) {
  Scalar yaw = std::atan2(Scalar(2) * (q.w() * q.z() + q.x() * q.y()), Scalar(1) - Scalar(2) * (q.y() * q.y() + q.z() * q.z()));
  Scalar half_yaw = yaw * Scalar(0.5);
  Eigen::Quaternion<Scalar> ret(std::cos(half_yaw), Scalar(0), Scalar(0), std::sin(half_yaw));
  return ret.normalized();
}
}  // namespace legged
