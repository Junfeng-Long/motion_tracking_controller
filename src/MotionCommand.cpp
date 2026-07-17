//
// Created by qiayuanl on 3/7/25.
//

#include "motion_tracking_controller/MotionCommand.h"

#include <algorithm>
#include <cmath>

namespace legged {
namespace {

double rotationAngle(const matrix3_t& rot) {
  const double trace = std::clamp((rot.trace() - 1.0) * 0.5, -1.0, 1.0);
  return std::acos(trace);
}

}  // namespace

void MotionCommandTerm::setSafetyBlend(double blend, const vector_t& holdJointPosition) {
  safetyBlend_ = std::clamp(blend, 0.0, 1.0);
  safetyHoldJointPosition_ = holdJointPosition;
}

vector_t MotionCommandTerm::getValue() {
  vector_t jointPosition = motionPolicy_->getJointPosition();
  vector_t jointVelocity = motionPolicy_->getJointVelocity();
  if (safetyBlend_ > 0.0) {
    if (safetyHoldJointPosition_.size() == jointPosition.size()) {
      jointPosition = (1.0 - safetyBlend_) * jointPosition + safetyBlend_ * safetyHoldJointPosition_;
    }
    jointVelocity *= (1.0 - safetyBlend_);
  }
  return (vector_t(getSize()) << jointPosition, jointVelocity).finished();
}

void MotionCommandTerm::reset() {
  const auto& pinModel = model_->getPinModel();
  bodyIndices_.clear();
  anchorRobotIndex_ = pinModel.getFrameId(cfg_.anchorBody);
  if (anchorRobotIndex_ >= pinModel.nframes) {
    throw std::runtime_error("Anchor body " + cfg_.anchorBody + " not found.");
  }
  for (const auto& bodyName : cfg_.bodyNames) {
    bodyIndices_.push_back(pinModel.getFrameId(bodyName));
    if (bodyIndices_.back() >= pinModel.nframes) {
      throw std::runtime_error("Frame " + bodyName + " not found.");
    }
  }
  anchorMotionIndex_ = cfg_.bodyNames.size();
  for (size_t i = 0; i < cfg_.bodyNames.size(); ++i) {
    if (cfg_.bodyNames[i] == cfg_.anchorBody) {
      anchorMotionIndex_ = i;
      break;
    }
  }
  if (anchorMotionIndex_ == cfg_.bodyNames.size()) {
    throw std::runtime_error("Anchor body " + cfg_.anchorBody + " not found in body names.");
  }

  // Move the whole motion frame s.t. the first frame of the motion is aligned with the current robot in position and yaw orientation.
  pinocchio::SE3 initToAnchor(motionPolicy_->getBodyOrientations()[anchorMotionIndex_], motionPolicy_->getBodyPositions()[anchorMotionIndex_]);
  pinocchio::SE3 worldToAnchor = model_->getPinData().oMf[anchorRobotIndex_];
  initToAnchor.rotation() = yawQuaternion(quaternion_t(initToAnchor.rotation()));
  worldToAnchor.rotation() = yawQuaternion(quaternion_t(worldToAnchor.rotation()));

  worldToInit_ = worldToAnchor * initToAnchor.inverse();

  std::cerr << initToAnchor << std::endl;
  std::cerr << worldToAnchor << std::endl;
  std::cerr << worldToInit_ << std::endl;
}

vector3_t MotionCommandTerm::getAnchorPositionLocal() const {
  const auto& data = model_->getPinData();
  const auto& anchorPoseReal = data.oMf[anchorRobotIndex_];

  const auto anchorPos = motionPolicy_->getBodyPositions()[anchorMotionIndex_];
  return (1.0 - safetyBlend_) * anchorPoseReal.actInv(worldToInit_.act(anchorPos));
}

vector_t MotionCommandTerm::getAnchorOrientationLocal() const {
  const auto& anchorPoseReal = model_->getPinData().oMf[anchorRobotIndex_];
  const pinocchio::SE3 anchorOri(motionPolicy_->getBodyOrientations()[anchorMotionIndex_], vector3_t::Zero());
  matrix3_t rot = anchorPoseReal.actInv(worldToInit_.act(anchorOri)).rotation();
  if (safetyBlend_ > 0.0) {
    // geodesic scaling toward identity: R -> exp((1-blend) * log(R))
    const Eigen::AngleAxisd aa(rot);
    rot = Eigen::AngleAxisd((1.0 - safetyBlend_) * aa.angle(), aa.axis()).toRotationMatrix();
  }
  vector_t rot6(6);
  rot6 << rot(0, 0), rot(0, 1), rot(1, 0), rot(1, 1), rot(2, 0), rot(2, 1);
  return rot6;
}

vector_t MotionCommandTerm::getRobotBodyPositionLocal() const {
  const auto& data = model_->getPinData();
  const auto& anchorPoseReal = data.oMf[anchorRobotIndex_];
  vector_t value(3 * cfg_.bodyNames.size());
  for (size_t i = 0; i < cfg_.bodyNames.size(); ++i) {
    const auto& bodyPoseLocal = anchorPoseReal.actInv(data.oMf[bodyIndices_[i]]);
    value.segment(3 * i, 3) = bodyPoseLocal.translation();
  }
  return value;
}

vector_t MotionCommandTerm::getRobotBodyOrientationLocal() const {
  const auto& data = model_->getPinData();
  const auto& anchorPoseReal = data.oMf[anchorRobotIndex_];
  vector_t value(6 * cfg_.bodyNames.size());
  for (size_t i = 0; i < cfg_.bodyNames.size(); ++i) {
    const auto rot = anchorPoseReal.actInv(data.oMf[bodyIndices_[i]]).rotation();
    vector_t rot6(6);
    rot6 << rot(0, 0), rot(0, 1), rot(1, 0), rot(1, 1), rot(2, 0), rot(2, 1);
    value.segment(i * 6, 6) = rot6;
  }
  return value;
}

MotionTrackingDiagnostics MotionCommandTerm::getDiagnostics(const vector_t& jointPosition,
                                                            const vector_t& jointVelocity) const {
  MotionTrackingDiagnostics diag;

  const vector_t refJointPosition = motionPolicy_->getJointPosition();
  if (jointPosition.size() == refJointPosition.size() && jointPosition.allFinite() && refJointPosition.allFinite()) {
    const vector_t error = jointPosition - refJointPosition;
    diag.jointPositionErrorNorm = error.norm();
    diag.jointPositionErrorMax = error.cwiseAbs().maxCoeff();
  }

  const vector_t refJointVelocity = motionPolicy_->getJointVelocity();
  if (jointVelocity.size() == refJointVelocity.size() && jointVelocity.allFinite() && refJointVelocity.allFinite()) {
    diag.jointVelocityErrorNorm = (jointVelocity - refJointVelocity).norm();
  }

  const auto& data = model_->getPinData();
  if (anchorRobotIndex_ >= data.oMf.size() ||
      anchorMotionIndex_ >= motionPolicy_->getBodyPositions().size() ||
      anchorMotionIndex_ >= motionPolicy_->getBodyOrientations().size()) {
    return diag;
  }

  const auto& anchorPoseReal = data.oMf[anchorRobotIndex_];
  pinocchio::SE3 anchorPoseRef(motionPolicy_->getBodyOrientations()[anchorMotionIndex_],
                               motionPolicy_->getBodyPositions()[anchorMotionIndex_]);
  anchorPoseRef = worldToInit_.act(anchorPoseRef);
  const auto anchorError = anchorPoseReal.actInv(anchorPoseRef);
  diag.anchorPositionErrorNorm = anchorError.translation().norm();
  diag.anchorOrientationErrorAngle = rotationAngle(anchorError.rotation());

  const auto& refBodyPositions = motionPolicy_->getBodyPositions();
  const auto& refBodyOrientations = motionPolicy_->getBodyOrientations();
  const size_t bodyCount = std::min({bodyIndices_.size(), refBodyPositions.size(), refBodyOrientations.size()});
  if (bodyCount == 0) {
    return diag;
  }

  double bodyPositionSquaredNorm = 0.0;
  double maxBodyPositionError = 0.0;
  double maxBodyOrientationError = 0.0;
  for (size_t i = 0; i < bodyCount; ++i) {
    if (bodyIndices_[i] >= data.oMf.size()) {
      continue;
    }
    const auto bodyPoseRealLocal = anchorPoseReal.actInv(data.oMf[bodyIndices_[i]]);
    pinocchio::SE3 bodyPoseRefWorld(refBodyOrientations[i], refBodyPositions[i]);
    bodyPoseRefWorld = worldToInit_.act(bodyPoseRefWorld);
    const auto bodyPoseRefLocal = anchorPoseRef.actInv(bodyPoseRefWorld);

    const double positionError = (bodyPoseRealLocal.translation() - bodyPoseRefLocal.translation()).norm();
    bodyPositionSquaredNorm += positionError * positionError;
    maxBodyPositionError = std::max(maxBodyPositionError, positionError);
    maxBodyOrientationError = std::max(
        maxBodyOrientationError,
        rotationAngle(bodyPoseRealLocal.rotation().transpose() * bodyPoseRefLocal.rotation()));
  }
  diag.bodyPositionErrorNorm = std::sqrt(bodyPositionSquaredNorm);
  diag.bodyPositionErrorMax = maxBodyPositionError;
  diag.bodyOrientationErrorAngleMax = maxBodyOrientationError;
  return diag;
}

}  // namespace legged
