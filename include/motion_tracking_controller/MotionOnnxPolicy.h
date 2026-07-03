//
// Created by qiayuanl on 5/14/25.
//

#pragma once

#include <legged_rl_controllers/OnnxPolicy.h>

namespace legged {

class MotionOnnxPolicy : public OnnxPolicy {
 public:
  using SharedPtr = std::shared_ptr<MotionOnnxPolicy>;
  MotionOnnxPolicy(const std::string& modelPath, size_t startStep) : OnnxPolicy(modelPath), startStep_(startStep) {}

  void reset() override;
  vector_t forward(const vector_t& observations) override;

  std::string getAnchorBodyName() const { return anchorBodyName_; }
  std::vector<std::string> getBodyNames() const { return bodyNames_; }

  vector_t getJointPosition() const { return jointPosition_; }
  vector_t getJointVelocity() const { return jointVelocity_; }
  std::vector<vector3_t> getBodyPositions() const { return bodyPositions_; }
  std::vector<quaternion_t> getBodyOrientations() const { return bodyOrientations_; }
  size_t getTimeStep() const { return timeStep_; }
  // While held, forward() keeps evaluating at the current time_step instead of
  // advancing the motion clip (e.g. while a guardrail backup has authority).
  void setHoldTimeStep(bool hold) { holdTimeStep_ = hold; }

  void parseMetadata() override;

 protected:
  size_t timeStep_ = 0, startStep_ = 0;
  bool holdTimeStep_ = false;
  vector_t jointPosition_;
  vector_t jointVelocity_;
  std::vector<vector3_t> bodyPositions_;
  std::vector<quaternion_t> bodyOrientations_;
  std::string anchorBodyName_;
  std::vector<std::string> bodyNames_;
};

}  // namespace legged
