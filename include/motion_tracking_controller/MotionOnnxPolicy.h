//
// Created by qiayuanl on 5/14/25.
//

#pragma once

#include <legged_rl_controllers/OnnxPolicy.h>

namespace legged {

class MotionOnnxPolicy : public OnnxPolicy {
 public:
  using SharedPtr = std::shared_ptr<MotionOnnxPolicy>;
  MotionOnnxPolicy(const std::string& modelPath, size_t startStep, int intraOpThreads = 1)
      : OnnxPolicy(modelPath, intraOpThreads), startStep_(startStep) {}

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
  // Reference time dilation: the clip index advances by scale (in [0,1])
  // rows per control cycle, accumulated fractionally. 1 = nominal rate,
  // 0 = paused (the freeze is the scale=0 limit).
  void setTimeScale(double scale) { timeScale_ = scale < 0.0 ? 0.0 : (scale > 1.0 ? 1.0 : scale); }
  // Jump the clip cursor (used by the shadow nominal rollout to start at the
  // live controller's current step).
  void setTimeStep(size_t step) {
    timeStep_ = step;
    timeAccumulator_ = 0.0;
  }

  void parseMetadata() override;

 protected:
  size_t timeStep_ = 0, startStep_ = 0;
  bool holdTimeStep_ = false;
  double timeScale_ = 1.0;
  double timeAccumulator_ = 0.0;
  vector_t jointPosition_;
  vector_t jointVelocity_;
  std::vector<vector3_t> bodyPositions_;
  std::vector<quaternion_t> bodyOrientations_;
  std::string anchorBodyName_;
  std::vector<std::string> bodyNames_;
};

}  // namespace legged
