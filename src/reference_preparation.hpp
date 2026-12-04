#pragma once

#include <string>
#include <vector>

namespace zv {

struct ReferencePreparationModels {
  std::string library;
  std::string separator;
  std::string recognizer;
  std::string tokens;
};

struct PreparedReference {
  std::vector<float> samples;
  std::string transcript;
  std::string asr_event;
};

PreparedReference prepare_reference(const std::vector<float> &samples, const std::string &transcript,
                                   const ReferencePreparationModels &models);

} // namespace zv
