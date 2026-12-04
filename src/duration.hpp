#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace zv {
// Verified against both listed encoders (32 ORT cases each). The ONNX wrapper
// rescales the complete prompt+target sequence. Preserve each FP32 rounding.
inline bool has_verified_encoder_duration(const std::string &sha) {
  return sha == "f2de9a761a85e5ddd125dee6e05bad1c7ee92c11b83b4d775dab216a6aa41379" ||
         sha == "495eca2d5f8a911f5c361bcce5bd55cdd2508ccdd26ce3e9bf1d3c29eb974861";
}
inline int predict_encoder_frames(int prompt_frames, size_t prompt_tokens,
                                  size_t target_tokens, float speed) {
  if (prompt_frames <= 0 || !prompt_tokens || !target_tokens ||
      prompt_tokens > 100000 || target_tokens > 100000 ||
      !std::isfinite(speed) || speed <= 0)
    throw std::invalid_argument("invalid encoder duration arguments");
  volatile float ratio = static_cast<float>(prompt_frames) / static_cast<float>(prompt_tokens);
  volatile float complete = ratio * static_cast<float>(prompt_tokens + target_tokens);
  volatile float scaled = complete / speed;
  if (!std::isfinite(scaled) || scaled <= 0 || scaled > 100000)
    throw std::invalid_argument("encoder duration outside supported bounds");
  return static_cast<int>(std::ceil(scaled));
}
} // namespace zv
