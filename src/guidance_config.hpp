#pragma once
#include <cmath>
#include <stdexcept>
#include <nlohmann/json.hpp>

namespace zv {
inline float guidance_from_config(const nlohmann::json &config) {
  auto it = config.find("guidance_scale");
  if (it == config.end()) return 1.f;
  if (!it->is_number()) throw std::invalid_argument("invalid: guidance_scale must be a number from 0 to 10");
  double value = it->get<double>();
  if (!std::isfinite(value) || value < 0. || value > 10.)
    throw std::invalid_argument("invalid: guidance_scale must be finite and from 0 to 10");
  return static_cast<float>(value);
}
}
