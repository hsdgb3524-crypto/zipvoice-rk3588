#pragma once
#include <cstddef>
#include <vector>

namespace zipvoice {
struct BoundaryOptions {
  int sample_rate = 24000;
  float keep_ms = 60;
  bool trim_lead = false;
};
struct BoundaryStats {
  size_t leading_removed = 0, trailing_removed = 0, transient_removed = 0;
  bool leading_protected = false, trailing_protected = false;
};
std::vector<float> cleanup_boundaries(const std::vector<float>& pcm,
                                     const BoundaryOptions& options = {},
                                     BoundaryStats* stats = nullptr);

// push emits at least half and holds at most 20 ms; final flushes it.
// reset discards pending tail.
// Low-energy joins overlap by at most 5 ms, otherwise sample count is preserved.
class PcmJoiner {
 public:
  explicit PcmJoiner(int sample_rate = 24000);
  std::vector<float> push(const std::vector<float>& pcm, bool final);
  void reset() noexcept;
  size_t held_samples() const noexcept { return tail_.size(); }
 private:
  int sample_rate_;
  bool finalized_ = false;
  std::vector<float> tail_;
};
}
