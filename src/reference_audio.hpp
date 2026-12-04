#pragma once
#include <string>
#include <vector>

namespace zv {
struct ReferenceSegment {
  std::vector<float> samples;
  double source_duration_s;
  double selected_start_s;
  double selected_duration_s;
};
// RIFF/WAVE mono 24000 Hz PCM16 or IEEE float32 only. Seconds are rounded
// independently to the nearest sample, with half-samples rounded upward.
// duration == 0 selects the remainder. The selected duration must be 2..5 s.
// Float samples in the selected region must be finite. No resampling or gain.
ReferenceSegment read_reference_segment(const std::string &path, double start_seconds,
                                        double duration_seconds);
} // namespace zv
