#pragma once
#include <atomic>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>
namespace zv {
enum class Mode { Punctuation, Fixed10 };
struct Segment {
  std::size_t index;
  std::string text;
  std::size_t characters;
  int generation;
};
std::vector<Segment> plan_text(const std::string &, Mode);
std::vector<int> select_buckets(int prompt_frames, const std::vector<int> &stock, Mode);
struct SegmentMetrics {
  int core = -1;
  double decode_start = 0, decode_end = 0, post_start = 0, post_end = 0;
  std::size_t pcm_samples = 0;
};
struct Metrics {
  std::vector<SegmentMetrics> segments;
  double first_callback = -1, final_callback = -1;
  std::size_t pcm_samples = 0, peak_inflight = 0;
  bool cancelled = false;
};
using Decoder = std::function<std::vector<float>(int, const Segment &, const std::atomic_bool &)>;
using Post = std::function<std::vector<float>(const Segment &, std::vector<float>,
                                              const std::atomic_bool &)>;
using Callback = std::function<bool(const Segment &, const std::vector<float> &)>;
// Callbacks occur on the calling thread. A callback is committed when selected under the
// scheduler lock: an error/cancel after that point may let this callback finish. No
// later callback is committed. Backends check cancel at their step boundaries.
Metrics run_stream(const std::vector<Segment> &, Decoder, Post, Callback, std::atomic_bool &cancel,
                   std::size_t max_inflight = 6, int decoder_workers = 3, int cpu_workers = 2,
                   bool prioritize_first_segment = false);
} // namespace zv
