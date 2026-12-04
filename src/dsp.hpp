#pragma once
#include <complex>
#include <cstddef>
#include <string>
#include <vector>
namespace zv {
constexpr int kSampleRate = 24000, kFft = 1024, kHop = 256, kBins = 513, kMels = 100;
struct Mel {
  size_t frames;
  std::vector<float> values;
}; // frame-major [frames,100]
std::vector<float> read_wav(const std::string &path); // strict mono 24k PCM16 or float32
float normalize_rms(std::vector<float> &samples, float target = 0.1f); // returns original RMS
void restore_reference_rms(std::vector<float> &samples, float original_rms, float target = 0.1f);
// Frame-major complex spectrum [frames,513].
std::vector<std::complex<float>> stft(const std::vector<float> &samples);
Mel compute_mel(const std::vector<float> &samples);
// Input arrays are bin-major [513,frames], output length (frames-1)*256.
std::vector<float> istft(const std::vector<float> &mag, const std::vector<float> &cosine,
                         const std::vector<float> &sine, size_t frames);
void fade_edges(std::vector<float> &samples, float milliseconds = 3.0f);
std::vector<float> scale_silence(const std::vector<float> &samples, float threshold_seconds = 0.2f,
                                 float amplitude = 0.01f, float scale = 0.2f, float fade_ms = 4.0f);
} // namespace zv
