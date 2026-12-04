#include "dsp.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
namespace zv {
namespace {
constexpr double pi = 3.14159265358979323846;
using C = std::complex<double>;
void fft(std::vector<C> &a, bool inverse) {
  size_t n = a.size();
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1)
      j ^= bit;
    j ^= bit;
    if (i < j)
      std::swap(a[i], a[j]);
  }
  for (size_t len = 2; len <= n; len <<= 1) {
    double ang = (inverse ? 2 : -2) * pi / len;
    C root(std::cos(ang), std::sin(ang));
    for (size_t i = 0; i < n; i += len) {
      C w(1);
      for (size_t j = 0; j < len / 2; ++j) {
        C u = a[i + j], v = a[i + j + len / 2] * w;
        a[i + j] = u + v;
        a[i + j + len / 2] = u - v;
        w *= root;
      }
    }
  }
  if (inverse)
    for (auto &x : a)
      x /= n;
}
double window(size_t i) {
  return .5 - .5 * std::cos(2 * pi * i / kFft);
}
uint16_t u16(const std::vector<unsigned char> &b, size_t p) {
  return uint16_t(b[p]) | (uint16_t(b[p + 1]) << 8);
}
uint32_t u32(const std::vector<unsigned char> &b, size_t p) {
  return uint32_t(b[p]) | (uint32_t(b[p + 1]) << 8) | (uint32_t(b[p + 2]) << 16) |
         (uint32_t(b[p + 3]) << 24);
}
bool tag(const std::vector<unsigned char> &b, size_t p, const char *s) {
  return std::memcmp(b.data() + p, s, 4) == 0;
}
void finite(const std::vector<float> &x) {
  for (float v : x)
    if (!std::isfinite(v))
      throw std::runtime_error("non-finite sample");
}
} // namespace
std::vector<float> read_wav(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f)
    throw std::runtime_error("cannot open WAV");
  auto length = f.tellg();
  constexpr std::streamoff max_wav_bytes = 512LL * 1024 * 1024;
  if (length < 0 || length > max_wav_bytes)
    throw std::runtime_error("WAV file exceeds 512 MiB limit");
  f.seekg(0);
  std::vector<unsigned char> b(static_cast<size_t>(length));
  if (!b.empty() && !f.read(reinterpret_cast<char *>(b.data()), length))
    throw std::runtime_error("cannot read WAV");
  if (b.size() < 12 || !tag(b, 0, "RIFF") || !tag(b, 8, "WAVE"))
    throw std::runtime_error("invalid WAV header");
  uint64_t end = uint64_t(u32(b, 4)) + 8;
  if (end != b.size())
    throw std::runtime_error("invalid WAV RIFF length");
  bool have_fmt = false, have_data = false;
  uint16_t format = 0, channels = 0, bits = 0, align = 0;
  uint32_t sr = 0, byte_rate = 0;
  size_t data = 0, size = 0;
  for (size_t p = 12; p < end;) {
    if (end - p < 8)
      throw std::runtime_error("truncated WAV chunk header");
    uint32_t n = u32(b, p + 4);
    size_t body = p + 8;
    if (uint64_t(body) + n + (n & 1) > end)
      throw std::runtime_error("truncated WAV chunk");
    if (tag(b, p, "fmt ")) {
      if (have_fmt || n < 16)
        throw std::runtime_error("invalid WAV fmt");
      have_fmt = true;
      format = u16(b, body);
      channels = u16(b, body + 2);
      sr = u32(b, body + 4);
      byte_rate = u32(b, body + 8);
      align = u16(b, body + 12);
      bits = u16(b, body + 14);
    } else if (tag(b, p, "data")) {
      if (have_data)
        throw std::runtime_error("duplicate WAV data");
      have_data = true;
      data = body;
      size = n;
    }
    p = body + n + (n & 1);
  }
  if (!have_fmt || !have_data || channels != 1 || sr != kSampleRate ||
      !((format == 1 && bits == 16) || (format == 3 && bits == 32)) || align != bits / 8 ||
      byte_rate != sr * align || size % align)
    throw std::runtime_error("unsupported or corrupt WAV format; require mono 24k PCM16/float32");
  std::vector<float> out(size / align);
  for (size_t i = 0; i < out.size(); ++i) {
    if (format == 1) {
      uint16_t u = u16(b, data + 2 * i);
      int32_t v = u < 32768 ? u : int32_t(u) - 65536;
      out[i] = float(v) / 32768.f;
    } else {
      uint32_t u = u32(b, data + 4 * i);
      std::memcpy(&out[i], &u, 4);
    }
  }
  finite(out);
  return out;
}
float normalize_rms(std::vector<float> &s, float target) {
  if (!std::isfinite(target) || target <= 0)
    throw std::invalid_argument("invalid target RMS");
  if (s.empty())
    throw std::invalid_argument("empty audio");
  finite(s);
  double sum = 0;
  for (float x : s)
    sum += double(x) * x;
  float rms = float(std::sqrt(sum / s.size()));
  if (rms > 0 && rms < target) {
    float gain = target / rms;
    for (auto &x : s)
      x *= gain;
  }
  return rms;
}
void restore_reference_rms(std::vector<float> &s, float rms, float target) {
  if (!std::isfinite(rms) || rms < 0 || !std::isfinite(target) || target <= 0)
    throw std::invalid_argument("invalid reference RMS");
  if (rms < target)
    for (auto &x : s) x *= rms / target;
}
std::vector<std::complex<float>> stft(const std::vector<float> &s) {
  if (s.size() < 2)
    throw std::invalid_argument("reflect STFT requires at least two samples");
  finite(s);
  size_t frames = 1 + s.size() / kHop;
  if (frames > std::vector<std::complex<float>>().max_size() / kBins)
    throw std::length_error("STFT size overflow");
  std::vector<std::complex<float>> out(frames * kBins);
  auto reflect = [&](long long i) {
    long long n = static_cast<long long>(s.size()), period = 2 * (n - 1);
    i %= period;
    if (i < 0)
      i += period;
    if (i >= n)
      i = period - i;
    return s[static_cast<size_t>(i)];
  };
  std::vector<C> a(kFft);
  for (size_t t = 0; t < frames; ++t) {
    for (int j = 0; j < kFft; ++j)
      a[j] = double(reflect(static_cast<long long>(t * kHop + j) - kFft / 2)) * window(j);
    fft(a, false);
    for (int k = 0; k < kBins; ++k)
      out[t * kBins + k] = std::complex<float>(a[k]);
  }
  return out;
}
Mel compute_mel(const std::vector<float> &s) {
  if (s.size() < 2)
    throw std::invalid_argument("reflect STFT requires at least two samples");
  finite(s);
  // Sherpa v2.0.1 retains every center-padded STFT frame.
  size_t frames = 1 + s.size() / kHop;
  if (frames > std::numeric_limits<size_t>::max() / kMels ||
      frames * kMels > std::vector<float>().max_size())
    throw std::length_error("mel size overflow");
  Mel result{frames, std::vector<float>(frames * kMels)};
  double high = 1127 * std::log(1. + 12000. / 700.);
  double weights[kMels][kFft / 2];
  for (int m = 0; m < kMels; ++m) {
    auto hz_at = [&](int i) { return 700. * (std::exp(high * i / (kMels + 1) / 1127.) - 1.); };
    double a = hz_at(m), b = hz_at(m + 1), c = hz_at(m + 2);
    for (int k = 0; k < kFft / 2; ++k) {
      double hz = double(kSampleRate) * k / kFft;
      weights[m][k] = (hz > a && hz < c) ? (hz <= b ? (hz - a) / (b - a) : (c - hz) / (c - b)) : 0;
    }
  }
  auto reflect = [&](long long i) {
    long long n = static_cast<long long>(s.size()), period = 2 * (n - 1);
    i %= period;
    if (i < 0)
      i += period;
    if (i >= n)
      i = period - i;
    return s[static_cast<size_t>(i)];
  };
  std::vector<C> a(kFft);
  for (size_t t = 0; t < frames; ++t) {
    for (int j = 0; j < kFft; ++j)
      a[j] = double(reflect(static_cast<long long>(t * kHop + j) - kFft / 2)) * window(j);
    fft(a, false);
    for (int m = 0; m < kMels; ++m) {
      double sum = 0;
      for (int k = 0; k < kFft / 2; ++k)
        sum += std::abs(a[k]) * weights[m][k];
      result.values[t * kMels + m] = float(std::log(sum + 1e-10) * .1);
    }
  }
  return result;
}
std::vector<float> istft(const std::vector<float> &mag, const std::vector<float> &co,
                         const std::vector<float> &si, size_t frames) {
  if (!frames || frames > std::numeric_limits<size_t>::max() / kBins ||
      mag.size() != frames * kBins || co.size() != mag.size() || si.size() != mag.size())
    throw std::invalid_argument("invalid Vocos dimensions");
  finite(mag);
  finite(co);
  finite(si);
  if (frames > (std::numeric_limits<size_t>::max() - kFft) / kHop)
    throw std::invalid_argument("too many frames");
  size_t total = (frames - 1) * kHop + kFft;
  std::vector<double> out(total), ws(total);
  std::vector<C> a(kFft);
  for (size_t t = 0; t < frames; ++t) {
    for (int k = 0; k < kBins; ++k)
      a[k] = C(double(mag[k * frames + t]) * co[k * frames + t],
               double(mag[k * frames + t]) * si[k * frames + t]);
    for (int k = 1; k < kFft / 2; ++k)
      a[kFft - k] = std::conj(a[k]);
    fft(a, true);
    for (int j = 0; j < kFft; ++j) {
      double w = window(j);
      out[t * kHop + j] += a[j].real() * w;
      ws[t * kHop + j] += w * w;
    }
  }
  std::vector<float> r(total - kFft);
  for (size_t i = 0; i < r.size(); ++i)
    r[i] = float(out[i + kFft / 2] / std::max(ws[i + kFft / 2], 1e-8));
  return r;
}
void fade_edges(std::vector<float> &x, float ms) {
  if (!std::isfinite(ms) || ms < 0)
    throw std::invalid_argument("invalid fade");
  size_t n = size_t(kSampleRate * double(ms) / 1000);
  if (!n || x.size() < 2 * n)
    return;
  for (size_t i = 0; i < n; ++i) {
    float w = n == 1 ? 0.f : float(i) / float(n - 1);
    x[i] *= w;
    x[x.size() - 1 - i] *= w;
  }
}
std::vector<float> scale_silence(const std::vector<float> &x, float threshold, float amp,
                                 float scale, float fade_ms) {
  if (!std::isfinite(threshold) || !std::isfinite(amp) || !std::isfinite(scale) ||
      !std::isfinite(fade_ms) || threshold < 0 || amp < 0 || scale < 0 || scale > 1 || fade_ms < 0)
    throw std::invalid_argument("invalid silence options");
  finite(x);
  float peak = 0;
  for (float v : x)
    peak = std::max(peak, std::abs(v));
  float effective = std::min(amp, std::max(1e-4f, peak * .05f));
  size_t thr = size_t(threshold * kSampleRate), prev = 0;
  std::vector<std::pair<size_t, size_t>> spans;
  for (size_t i = 0; i < x.size();) {
    if (std::abs(x[i]) > effective) {
      ++i;
      continue;
    }
    size_t s = i;
    while (i < x.size() && std::abs(x[i]) <= effective)
      ++i;
    size_t len = i - s;
    if (len > thr) {
      size_t keep = std::max<size_t>(1, size_t(len * double(scale)));
      spans.emplace_back(prev, s + keep);
      prev = i;
    }
  }
  spans.emplace_back(prev, x.size());
  if (spans.size() == 1)
    return x;
  size_t fade = std::max<size_t>(1, size_t(kSampleRate * double(fade_ms) / 1000));
  std::vector<float> out(x.begin() + spans[0].first, x.begin() + spans[0].second);
  for (size_t j = 1; j < spans.size(); ++j) {
    auto [a, b] = spans[j];
    size_t n = std::min({fade, out.size(), b - a});
    if (n > 1) {
      for (size_t i = 0; i < n; ++i) {
        float w = float(i) / float(n - 1);
        out[out.size() - n + i] = out[out.size() - n + i] * (1 - w) + x[a + i] * w;
      }
      out.insert(out.end(), x.begin() + a + n, x.begin() + b);
    } else
      out.insert(out.end(), x.begin() + a, x.begin() + b);
  }
  return out;
}
} // namespace zv
