#include "boundary_cleanup.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace zipvoice {
namespace {
void validate(const std::vector<float>& x) {
  if (x.empty()) throw std::invalid_argument("empty PCM");
  for (float v : x) if (!std::isfinite(v)) throw std::invalid_argument("nonfinite PCM");
}
size_t samples(int rate, float ms) { return size_t(std::lround(rate * ms / 1000.0)); }
double rms(const float* p, size_t n) {
  if (!n) return 0;
  double sum = 0; for (size_t i = 0; i < n; ++i) sum += double(p[i]) * p[i];
  return std::sqrt(sum / n);
}
std::vector<double> frames(const std::vector<float>& x, size_t step, size_t limit) {
  std::vector<double> out;
  for (size_t i = 0; i < limit; i += step)
    out.push_back(rms(x.data()+i, std::min(step, limit-i)));
  return out;
}
// Real-spectrum energy ratio via zero-padded radix-2 FFT.
bool speech_like(const std::vector<float>& x, size_t n, int rate) {
  size_t fft_size = 1;
  while (fft_size < n) fft_size <<= 1;
  std::vector<std::complex<double>> spectrum(fft_size);
  for (size_t i = 0; i < n; ++i) spectrum[i] = x[i];
  for (size_t i = 1, j = 0; i < fft_size; ++i) {
    size_t bit = fft_size >> 1;
    while (j & bit) { j ^= bit; bit >>= 1; }
    j ^= bit;
    if (i < j) std::swap(spectrum[i], spectrum[j]);
  }
  constexpr double pi = 3.14159265358979323846;
  for (size_t len = 2; len <= fft_size; len <<= 1) {
    const double angle = -2 * pi / len;
    const std::complex<double> root(std::cos(angle), std::sin(angle));
    for (size_t start = 0; start < fft_size; start += len) {
      std::complex<double> w(1, 0);
      for (size_t j = 0; j < len / 2; ++j) {
        const auto even = spectrum[start+j];
        const auto odd = spectrum[start+j+len/2] * w;
        spectrum[start+j] = even + odd;
        spectrum[start+j+len/2] = even - odd;
        w *= root;
      }
    }
  }
  double high = 0, total = 0;
  for (size_t k = 0; k <= fft_size / 2; ++k) {
    double power = std::norm(spectrum[k]);
    if (!std::isfinite(power)) throw std::invalid_argument("nonfinite FFT energy");
    // Non-DC/non-Nyquist bins represent their negative-frequency partner.
    if (k != 0 && k != fft_size / 2) power *= 2;
    total += power;
    if (double(k) * rate / fft_size > 2000) high += power;
  }
  if (!std::isfinite(total) || !std::isfinite(high)) throw std::invalid_argument("nonfinite FFT energy");
  if (total > 0 && high / total > .10) return true;
  size_t lo = std::max<size_t>(1, size_t(std::ceil(rate / 500.0)));
  size_t hi = std::min(n > 0 ? n-1 : 0, size_t(rate / 60));
  for (size_t lag = lo; lag <= hi; ++lag) {
    double cross = 0, a = 0, b = 0;
    for (size_t i = lag; i < n; ++i) {
      cross += double(x[i])*x[i-lag]; a += double(x[i])*x[i]; b += double(x[i-lag])*x[i-lag];
    }
    if (a > 0 && b > 0 && cross / std::sqrt(a*b) > .30) return true;
  }
  return false;
}
size_t transient_cut(const std::vector<float>& x, int rate) {
  size_t step = std::max<size_t>(1, samples(rate, 5));
  size_t window = std::min(x.size(), samples(rate, 1200));
  auto f = frames(x, step, window);
  size_t early = std::min(f.size(), size_t(60));
  if (early < 3) return 0;
  auto peak_it = std::max_element(f.begin(), f.begin()+early);
  size_t peak = size_t(peak_it-f.begin());
  double all_peak = *std::max_element(f.begin(), f.end());
  if (peak < 2 || *peak_it < all_peak*.5 || *peak_it <= 1e-4) return 0;
  size_t end = std::min(f.size(), size_t(84));
  size_t valley = peak+1;
  while (valley < end && f[valley] >= *peak_it*.2) ++valley;
  if (valley == end) return 0;
  size_t cut = std::min({valley*step, samples(rate, 420), size_t(x.size()*.30)});
  if (cut <= samples(rate, 20) || speech_like(x, cut, rate)) return 0;
  return cut;
}
}
std::vector<float> cleanup_boundaries(const std::vector<float>& pcm, const BoundaryOptions& o, BoundaryStats* stats) {
  validate(pcm);
  if (o.sample_rate < 8000 || o.sample_rate > 192000 || !std::isfinite(o.keep_ms) || o.keep_ms < 0 || o.keep_ms > 10000)
    throw std::invalid_argument("invalid boundary options");
  BoundaryStats s;
  std::vector<float> x = pcm;
  if (o.trim_lead) {
    s.transient_removed = transient_cut(x, o.sample_rate);
    if (s.transient_removed) {
      x.erase(x.begin(), x.begin()+s.transient_removed);
      size_t fade = std::min(x.size(), samples(o.sample_rate, 5));
      for (size_t i=0; i<fade; ++i) x[i] *= float(i+1)/float(fade);
    }
  }
  size_t step = std::max<size_t>(1, samples(o.sample_rate, 10));
  auto f = frames(x, step, x.size());
  double threshold = std::max(std::min(*std::max_element(f.begin(), f.end())*.03, 1e-3), 1e-4);
  size_t first = 0, last = f.size();
  while (first < last && f[first] < threshold) ++first;
  while (last > first && f[last-1] < threshold) --last;
  if (first < last) {
    size_t keep = samples(o.sample_rate, o.keep_ms);
    size_t begin = first*step > keep ? first*step-keep : 0;
    size_t end = std::min(x.size(), last*step + std::min(keep, x.size()));
    // Bound analysis to the deleted portion nearest each speech boundary.
    const size_t guard_window = samples(o.sample_rate, 420);
    auto protected_edge = [&](size_t start, size_t finish) {
      if (finish <= start || rms(x.data()+start, finish-start) <= 1e-4) return false;
      std::vector<float> candidate(x.begin()+start, x.begin()+finish);
      return speech_like(candidate, candidate.size(), o.sample_rate);
    };
    if (begin && protected_edge(begin > guard_window ? begin-guard_window : 0, begin)) {
      begin = 0;
      s.leading_protected = true;
    }
    if (end < x.size() && protected_edge(end, end + std::min(guard_window, x.size()-end))) {
      end = x.size();
      s.trailing_protected = true;
    }
    s.leading_removed = begin; s.trailing_removed = x.size()-end;
    x = std::vector<float>(x.begin()+begin, x.begin()+end);
  }
  if (stats) *stats = s;
  return x;
}
PcmJoiner::PcmJoiner(int sample_rate) : sample_rate_(sample_rate) {
  if (sample_rate < 8000 || sample_rate > 192000) throw std::invalid_argument("invalid sample rate");
}
void PcmJoiner::reset() noexcept { tail_.clear(); finalized_ = false; }
std::vector<float> PcmJoiner::push(const std::vector<float>& pcm, bool final) {
  validate(pcm);
  if (finalized_) throw std::logic_error("joiner already finalized");
  std::vector<float> joined = tail_;
  size_t n = std::min({samples(sample_rate_, 5), tail_.size(), pcm.size()});
  // Absolute threshold is conservative: voiced material is never deliberately overlapped.
  if (n && rms(tail_.data()+tail_.size()-n,n) < 1e-3 && rms(pcm.data(),n) < 1e-3) {
    for (size_t i=0; i<n; ++i) {
      float w = float(i+1)/float(n+1);
      joined[joined.size()-n+i] = tail_[tail_.size()-n+i]*(1-w) + pcm[i]*w;
    }
  } else n = 0;
  joined.insert(joined.end(), pcm.begin()+n, pcm.end());
  size_t hold = final ? 0 : std::min(joined.size()/2, samples(sample_rate_,20));
  size_t emit = joined.size()-hold;
  std::vector<float> out(joined.begin(), joined.begin()+emit);
  tail_.assign(joined.begin()+emit, joined.end());
  finalized_ = final;
  return out;
}
}
