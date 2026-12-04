#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace zipvoice {
// Single producer and single consumer. Join both before destroying the queue.
class PcmQueue {
public:
  explicit PcmQueue(int sample_rate = 24000, double capacity_seconds = 10,
                    double startup_seconds = 1, double minimum_start_delay_seconds = 0)
      : capacity_(samples(sample_rate, capacity_seconds)),
        startup_(startup_samples(sample_rate, capacity_seconds, startup_seconds)),
        delay_(delay_value(minimum_start_delay_seconds)), data_(capacity_) {
    if (startup_ > capacity_)
      throw std::invalid_argument("startup exceeds queue capacity");
  }
  bool push(const float *src, std::size_t count) {
    if (count && !src)
      throw std::invalid_argument("null PCM input");
    std::size_t offset = 0;
    std::unique_lock<std::mutex> lock(mutex_);
    while (offset < count) {
      changed_.wait(lock, [&] { return cancelled_ || finished_ || size_ < capacity_; });
      if (cancelled_ || finished_)
        return false;
      const auto n = std::min({count - offset, capacity_ - size_, capacity_ - tail_});
      std::copy_n(src + offset, n, data_.data() + tail_);
      if (!received_) {
        first_push_ = std::chrono::steady_clock::now();
        received_ = true;
      }
      tail_ = (tail_ + n) % capacity_;
      size_ += n;
      offset += n;
      changed_.notify_all();
    }
    return !cancelled_ && !finished_;
  }
  // Never waits for PCM and never allocates. Returns actual samples, padding remainder with zeros.
  std::size_t read(float *dst, std::size_t count) {
    if (count && !dst)
      throw std::invalid_argument("null PCM output");
    std::lock_guard<std::mutex> lock(mutex_);
    if (count)
      std::fill_n(dst, count, 0.0f);
    if (cancelled_ || !count)
      return 0;
    if (!started_) {
      if (!finished_ &&
          (!size_ || size_ < startup_ || !received_ ||
           std::chrono::duration<double>(std::chrono::steady_clock::now() - first_push_).count() <
               delay_))
        return 0;
      started_ = true;
    }
    const std::size_t actual = std::min(count, size_);
    const std::size_t first = std::min(actual, capacity_ - head_);
    if (first)
      std::copy_n(data_.data() + head_, first, dst);
    if (actual > first)
      std::copy_n(data_.data(), actual - first, dst + first);
    head_ = (head_ + actual) % capacity_;
    size_ -= actual;
    if (!finished_)
      underruns_ += count - actual;
    changed_.notify_all();
    return actual;
  }
  void finish() {
    std::lock_guard<std::mutex> lock(mutex_);
    finished_ = true;
    changed_.notify_all();
  }
  void cancel() {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelled_ = true;
    size_ = 0;
    head_ = tail_ = 0;
    changed_.notify_all();
  }
  std::size_t buffered() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return size_;
  }
  bool started() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return started_;
  }
  std::size_t underrun_samples() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return underruns_;
  }

private:
  static std::size_t startup_samples(int rate, double capacity, double startup) {
    if (!std::isfinite(capacity) || !std::isfinite(startup) || startup > capacity)
      throw std::invalid_argument("startup exceeds queue capacity");
    if (startup == 0)
      return 0;
    return samples(rate, startup);
  }
  static double delay_value(double delay) {
    if (!std::isfinite(delay) || delay < 0 || delay > 60)
      throw std::invalid_argument("invalid PCM start delay");
    return delay;
  }
  static std::size_t samples(int rate, double seconds) {
    if (rate <= 0 || !std::isfinite(seconds) || seconds <= 0 ||
        static_cast<long double>(rate) * seconds > std::numeric_limits<std::size_t>::max())
      throw std::invalid_argument("invalid PCM queue duration or sample rate");
    const auto n = static_cast<std::size_t>(static_cast<long double>(rate) * seconds);
    if (!n)
      throw std::invalid_argument("PCM queue duration rounds to zero samples");
    return n;
  }
  const std::size_t capacity_, startup_;
  const double delay_;
  std::vector<float> data_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::size_t head_ = 0, tail_ = 0, size_ = 0, underruns_ = 0;
  std::chrono::steady_clock::time_point first_push_{};
  bool received_ = false, started_ = false, finished_ = false, cancelled_ = false;
};
} // namespace zipvoice
