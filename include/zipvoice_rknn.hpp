#ifndef ZIPVOICE_RKNN_HPP
#define ZIPVOICE_RKNN_HPP
#include "zipvoice_rknn.h"
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace zipvoice {
// Transcript must match the selected mono 24 kHz PCM16/float32 WAV segment.
// Caller supplies it manually; duration 0 selects the remainder (2..5 seconds).
struct Reference { std::string audio, transcript; double start_s = 0, duration_s = 0; };
class Engine {
  zv_handle *h_ = nullptr;
  using Getter = size_t (*)(zv_handle *, char *, size_t);
  std::string get(Getter f) const {
    size_t n = f(h_, nullptr, 0);
    if (!n)
      return {};
    for (int attempt = 0; attempt < 4; ++attempt) {
      std::vector<char> data(n);
      size_t required = f(h_, data.data(), data.size());
      if (!required)
        return {};
      if (required <= data.size())
        return std::string(data.data());
      n = required;
    }
    throw std::runtime_error("ZipVoice metadata changed repeatedly during read");
  }
  void check(zv_status s) const {
    if (s != ZV_OK) {
      auto e = get(zv_last_error);
      throw std::runtime_error(e.empty() ? "ZipVoice operation failed" : e);
    }
  }

public:
  using Callback = std::function<bool(const float *, size_t, int, size_t, const std::string &)>;
  explicit Engine(const std::string &manifest) {
    char err[2048] = {};
    h_ = zv_create(manifest.c_str(), err, sizeof(err));
    if (!h_)
      throw std::runtime_error(err[0] ? err : "ZipVoice create failed");
  }
  Engine(const std::string &manifest, const Reference &reference,
         const std::string &mode = "punctuation") {
    char err[2048] = {};
    h_ = zv_create_reference(manifest.c_str(), reference.audio.c_str(), reference.start_s,
                             reference.duration_s, reference.transcript.c_str(), mode.c_str(), err, sizeof(err));
    if (!h_) throw std::runtime_error(err[0] ? err : "ZipVoice reference create failed");
  }
  ~Engine() {
    if (h_)
      (void)zv_destroy(h_);
  }
  Engine(const Engine &) = delete;
  Engine &operator=(const Engine &) = delete;
  Engine(Engine &&other) noexcept : h_(std::exchange(other.h_, nullptr)) {}
  Engine &operator=(Engine &&other) noexcept {
    if (this != &other) {
      if (h_)
        (void)zv_destroy(h_);
      h_ = std::exchange(other.h_, nullptr);
    }
    return *this;
  }
  void configure(const std::string &voice, const std::string &mode) {
    check(zv_configure(h_, voice.c_str(), mode.c_str()));
  }
  void configure_reference(const Reference &reference, const std::string &mode = "punctuation") {
    check(zv_configure_reference(h_, reference.audio.c_str(), reference.start_s,
                                 reference.duration_s, reference.transcript.c_str(), mode.c_str()));
  }
  std::string synthesize(const std::string &text, float speed, uint64_t seed, Callback callback) {
    struct State {
      Callback *cb;
      std::exception_ptr error;
    } state{&callback, {}};
    auto trampoline = [](const float *pcm, size_t n, int rate, size_t index, const char *segment,
                         void *ptr) -> int {
      auto &s = *static_cast<State *>(ptr);
      try {
        return (*s.cb)(pcm, n, rate, index, segment ? segment : "") ? 1 : 0;
      } catch (...) {
        s.error = std::current_exception();
        return 0;
      }
    };
    auto status = zv_synthesize(h_, text.c_str(), speed, seed, trampoline, &state, nullptr, 0);
    if (state.error)
      std::rethrow_exception(state.error);
    if (status != ZV_CANCELLED)
      check(status);
    return get(zv_get_metrics);
  }
  void cancel() noexcept { zv_cancel(h_); }
  std::string info() const { return get(zv_get_info); }
};
} // namespace zipvoice
#endif
