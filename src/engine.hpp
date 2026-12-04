#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace zv {
class Engine {
public:
  explicit Engine(const std::string &manifest);
  Engine(const std::string &manifest, bool initialize_default);
  ~Engine();
  Engine(const Engine &) = delete;
  Engine &operator=(const Engine &) = delete;
  void configure(const std::string &voice_id, const std::string &mode);
  void configure_reference(const std::string &audio, double start_s, double duration_s,
                           const std::string &transcript, const std::string &mode);
  std::string synthesize(
      const std::string &text, float speed, uint64_t seed,
      const std::function<bool(size_t, const std::string &, const std::vector<float> &)> &callback);
  void cancel() noexcept;
  std::string info() const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace zv
