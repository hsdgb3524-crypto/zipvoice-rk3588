#include "engine.hpp"
#include <stdexcept>
namespace zv {
class Engine::Impl {};
Engine::Engine(const std::string &) : impl_(new Impl) {
}
Engine::Engine(const std::string &, bool) : impl_(new Impl) {}
Engine::~Engine() = default;
void Engine::configure_reference(const std::string &, double, double, const std::string &transcript,
                                 const std::string &) {
  if (transcript.empty())
    throw std::invalid_argument("invalid: reference transcript required");
}
void Engine::configure(const std::string &, const std::string &) {
}
std::string Engine::synthesize(
    const std::string &text, float, uint64_t,
    const std::function<bool(size_t, const std::string &, const std::vector<float> &)> &cb) {
  if (text == "fail") throw std::runtime_error("backend: synthesize failure");
  return cb(0, "a", std::vector<float>{0.5f}) ? "{\"cancelled\":false}" : "{\"cancelled\":true}";
}
void Engine::cancel() noexcept {
}
std::string Engine::info() const {
  return "{}";
}
} // namespace zv
