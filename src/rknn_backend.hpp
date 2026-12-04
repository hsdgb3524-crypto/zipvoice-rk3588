#pragma once
#include <memory>
#include <string>
#include <vector>
namespace zv {
class RknnWorkspace;
class RknnPool {
public:
  RknnPool(const std::string &model_path, int frames, int workers = 3,
           const std::string &library = "/usr/lib/librknnrt.so",
           bool external_workspace = false,
           std::shared_ptr<RknnPool> weight_source = {}, bool weight_only = false);
  ~RknnPool();
  RknnPool(const RknnPool &) = delete;
  RknnPool &operator=(const RknnPool &) = delete;
  std::vector<float> run(int core, float t, const std::vector<float> &x,
                         const std::vector<float> &text, const std::vector<float> &speech,
                         const std::vector<float> &mask, float guidance = 1.f);
  std::string version() const;
  // Caller must release this workspace before destroying any pool.
  static std::shared_ptr<RknnWorkspace>
  bind_workspaces(const std::vector<std::shared_ptr<RknnPool>> &pools);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace zv
