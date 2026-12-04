#pragma once
#include "../third_party/rknn/rknn_api.h"
#include <array>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace zv {
// Borrows contexts and API pointers. The owner MUST destroy this arena before any
// context or its dynamic library. Build and destroy only while inference is idle.
class RknnWorkspace {
public:
  struct Api {
    decltype(&rknn_query) query;
    decltype(&rknn_create_mem) create;
    decltype(&rknn_create_mem_from_fd) import_fd;
    decltype(&rknn_set_internal_mem) bind;
    decltype(&rknn_destroy_mem) destroy;
  };
  // Outer dimension is bucket; inner dimension is logical worker, consistently ordered.
  RknnWorkspace(Api api, const std::vector<std::vector<rknn_context>> &contexts)
      : api_(api), contexts_(contexts) {
    if (!api.query || !api.create || !api.import_fd || !api.bind || !api.destroy ||
        contexts_.empty() || contexts_[0].empty() || contexts_[0].size() > 3)
      throw std::invalid_argument("invalid workspace arguments");
    workers_ = contexts_[0].size();
    for (const auto &bucket : contexts_)
      if (bucket.size() != workers_)
        throw std::invalid_argument("inconsistent workspace worker count");
    wrappers_.resize(contexts_.size());
    for (auto &bucket : wrappers_)
      bucket.resize(workers_, nullptr);
    try {
      std::vector<std::vector<uint32_t>> sizes(contexts_.size(),
                                               std::vector<uint32_t>(workers_));
      std::array<uint32_t, 3> maxima{};
      for (size_t b = 0; b < contexts_.size(); ++b)
        for (size_t w = 0; w < workers_; ++w) {
          rknn_mem_size m{};
          check(api_.query(contexts_[b][w], RKNN_QUERY_MEM_SIZE, &m, sizeof(m)), "query");
          if (!m.total_internal_size)
            throw std::runtime_error("zero RKNN internal workspace size");
          sizes[b][w] = m.total_internal_size;
          if (sizes[b][w] > maxima[w]) maxima[w] = sizes[b][w];
        }
      for (size_t w = 0; w < workers_; ++w) {
        backing_[w] = api_.create(contexts_[0][w], maxima[w]);
        if (!backing_[w]) throw std::runtime_error("RKNN workspace allocation failed");
      }
      for (size_t b = 0; b < contexts_.size(); ++b)
        for (size_t w = 0; w < workers_; ++w) {
          auto *backing = backing_[w];
          wrappers_[b][w] = api_.import_fd(contexts_[b][w], backing->fd,
                                           backing->virt_addr, sizes[b][w], 0);
          if (!wrappers_[b][w]) throw std::runtime_error("RKNN workspace import failed");
          check(api_.bind(contexts_[b][w], wrappers_[b][w]), "bind");
        }
    } catch (...) {
      cleanup();
      throw;
    }
  }
  RknnWorkspace(const RknnWorkspace &) = delete;
  RknnWorkspace &operator=(const RknnWorkspace &) = delete;
  ~RknnWorkspace() { cleanup(); }
  std::mutex &worker_lock(size_t worker) {
    if (worker >= workers_) throw std::out_of_range("workspace worker index");
    return locks_[worker];
  }
private:
  static void check(int rc, const char *operation) {
    if (rc) throw std::runtime_error(std::string("RKNN workspace ") + operation +
                                     " failed: " + std::to_string(rc));
  }
  void cleanup() noexcept {
    for (size_t b = wrappers_.size(); b-- > 0;)
      for (size_t w = workers_; w-- > 0;)
        if (wrappers_[b][w]) {
          api_.destroy(contexts_[b][w], wrappers_[b][w]);
          wrappers_[b][w] = nullptr;
        }
    for (size_t w = workers_; w-- > 0;)
      if (backing_[w]) {
        api_.destroy(contexts_[0][w], backing_[w]);
        backing_[w] = nullptr;
      }
  }
  Api api_;
  std::vector<std::vector<rknn_context>> contexts_;
  std::vector<std::vector<rknn_tensor_mem *>> wrappers_;
  std::array<rknn_tensor_mem *, 3> backing_{};
  std::array<std::mutex, 3> locks_;
  size_t workers_ = 0;
};
} // namespace zv
