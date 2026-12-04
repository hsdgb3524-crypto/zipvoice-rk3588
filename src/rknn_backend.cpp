#include "rknn_backend.hpp"
#include "rknn_workspace.hpp"
#include "../third_party/rknn/rknn_api.h"
#include <array>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
namespace zv {
class RknnPool::Impl {
public:
  void *lib = nullptr;
  int frames;
  std::vector<rknn_context> contexts;
  std::array<std::mutex, 3> locks;
  std::string ver;
  bool external_workspace;
  bool weight_only;
  std::shared_ptr<RknnPool> weight_source;
  std::weak_ptr<RknnWorkspace> workspace;
  RknnWorkspace::Api workspace_api{};
  decltype(&rknn_init) init;
  decltype(&rknn_dup_context) dup;
  decltype(&rknn_destroy) destroy = nullptr;
  decltype(&rknn_set_core_mask) setmask;
  decltype(&rknn_query) query;
  decltype(&rknn_inputs_set) inputs;
  decltype(&rknn_run) execute;
  decltype(&rknn_outputs_get) get;
  decltype(&rknn_outputs_release) release;
  template <class T> void sym(T &target, const char *name) {
    dlerror();
    target = reinterpret_cast<T>(dlsym(lib, name));
    if (!target)
      throw std::runtime_error(std::string("missing RKNN symbol: ") + name);
  }
  static void check(int rc, const char *what) {
    if (rc != 0)
      throw std::runtime_error(std::string(what) + " failed: " + std::to_string(rc));
  }
  Impl(const std::string &path, int f, int workers, const std::string &library, bool external,
       std::shared_ptr<RknnPool> source, bool only_weights)
      : frames(f), external_workspace(external), weight_only(only_weights), weight_source(std::move(source)) {
    if (path.empty() || f <= 0 || f > int(std::numeric_limits<uint32_t>::max() / 400) ||
        workers < 1 || workers > 3)
      throw std::invalid_argument("invalid RKNN pool arguments");
    if (weight_only && (!external || workers != 1 || weight_source))
      throw std::invalid_argument("invalid RKNN weight donor arguments");
    lib = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib)
      throw std::runtime_error(std::string("dlopen: ") + dlerror());
    try {
      contexts.reserve(workers);
      sym(init, "rknn_init");
      sym(dup, "rknn_dup_context");
      sym(destroy, "rknn_destroy");
      sym(setmask, "rknn_set_core_mask");
      sym(query, "rknn_query");
      sym(inputs, "rknn_inputs_set");
      sym(execute, "rknn_run");
      sym(get, "rknn_outputs_get");
      sym(release, "rknn_outputs_release");
      if (weight_source && (weight_source->impl_->init != init ||
                            weight_source->impl_->contexts.empty() || !weight_source->impl_->weight_only))
        throw std::invalid_argument("incompatible RKNN weight donor");
      if (external_workspace) {
        workspace_api.query = query;
        sym(workspace_api.create, "rknn_create_mem");
        sym(workspace_api.import_fd, "rknn_create_mem_from_fd");
        sym(workspace_api.bind, "rknn_set_internal_mem");
        sym(workspace_api.destroy, "rknn_destroy_mem");
      }
      for (int i = 0; i < workers; ++i) {
        rknn_context c = 0;
        if (i == 0 || weight_source) {
          uint32_t flags = external_workspace ? RKNN_FLAG_INTERNAL_ALLOC_OUTSIDE : 0;
          rknn_init_extend extend{};
          if (weight_source) {
            flags |= RKNN_FLAG_SHARE_WEIGHT_MEM;
            extend.ctx = weight_source->impl_->contexts[0];
          }
          check(init(&c, const_cast<char *>(path.c_str()), 0, flags,
                     weight_source ? &extend : nullptr), "rknn_init");
        }
        else
          check(dup(&contexts[0], &c), "rknn_dup_context");
        contexts.push_back(c);
        check(setmask(c, static_cast<rknn_core_mask>(1 << i)), "rknn_set_core_mask");
        if (!weight_only) validate(c);
      }
      rknn_sdk_version v{};
      check(query(contexts[0], RKNN_QUERY_SDK_VERSION, &v, sizeof(v)), "rknn_query version");
      ver = std::string(v.api_version, strnlen(v.api_version, sizeof(v.api_version))) + " / " +
            std::string(v.drv_version, strnlen(v.drv_version, sizeof(v.drv_version)));
    } catch (...) {
      cleanup();
      throw;
    }
  }
  void validate(rknn_context c) {
    rknn_input_output_num count{};
    check(query(c, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)), "rknn_query count");
    if (count.n_input != 6 || count.n_output != 1)
      throw std::runtime_error("invalid RKNN tensor count");
    for (int i = 0; i < 7; ++i) {
      rknn_tensor_attr a{};
      a.index = i < 6 ? i : 0;
      check(query(c, i < 6 ? RKNN_QUERY_INPUT_ATTR : RKNN_QUERY_OUTPUT_ATTR, &a, sizeof(a)),
            "rknn_query tensor");
      uint32_t expected = (i == 0 || i == 4) ? 1 : (i == 5 ? frames : frames * 100);
      if (a.n_elems != expected ||
          (a.type != RKNN_TENSOR_FLOAT32 && a.type != RKNN_TENSOR_FLOAT16) ||
          (a.fmt != RKNN_TENSOR_NCHW && a.fmt != RKNN_TENSOR_UNDEFINED))
        throw std::runtime_error(
            "unsupported RKNN tensor index=" + std::to_string(a.index) +
            (i < 6 ? " input" : " output") + " type=" + std::to_string(a.type) +
            " fmt=" + std::to_string(a.fmt) + " qnt=" + std::to_string(a.qnt_type) +
            " elems=" + std::to_string(a.n_elems) + " expected=" + std::to_string(expected));
      const bool scalar = i == 0 || i == 4;
      const bool mask = i == 5;
      if (scalar) {
        if (a.n_dims != 1 || a.dims[0] != 1)
          throw std::runtime_error(
              "invalid scalar shape index=" + std::to_string(a.index) +
              " type=" + std::to_string(a.type) + " fmt=" + std::to_string(a.fmt) +
              " qnt=" + std::to_string(a.qnt_type) + " elems=" + std::to_string(a.n_elems) +
              " expected=" + std::to_string(expected));
      } else if (mask) {
        if (a.n_dims != 2 || a.dims[0] != 1 || a.dims[1] != (uint32_t)frames)
          throw std::runtime_error(
              "invalid mask shape index=" + std::to_string(a.index) +
              " type=" + std::to_string(a.type) + " fmt=" + std::to_string(a.fmt) +
              " qnt=" + std::to_string(a.qnt_type) + " elems=" + std::to_string(a.n_elems) +
              " expected=" + std::to_string(expected));
      } else if (a.n_dims != 3 || a.dims[0] != 1 || a.dims[1] != (uint32_t)frames ||
                 a.dims[2] != 100)
        throw std::runtime_error(
            "invalid feature shape index=" + std::to_string(a.index) +
            " type=" + std::to_string(a.type) + " fmt=" + std::to_string(a.fmt) +
            " qnt=" + std::to_string(a.qnt_type) + " elems=" + std::to_string(a.n_elems) +
            " expected=" + std::to_string(expected));
    }
  }
  void cleanup() noexcept {
    if (lib) {
      if (destroy)
        for (auto it = contexts.rbegin(); it != contexts.rend(); ++it)
          destroy(*it);
      contexts.clear();
      dlclose(lib);
      lib = nullptr;
    }
  }
  ~Impl() { cleanup(); }
};
RknnPool::RknnPool(const std::string &p, int f, int w, const std::string &l, bool external,
                   std::shared_ptr<RknnPool> source, bool weight_only)
    : impl_(new Impl(p, f, w, l, external, std::move(source), weight_only)) {
}
RknnPool::~RknnPool() = default;
std::shared_ptr<RknnWorkspace> RknnPool::bind_workspaces(
    const std::vector<std::shared_ptr<RknnPool>> &pools) {
  if (pools.empty() || !pools[0] || !pools[0]->impl_->external_workspace)
    throw std::invalid_argument("invalid workspace pool set");
  std::vector<std::vector<rknn_context>> contexts;
  for (const auto &pool : pools) {
    if (!pool || !pool->impl_->external_workspace || !pool->impl_->workspace.expired())
      throw std::invalid_argument("invalid or already bound workspace pool");
    const auto &a = pool->impl_->workspace_api;
    const auto &b = pools[0]->impl_->workspace_api;
    if (a.query != b.query || a.create != b.create || a.import_fd != b.import_fd ||
        a.bind != b.bind || a.destroy != b.destroy)
      throw std::invalid_argument("workspace pools use different RKNN libraries");
    contexts.push_back(pool->impl_->contexts);
  }
  auto workspace = std::make_shared<RknnWorkspace>(pools[0]->impl_->workspace_api, contexts);
  for (const auto &pool : pools) pool->impl_->workspace = workspace;
  return workspace;
}
std::string RknnPool::version() const {
  return impl_->ver;
}
std::vector<float> RknnPool::run(int core, float t, const std::vector<float> &x,
                                 const std::vector<float> &text, const std::vector<float> &speech,
                                 const std::vector<float> &mask, float guidance) {
  auto &a = *impl_;
  if (a.weight_only) throw std::logic_error("weight donor must never execute");
  if (core < 0 || core >= (int)a.contexts.size())
    throw std::invalid_argument("invalid core");
  auto n = std::size_t(a.frames) * 100;
  if (x.size() != n || text.size() != n || speech.size() != n ||
      mask.size() != std::size_t(a.frames) || !std::isfinite(t) ||
      !std::isfinite(guidance) || guidance < 0.f || guidance > 10.f)
    throw std::invalid_argument("invalid RKNN input");
  for (const auto *values : {&x, &text, &speech, &mask})
    for (float v : *values)
      if (!std::isfinite(v))
        throw std::invalid_argument("nonfinite RKNN input");
  auto workspace = a.workspace.lock();
  if (a.external_workspace && !workspace)
    throw std::runtime_error("RKNN workspace not bound");
  std::lock_guard<std::mutex> guard(workspace ? workspace->worker_lock(core) : a.locks[core]);
  std::array<const float *, 6> ptr{
      {&t, x.data(), text.data(), speech.data(), &guidance, mask.data()}};
  std::array<std::size_t, 6> sizes{{1, n, n, n, 1, std::size_t(a.frames)}};
  rknn_input ins[6]{};
  for (int i = 0; i < 6; ++i) {
    ins[i].index = i;
    ins[i].buf = const_cast<float *>(ptr[i]);
    ins[i].size = uint32_t(sizes[i] * sizeof(float));
    ins[i].pass_through = 0;
    ins[i].type = RKNN_TENSOR_FLOAT32;
    ins[i].fmt = RKNN_TENSOR_NCHW;
  }
  auto ctx = a.contexts[core];
  Impl::check(a.inputs(ctx, 6, ins), "rknn_inputs_set");
  Impl::check(a.execute(ctx, nullptr), "rknn_run");
  rknn_output out{};
  out.want_float = 1;
  Impl::check(a.get(ctx, 1, &out, nullptr), "rknn_outputs_get");
  bool output_owned = true;
  try {
    if (!out.buf || out.size != n * sizeof(float))
      throw std::runtime_error("invalid RKNN output buffer");
    const float *p = static_cast<const float *>(out.buf);
    std::vector<float> result(p, p + n);
    for (float v : result)
      if (!std::isfinite(v))
        throw std::runtime_error("nonfinite RKNN output");
    int rc = a.release(ctx, 1, &out);
    output_owned = false;
    Impl::check(rc, "rknn_outputs_release");
    return result;
  } catch (...) {
    if (output_owned)
      a.release(ctx, 1, &out);
    throw;
  }
}
} // namespace zv
