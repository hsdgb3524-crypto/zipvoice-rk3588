#include "../src/rknn_workspace.hpp"
#include <cassert>
#include <cstdlib>
#include <map>
#include <set>
#include <thread>
#include <atomic>
#include <vector>
static int step, fail_at, live, bindings;
static std::map<int, int> backing_fd;
static bool fail() { return ++step == fail_at; }
static int query(rknn_context c, rknn_query_cmd q, void *p, uint32_t) {
  if (fail()) return -1;
  assert(q == RKNN_QUERY_MEM_SIZE);
  static_cast<rknn_mem_size *>(p)->total_internal_size = (c >= 4 ? 200 : 100) + (c-1)%3;
  return 0;
}
static rknn_tensor_mem *create(rknn_context c, uint32_t size) {
  if (fail()) return nullptr;
  assert(c >= 1 && c <= 3 && size == 200 + c - 1);
  auto *m = new rknn_tensor_mem{}; m->fd = int(c); m->flags=1; ++live; backing_fd[m->fd]=0; return m;
}
static rknn_tensor_mem *import_fd(rknn_context c, int32_t fd, void *, uint32_t size, int32_t off) {
  if (fail()) return nullptr;
  assert(fd == int((c-1)%3+1) && size == unsigned((c>=4?200:100)+(c-1)%3) && !off);
  auto *m = new rknn_tensor_mem{}; m->fd=fd; m->flags=2; ++live; ++backing_fd[fd]; return m;
}
static int bind(rknn_context, rknn_tensor_mem *) { if (fail()) return -1; ++bindings; return 0; }
static int destroy(rknn_context c, rknn_tensor_mem *m) {
  assert(m->fd == int((c-1)%3+1));
  if (m->flags == 1) { assert(backing_fd[m->fd] == 0); backing_fd.erase(m->fd); }
  else --backing_fd[m->fd];
  --live; delete m; return 0;
}
int main() {
  const zv::RknnWorkspace::Api api{query, create, import_fd, bind, destroy};
  const std::vector<std::vector<rknn_context>> contexts{{1,2,3},{4,5,6}};
  for (fail_at=1; fail_at<=21; ++fail_at) {
    step=live=bindings=0; backing_fd.clear();
    try { zv::RknnWorkspace arena(api, contexts); assert(false); }
    catch (const std::runtime_error &) {}
    assert(live==0 && backing_fd.empty());
  }
  fail_at=0; step=live=bindings=0;
  {
    zv::RknnWorkspace arena(api, contexts); assert(live==9 && bindings==6);
    std::atomic<int> count{0};
    auto work = [&] { for(int i=0;i<10000;++i) { std::lock_guard<std::mutex> l(arena.worker_lock(1)); ++count; }};
    std::thread a(work), b(work); a.join(); b.join(); assert(count==20000);
    assert(&arena.worker_lock(0) != &arena.worker_lock(1));
  }
  assert(live==0 && backing_fd.empty());
}
