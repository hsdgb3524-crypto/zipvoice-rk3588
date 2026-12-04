#include "../src/pool_switch.hpp"
#include <cassert>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>
struct FakePool {
  static int alive, peak;
  int key;
  explicit FakePool(int k) : key(k) {
    ++alive;
    peak = std::max(peak, alive);
  }
  ~FakePool() { --alive; }
};
int FakePool::alive = 0;
int FakePool::peak = 0;
int main() {
  using namespace zv;
  using Map = std::map<int, std::shared_ptr<FakePool>>;
  auto good = [](int k) { return std::make_shared<FakePool>(k); };
  {
    Map m;
    switch_pool_set(m, {1, 2}, good);
    FakePool::peak = FakePool::alive;
    switch_pool_set(m, {3, 4}, good);
    assert(FakePool::peak <= 2 && m.count(3) && m.count(4));
    auto *common = m[4].get();
    FakePool::peak = FakePool::alive;
    switch_pool_set(m, {4, 5}, good);
    assert(m[4].get() == common && FakePool::peak <= 2);
    switch_pool_set(m, {}, good);
    assert(m.empty() && FakePool::alive == 0);
  }
  {
    Map m;
    switch_pool_set(m, {1, 2}, good);
    FakePool::peak = FakePool::alive;
    bool threw = false;
    try {
      switch_pool_set(m, {3, 4}, [&](int k) {
        if (k == 4)
          throw std::logic_error("load");
        return good(k);
      });
    } catch (const std::logic_error &) {
      threw = true;
    }
    assert(threw && m.size() == 2 && m.count(1) && m.count(2) && FakePool::peak <= 2);
  }
  {
    Map m;
    switch_pool_set(m, {1, 2}, good);
    bool threw = false;
    try {
      switch_pool_set(m, {3, 4}, [&](int k) {
        if (k == 4 || k == 1)
          throw std::runtime_error("failure");
        return good(k);
      });
    } catch (const PoolRollbackError &) {
      threw = true;
    }
    assert(threw && m.empty() && FakePool::alive == 0);
  }
  {
    Map m;
    switch_pool_set(m, {1}, good);
    for (auto keys : std::vector<std::vector<int>>{{0}, {2, 1}, {1, 1}, {1, 2, 3}}) {
      bool bad = false;
      try {
        switch_pool_set(m, keys, good);
      } catch (const std::invalid_argument &) {
        bad = true;
      }
      assert(bad && m.size() == 1 && m.count(1));
    }
  }
  assert(FakePool::alive == 0);
  std::cout << "pool switch tests passed\n";
}
