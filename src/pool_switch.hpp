#pragma once
#include <algorithm>
#include <exception>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace zv {
class PoolRollbackError : public std::runtime_error {
public:
  explicit PoolRollbackError(const std::string &message) : std::runtime_error(message) {}
};
// Caller must not retain external ownership of evicted pools; loader returns a new owned pool.
template <class Pool, class Loader>
void switch_pool_set(std::map<int, std::shared_ptr<Pool>> &live, const std::vector<int> &wanted,
                     Loader load) {
  if (wanted.size() > 2 || !std::is_sorted(wanted.begin(), wanted.end()) ||
      std::adjacent_find(wanted.begin(), wanted.end()) != wanted.end() ||
      std::any_of(wanted.begin(), wanted.end(), [](int k) { return k <= 0; }))
    throw std::invalid_argument("pool sizes must be zero to two sorted unique positive values");
  std::vector<int> old;
  old.reserve(live.size());
  for (const auto &entry : live)
    old.push_back(entry.first);
  auto remove_unwanted = [&](const std::vector<int> &keys) {
    for (auto it = live.begin(); it != live.end();) {
      if (!std::binary_search(keys.begin(), keys.end(), it->first))
        it = live.erase(it);
      else
        ++it;
    }
  };
  auto fill = [&](const std::vector<int> &keys) {
    for (int key : keys)
      if (live.find(key) == live.end()) {
        auto pool = load(key);
        if (!pool)
          throw std::runtime_error("backend: pool loader returned null");
        live.emplace(key, std::move(pool));
      }
  };
  remove_unwanted(wanted);
  try {
    fill(wanted);
  } catch (...) {
    auto original = std::current_exception();
    try {
      remove_unwanted(old);
      fill(old);
    } catch (...) {
      live.clear();
      throw PoolRollbackError("backend: pool rollback failed");
    }
    std::rethrow_exception(original);
  }
}
} // namespace zv
