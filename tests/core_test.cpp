#include "../src/core.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
using namespace zv;
int main() {
  for (int n : {21, 30, 41}) {
    std::string s(n, 'a');
    auto v = plan_text(s, Mode::Punctuation);
    std::string joined;
    for (auto &x : v) {
      joined += x.text;
      assert(x.characters <= 20);
      assert(x.generation == (x.characters <= 10 ? 250 : 500));
    }
    assert(joined == s);
    if (n == 21)
      assert(v.size() == 2 && v[0].characters == 20 && v[1].characters == 1);
  }
  for (const auto &test :
       std::vector<std::pair<int, std::vector<std::size_t>>>{{21, {20, 1}},
                                                             {22, {20, 2}},
                                                             {30, {20, 10}},
                                                             {31, {20, 11}},
                                                             {40, {20, 20}},
                                                             {41, {20, 20, 1}},
                                                             {50, {20, 20, 10}},
                                                             {51, {20, 20, 11}}}) {
    auto chunks = plan_text(std::string(test.first, 'x'), Mode::Punctuation);
    assert(chunks.size() == test.second.size());
    std::string joined;
    for (std::size_t i = 0; i < chunks.size(); ++i) {
      assert(chunks[i].characters == test.second[i]);
      joined += chunks[i].text;
    }
    assert(joined == std::string(test.first, 'x'));
  }
  for (auto next : {8u, 19u}) {
    const auto input = std::string(23, 'a') + "," + std::string(next, 'b') + ".";
    auto chunks = plan_text(input, Mode::Punctuation);
    std::string preserved;
    for (const auto &s : chunks) preserved += s.text;
    assert(preserved == input && chunks[0].characters == 20);
    if (next == 8)
      assert(chunks.size() == 2 && chunks[1].characters == 11);
    else
      assert(chunks.size() == 3 && chunks[1].characters == 3 && chunks[2].characters == 19);
  }
  std::string text = u8" 你好， world！\n再见。 ";
  auto v = plan_text(text, Mode::Punctuation);
  std::string joined;
  for (auto &x : v)
    joined += x.text;
  assert(joined == text);
  auto f = plan_text(std::string(21, 'x'), Mode::Fixed10);
  assert(f.size() == 3 && f[0].characters == 10 && f[2].characters == 1);
  for (auto s : {std::string("\xc0\x80", 2), std::string("\xed\xa0\x80", 3),
                 std::string("\xf4\x90\x80\x80", 4), std::string(u8" \n，")}) {
    bool threw = false;
    try {
      plan_text(s, Mode::Punctuation);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    assert(threw);
  }
  auto b = select_buckets(123, {1000, 400, 700, 512}, Mode::Punctuation);
  assert(b.size() == 2 && b[0] == 400 && b[1] == 700);
  assert(select_buckets(123, {700, 400}, Mode::Fixed10).size() == 1);
  auto seg = plan_text(std::string(80, 'x'), Mode::Fixed10);
  std::atomic_bool cancel{false};
  std::vector<std::size_t> delivered;
  std::mutex mu;
  std::set<int> cores;
  auto decoder = [&](int core, const Segment &s, const std::atomic_bool &) {
    {
      std::lock_guard<std::mutex> lock(mu);
      cores.insert(core);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(s.index == 0 ? 80 : 10));
    return std::vector<float>{float(s.index)};
  };
  auto post = [](const Segment &, std::vector<float> m, const std::atomic_bool &) { return m; };
  auto metrics = run_stream(
      seg, decoder, post,
      [&](const Segment &s, const std::vector<float> &) {
        delivered.push_back(s.index);
        return true;
      },
      cancel, 3);
  assert(delivered.size() == seg.size());
  for (std::size_t i = 0; i < delivered.size(); ++i)
    assert(delivered[i] == i);
  assert(metrics.peak_inflight <= 3 && metrics.pcm_samples == seg.size() && cores.size() == 3);
  for (auto &m : metrics.segments)
    assert(m.decode_end >= m.decode_start && m.post_end >= m.post_start &&
           m.post_start >= m.decode_end);
  cancel = false;
  delivered.clear();
  auto cancelled = run_stream(
      seg, decoder, post,
      [&](const Segment &s, const std::vector<float> &) {
        delivered.push_back(s.index);
        return false;
      },
      cancel);
  assert(cancelled.cancelled && delivered.size() == 1);
  cancel = false;
  auto empty = run_stream(
      {}, decoder, post,
      [](const Segment &, const std::vector<float> &) {
        assert(false);
        return true;
      },
      cancel);
  assert(empty.pcm_samples == 0 && empty.first_callback < 0);
  // Hold the first decode while checking that no other worker enters decode. Then
  // hold its post step until two subsequent decodes overlap, proving the gate
  // opens at decode completion rather than at the first callback.
  cancel = false;
  delivered.clear();
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool first_entered = false, release_first = false, first_done = false;
  int later_active = 0, later_peak = 0;
  std::thread release([&] {
    std::unique_lock<std::mutex> lock(gate_mu);
    gate_cv.wait(lock, [&] { return first_entered; });
    assert(!gate_cv.wait_for(lock, std::chrono::milliseconds(100), [&] { return later_active != 0; }));
    release_first = true;
    gate_cv.notify_all();
  });
  auto prioritized = run_stream(
      seg,
      [&](int, const Segment &s, const std::atomic_bool &) {
        std::unique_lock<std::mutex> lock(gate_mu);
        if (s.index == 0) {
          first_entered = true;
          gate_cv.notify_all();
          gate_cv.wait(lock, [&] { return release_first; });
          first_done = true;
        } else {
          assert(first_done);
          ++later_active;
          later_peak = std::max(later_peak, later_active);
          gate_cv.notify_all();
          gate_cv.wait_for(lock, std::chrono::seconds(2), [&] { return later_peak >= 2; });
          --later_active;
        }
        return std::vector<float>{float(s.index)};
      },
      [&](const Segment &s, std::vector<float> data, const std::atomic_bool &) {
        if (s.index == 0) {
          std::unique_lock<std::mutex> lock(gate_mu);
          assert(gate_cv.wait_for(lock, std::chrono::seconds(2), [&] { return later_peak >= 2; }));
        }
        return data;
      },
      [&](const Segment &s, const std::vector<float> &) {
        delivered.push_back(s.index);
        return true;
      },
      cancel, 3, 3, 2, true);
  release.join();
  assert(later_peak >= 2 && prioritized.peak_inflight <= 3 && delivered.size() == seg.size());
  for (std::size_t i = 0; i < delivered.size(); ++i) assert(delivered[i] == i);
  cancel = false;
  bool first_threw = false;
  try {
    run_stream(seg, [](int, const Segment &s, const std::atomic_bool &) -> std::vector<float> {
      assert(s.index == 0);
      throw std::runtime_error("first decode");
    }, post, [](const Segment &, const std::vector<float> &) { return true; },
    cancel, 3, 3, 2, true);
  } catch (const std::runtime_error &) { first_threw = true; }
  assert(first_threw && cancel.load());
  cancel = false;
  std::thread first_canceller([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cancel = true;
  });
  auto first_cancelled = run_stream(
      seg, [](int, const Segment &s, const std::atomic_bool &c) {
        assert(s.index == 0);
        while (!c.load()) std::this_thread::yield();
        return std::vector<float>{};
      }, post, [](const Segment &, const std::vector<float> &) { assert(false); return true; },
      cancel, 3, 3, 2, true);
  first_canceller.join();
  assert(first_cancelled.cancelled);
  cancel = false;
  auto empty_prioritized = run_stream({}, decoder, post,
      [](const Segment &, const std::vector<float> &) { assert(false); return true; },
      cancel, 3, 3, 2, true);
  assert(empty_prioritized.pcm_samples == 0);
  for (int type = 0; type < 3; ++type) {
    cancel = false;
    delivered.clear();
    bool threw = false;
    try {
      run_stream(
          seg,
          [&](int, const Segment &s, const std::atomic_bool &) {
            if (type == 0 && s.index == 1)
              throw std::runtime_error("decode");
            if (s.index == 0 && type != 2)
              std::this_thread::sleep_for(std::chrono::milliseconds(50));
            return std::vector<float>{1};
          },
          [&](const Segment &s, std::vector<float> a, const std::atomic_bool &) {
            if (type == 1 && s.index == 1)
              throw std::runtime_error("post");
            return a;
          },
          [&](const Segment &s, const std::vector<float> &) {
            delivered.push_back(s.index);
            if (type == 2)
              throw std::runtime_error("callback");
            return true;
          },
          cancel);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    assert(threw);
    for (auto i : delivered)
      assert(i < (type == 2 ? 1u : 1u));
  }
  cancel = false;
  delivered.clear();
  std::atomic_bool callback_entered{false}, failure_seen{false};
  bool race_threw = false;
  try {
    run_stream(
        seg,
        [&](int, const Segment &s, const std::atomic_bool &) {
          if (s.index == 1) {
            while (!callback_entered.load())
              std::this_thread::yield();
            failure_seen = true;
            throw std::runtime_error("during callback");
          }
          return std::vector<float>{1};
        },
        post,
        [&](const Segment &s, const std::vector<float> &) {
          delivered.push_back(s.index);
          callback_entered = true;
          while (!failure_seen.load())
            std::this_thread::yield();
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          return true;
        },
        cancel);
  } catch (const std::runtime_error &) {
    race_threw = true;
  }
  assert(race_threw && delivered.size() == 1 && delivered[0] == 0);
  cancel = false;
  std::thread canceller([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    cancel = true;
  });
  auto external = run_stream(
      seg,
      [](int, const Segment &, const std::atomic_bool &c) {
        while (!c.load())
          std::this_thread::yield();
        return std::vector<float>{};
      },
      post,
      [](const Segment &, const std::vector<float> &) {
        assert(false);
        return true;
      },
      cancel);
  canceller.join();
  assert(external.cancelled);
  for (int dw = 1; dw <= 3; ++dw)
    for (int cw = 1; cw <= 4; ++cw) {
      cancel = false;
      auto m = run_stream(
          seg, decoder, post, [](const Segment &, const std::vector<float> &) { return true; },
          cancel, 6, dw, cw);
      for (auto &x : m.segments)
        assert(x.core >= 0 && x.core < dw);
      assert(m.pcm_samples == seg.size());
    }
  cancel = false;
  auto invalid = seg;
  invalid[0].index = 7;
  bool badindex = false;
  try {
    run_stream(
        invalid, decoder, post, [](const Segment &, const std::vector<float> &) { return true; },
        cancel);
  } catch (const std::invalid_argument &) {
    badindex = true;
  }
  assert(badindex);
  cancel = false;
  delivered.clear();
  std::atomic_bool other_started{false}, observed_cancel{false};
  bool failed = false;
  try {
    run_stream(
        seg,
        [&](int, const Segment &s, const std::atomic_bool &c) {
          if (s.index == 0) {
            other_started = true;
            while (!c.load())
              std::this_thread::yield();
            observed_cancel = true;
            return std::vector<float>{};
          }
          if (s.index == 1) {
            while (!other_started.load())
              std::this_thread::yield();
            throw std::runtime_error("step failure");
          }
          return std::vector<float>{};
        },
        post,
        [&](const Segment &s, const std::vector<float> &) {
          delivered.push_back(s.index);
          return true;
        },
        cancel);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  assert(failed && observed_cancel && cancel.load() && delivered.empty());
  std::cout << "core tests passed\n";
}
