#include "../include/zipvoice_pcm_queue.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>
int main() {
  using zipvoice::PcmQueue;
  {
    PcmQueue q(10, 2, 1);
    float a[12];
    for (int i = 0; i < 12; i++)
      a[i] = float(i + 1);
    float out[16];
    assert(q.push(a, 5));
    assert(q.read(out, 6) == 0 && !q.started());
    for (int i = 0; i < 6; i++)
      assert(out[i] == 0);
    assert(q.push(a + 5, 5));
    assert(q.read(out, 12) == 10 && q.started() && q.underrun_samples() == 2);
    for (int i = 0; i < 10; i++)
      assert(out[i] == a[i]);
    assert(out[10] == 0 && out[11] == 0);
    q.finish();
    assert(q.read(out, 2) == 0 && q.underrun_samples() == 2);
  }
  {
    PcmQueue q(10, 2, 1);
    float a[] = {1, 2, 3}, out[5];
    assert(q.push(a, 3));
    q.finish();
    assert(q.read(out, 5) == 3 && out[2] == 3 && out[3] == 0);
  }
  {
    PcmQueue q(10, 1, .2);
    std::vector<float> input(37), output;
    for (int i = 0; i < 37; i++)
      input[i] = float(i);
    std::atomic_bool ok{false};
    std::thread p([&] {
      ok = q.push(input.data(), input.size());
      q.finish();
    });
    while (output.size() < input.size()) {
      float part[4];
      auto n = q.read(part, 4);
      output.insert(output.end(), part, part + n);
      if (!n)
        std::this_thread::yield();
    }
    p.join();
    assert(ok && output == input);
  }
  {
    PcmQueue q(10, 1, .1);
    float data[20] = {};
    std::atomic_bool done{false}, ok{true};
    std::thread p([&] {
      ok = q.push(data, 20);
      done = true;
    });
    while (q.buffered() < 10)
      std::this_thread::yield();
    q.cancel();
    p.join();
    assert(done && !ok && q.buffered() == 0);
    float out[3] = {1, 1, 1};
    assert(q.read(out, 3) == 0 && out[0] == 0);
  }
  for (double seconds : {0., -1., std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
    bool bad = false;
    try {
      PcmQueue q(24000, seconds, 1);
    } catch (const std::invalid_argument &) {
      bad = true;
    }
    assert(bad);
  }
  bool bad = false;
  try {
    PcmQueue q(10, 1, 2);
  } catch (const std::invalid_argument &) {
    bad = true;
  }
  assert(bad);
  {
    PcmQueue q(100, 1, 0, .03);
    float a[2] = {1, 2}, out[2];
    assert(q.read(out, 2) == 0 && !q.started() && q.underrun_samples() == 0);
    assert(q.push(a, 2));
    assert(q.read(out, 2) == 0 && !q.started());
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    assert(q.read(out, 2) == 2 && q.started());
  }
  {
    PcmQueue q(100, 1, .5, 1);
    float a = 3, out = 0;
    assert(q.push(&a, 1));
    q.finish();
    assert(q.read(&out, 1) == 1 && out == 3);
  }
  for (double delay : {-1., 61., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
    bool rejected = false;
    try {
      PcmQueue q(100, 1, 0, delay);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    assert(rejected);
  }
  std::cout << "PCM queue tests passed\n";
}
