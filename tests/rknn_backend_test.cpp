#include "../src/rknn_backend.hpp"
#include <cassert>
#include <dlfcn.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
int main(int argc, char **argv) {
  assert(argc == 2);
  void *h = dlopen(argv[1], RTLD_NOW);
  assert(h);
  auto reset = (void (*)(int))dlsym(h, "fake_reset");
  auto created = (int (*)())dlsym(h, "fake_created");
  auto destroyed = (int (*)())dlsym(h, "fake_destroyed");
  auto released = (int (*)())dlsym(h, "fake_released");
  auto guidance = (float (*)())dlsym(h, "fake_guidance");
  assert(reset && created && destroyed && released && guidance);
  for (int stage = 0; stage <= 13; ++stage) {
    reset(stage);
    bool threw = false;
    try {
      zv::RknnPool pool("fake.rknn", 4, 3, argv[1]);
      assert(pool.version().find("fake") != std::string::npos);
      std::vector<float> x(400), m(4);
      auto o = pool.run(1, 0.5f, x, x, x, m);
      assert(o.size() == 400 && o[0] == 0.25f);
      assert(guidance() == 1.f);
    } catch (const std::exception &) {
      threw = true;
    }
    assert(threw == (stage != 0 && stage != 11 && stage != 13));
    assert(created() == destroyed());
    assert(released() ==
           ((stage == 0 || stage == 9 || stage == 10 || stage == 11 || stage == 13) ? 1 : 0));
  }
  reset(0);
  {
    zv::RknnPool pool("fake.rknn", 4, 1, argv[1]);
    std::vector<float> x(400), m(4);
    for (int bad = 0; bad < 8; ++bad) {
      auto a = x, b = x, c = x, d = m;
      float t = 0.5f;
      float g = 1.f;
      float nan = std::numeric_limits<float>::quiet_NaN();
      if (bad == 0)
        t = nan;
      if (bad == 1)
        a[0] = nan;
      if (bad == 2)
        b[0] = nan;
      if (bad == 3)
        c[0] = nan;
      if (bad == 4)
        d[0] = nan;
      if (bad == 5) g = nan;
      if (bad == 6) g = -0.01f;
      if (bad == 7) g = 10.01f;
      bool threw = false;
      try {
        pool.run(0, t, a, b, c, d, g);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      assert(threw);
    }
    assert(released() == 0);
    for (float g : {0.f, 3.f, 10.f}) {
      pool.run(0, .5f, x, x, x, m, g);
      assert(guidance() == g);
    }
  }
  assert(created() == destroyed());
  dlclose(h);
  std::cout << "rknn backend tests passed\n";
}
