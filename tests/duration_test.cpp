#include "duration.hpp"
#include <cassert>
#include <limits>

int main() {
  assert(zv::has_verified_encoder_duration("f2de9a761a85e5ddd125dee6e05bad1c7ee92c11b83b4d775dab216a6aa41379"));
  assert(zv::has_verified_encoder_duration("495eca2d5f8a911f5c361bcce5bd55cdd2508ccdd26ce3e9bf1d3c29eb974861"));
  assert(!zv::has_verified_encoder_duration("495eca2d5f8a911f5c361bcce5bd55cdd2508ccdd26ce3e9bf1d3c29eb974860"));
  assert(zv::predict_encoder_frames(254,11,11,1.f)==509);
  assert(zv::predict_encoder_frames(188,20,20,.5f)==752);
  assert(zv::predict_encoder_frames(188,20,20,1.f)==376);
  assert(zv::predict_encoder_frames(188,20,20,1.5f)==251);
  assert(zv::predict_encoder_frames(188,20,20,2.f)==188);
  assert(zv::predict_encoder_frames(188,31,17,1.f)==292);
  for (float speed : {0.f,-1.f,std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
    bool threw=false;
    try { (void)zv::predict_encoder_frames(254,11,11,speed); }
    catch (const std::invalid_argument &) { threw=true; }
    assert(threw);
  }
  bool threw=false;
  try { (void)zv::predict_encoder_frames(254,0,11,1.f); }
  catch (const std::invalid_argument &) { threw=true; }
  assert(threw);
}
