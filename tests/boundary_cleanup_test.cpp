#include "../src/boundary_cleanup.hpp"
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace zipvoice;
int main() {
  constexpr int sr=24000;
  BoundaryOptions o; BoundaryStats s;
  std::vector<float> x(24000, 0);
  for (int i=4800; i<19200; ++i) x[i]=.1f;
  for (int i=10000; i<13000; ++i) x[i]=0; // Internal pause remains.
  auto y=cleanup_boundaries(x,o,&s);
  assert(s.leading_removed==3360 && s.trailing_removed==3360);
  assert(y.size()==17280 && y[10000-s.leading_removed]==0);
  std::vector<float> short_clip(100, .001f);
  assert(cleanup_boundaries(short_clip,o)==short_clip);
  std::vector<float> silence(1000,0);
  assert(cleanup_boundaries(silence,o)==silence);
  // Weak high-frequency and periodic speech at either edge must survive.
  for (int kind=0; kind<2; ++kind) for (int side=0; side<2; ++side) {
    std::vector<float> voice(sr, 0);
    for (int i=0; i<2880; ++i) {
      int pos = side ? sr-2880+i : i;
      voice[pos] = .000707107f*std::sin(2*3.141592653589793*(kind ? 180 : 4000)*i/sr);
    }
    for (int i=6000; i<18000; ++i) voice[i]=.1f;
    auto guarded=cleanup_boundaries(voice,o,&s);
    assert(side ? s.trailing_protected : s.leading_protected);
    assert(side ? s.trailing_removed==0 : s.leading_removed==0);
    assert(!guarded.empty());
  }
  o.trim_lead=true;
  // Low-amplitude high-frequency and periodic leading speech stay intact.
  for (int kind=0; kind<2; ++kind) {
    std::vector<float> voice(sr,0);
    for (int i=600; i<2400; ++i)
      voice[i]=.005f*std::sin(2*3.141592653589793*(kind ? 180 : 4000)*i/sr);
    for (int i=4000; i<20000; ++i) voice[i]=.004f;
    cleanup_boundaries(voice,o,&s);
    assert(s.transient_removed==0);
  }
  // Long candidates exercise the FFT and periodicity guard at realistic 0.4 s scale.
  for (int kind=0; kind<2; ++kind) {
    std::vector<float> voice(sr*2,0);
    for (int i=480; i<9600; ++i)
      voice[i]=.02f*std::sin(2*3.141592653589793*(kind ? 180 : 4000)*i/sr);
    for (int i=11000; i<40000; ++i) voice[i]=.01f;
    cleanup_boundaries(voice,o,&s);
    assert(s.transient_removed==0);
  }
  PcmJoiner j;
  std::vector<float> voiced(1000,.1f), quiet(1000,.0001f);
  auto a=j.push(voiced,false); assert(a.size()==520 && j.held_samples()==480);
  auto b=j.push(voiced,true); assert(b.size()==1480 && j.held_samples()==0);
  j.reset();
  a=j.push(quiet,false); b=j.push(quiet,true);
  assert(a.size()+b.size()==1880 && j.held_samples()==0);
  j.reset();
  std::vector<float> tiny(7, .1f);
  a=j.push(tiny,false); assert(a.size()>=4 && j.held_samples()<=3);
  b=j.push(tiny,true); assert(a.size()+b.size()==14 && j.held_samples()==0);
  j.reset();
  a=j.push({.1f},false); assert(a.size()==1 && j.held_samples()==0);
  j.push(voiced,false); j.reset(); assert(j.held_samples()==0);
  a=j.push(tiny,false);
  bool nan_bad=false;
  try { j.push({std::numeric_limits<float>::quiet_NaN()},false); }
  catch (const std::invalid_argument&) { nan_bad=true; }
  assert(nan_bad && j.held_samples()==3);
  j.reset(); assert(j.held_samples()==0);
  assert(j.push(tiny,true)==tiny);
  j.reset();
  assert(j.push(short_clip,true)==short_clip);
  bool bad=false;
  try { cleanup_boundaries({std::numeric_limits<float>::quiet_NaN()}); }
  catch (const std::invalid_argument&) { bad=true; }
  assert(bad); bad=false;
  try { j.reset(); j.push({},false); } catch (const std::invalid_argument&) { bad=true; }
  assert(bad); bad=false;
  try { j.push({std::numeric_limits<float>::infinity()},false); } catch (const std::invalid_argument&) { bad=true; }
  assert(bad);
}
