#include "bank_registry.hpp"
#include "guidance_config.hpp"
#include <cassert>
#include <limits>
using namespace zv;
int main() {
  assert(guidance_from_config(BankJson::object()) == 1.f);
  for (double v : {0., 3., 10.}) assert(guidance_from_config(BankJson{{"guidance_scale",v}}) == v);
  for (const auto &v : {BankJson(-.01), BankJson(10.01), BankJson("3"), BankJson(nullptr),
                        BankJson(std::numeric_limits<double>::infinity()),
                        BankJson(std::numeric_limits<double>::quiet_NaN())}) {
    bool threw = false;
    try { guidance_from_config(BankJson{{"guidance_scale", v}}); }
    catch (const std::invalid_argument &) { threw = true; }
    assert(threw);
  }
  const std::string h(64, 'a');
  auto artifact = [&](int b) { return BankJson{{"frames", b}, {"path", "model"}, {"sha256", h}, {"validated", true}}; };
  std::map<int, BankJson> stock{{512, artifact(512)}, {768, artifact(768)}, {1024, artifact(1024)}};
  auto bank = [&](const char *id, std::initializer_list<int> frames) {
    BankJson x{{"id", id}, {"path", "donor"}, {"sha256", h}, {"models", BankJson::array()}};
    for (int b : frames)
      x["models"].push_back(artifact(b));
    return x;
  };
  BankJson cfg{{"weight_donors", BankJson::array({bank("a", {512,768}), bank("b", {768,1024})})}};
  auto banks = parse_banks(cfg, stock);
  assert(select_bank(banks, {768,512}, true)->id == "a");
  assert(select_bank(banks, {1024,768}, true)->id == "b");
  assert(!select_bank(banks, {512,1024}, true));
  assert(!select_bank(banks, {512,768,1024}, true));
  assert(!select_bank(banks, {512}, true));
  assert(!select_bank(banks, {512,768}, false));
  auto rejects = [&](const BankJson &c) { try { parse_banks(c, stock); return false; } catch (const std::exception &) { return true; } };
  auto bad = cfg; bad["weight_donors"].push_back(bank("c", {768,512})); assert(rejects(bad));
  bad = cfg; bad["weight_donors"][1]["id"] = "a"; assert(rejects(bad));
  bad = cfg; bad["weight_donors"][0]["models"][0]["validated"] = false; assert(rejects(bad));
  bad = cfg; bad["weight_donors"][0]["models"].push_back(artifact(512)); assert(rejects(bad));
  bad = cfg; bad["weight_donors"][0]["models"][0]["sha256"] = "bad"; assert(rejects(bad));
  auto oldstock = stock; for (auto &p : oldstock) p.second["shared_from_donor"] = true;
  BankJson legacy{{"weight_donor", {{"path", "donor"}, {"sha256", h}, {"compatible_models", BankJson::array({{{"frames",512},{"sha256",h}}, {{"frames",768},{"sha256",h}}, {{"frames",1024},{"sha256",h}}})}}}};
  auto old = parse_banks(legacy, oldstock); assert(select_bank(old, {512,768}, true));
  legacy["weight_donor"]["compatible_models"][0]["sha256"] = std::string(64, 'b');
  try { parse_banks(legacy, oldstock); assert(false); } catch (const std::exception &) {}
}
