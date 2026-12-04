#pragma once
#include <nlohmann/json.hpp>
#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace zv {
using BankJson = nlohmann::json;
struct Bank { std::string id; BankJson donor; std::map<int, BankJson> models; bool legacy = false; };
inline void bank_artifact(const BankJson &j) {
  const auto path = j.at("path").get<std::string>();
  const auto sha = j.at("sha256").get<std::string>();
  if (path.empty() || sha.size() != 64 || sha.find_first_not_of("0123456789abcdef") != std::string::npos)
    throw std::invalid_argument("invalid: bank artifact path or SHA256");
}
inline std::vector<Bank> parse_banks(const BankJson &config, const std::map<int, BankJson> &stock) {
  std::vector<Bank> banks;
  if (config.contains("weight_donor") && config.contains("weight_donors"))
    throw std::invalid_argument("invalid: both weight_donor and weight_donors declared");
  std::set<std::string> ids;
  std::set<std::vector<int>> sets;
  const bool legacy = config.contains("weight_donor");
  BankJson entries = legacy ? BankJson::array({config.at("weight_donor")}) : config.value("weight_donors", BankJson::array());
  if (!entries.is_array()) throw std::invalid_argument("invalid: weight_donors must be an array");
  for (const auto &entry : entries) {
    Bank bank; bank.legacy = legacy; bank.donor = entry;
    bank.id = legacy ? "legacy" : entry.at("id").get<std::string>();
    if (bank.id.empty() || !ids.insert(bank.id).second) throw std::invalid_argument("invalid: duplicate/empty bank id");
    bank_artifact(entry);
    const auto &models = entry.at(legacy ? "compatible_models" : "models");
    if (!models.is_array()) throw std::invalid_argument("invalid: bank models must be an array");
    for (const auto &m : models) {
      int b = m.at("frames").get<int>();
      auto it = stock.find(b);
      if (it == stock.end()) throw std::invalid_argument("invalid: bank bucket absent from stock");
      if (legacy) {
        if (!it->second.value("shared_from_donor", false) || m.at("sha256").get<std::string>() != it->second.at("sha256").get<std::string>())
          throw std::invalid_argument("invalid: legacy donor pairing mismatch");
        if (!bank.models.emplace(b, it->second).second) throw std::invalid_argument("invalid: duplicate bank bucket");
      } else {
        if (!m.at("validated").get<bool>()) throw std::invalid_argument("invalid: unvalidated bank consumer");
        bank_artifact(m);
        if (it->second.value("shared_from_donor", false)) throw std::invalid_argument("invalid: multi-bank stock must be standalone");
        if (!bank.models.emplace(b, m).second) throw std::invalid_argument("invalid: duplicate bank bucket");
      }
    }
    std::vector<int> keys; for (const auto &m : bank.models) keys.push_back(m.first);
    if (keys.size() < 2 || !sets.insert(keys).second) throw std::invalid_argument("invalid: bank requires unique bucket set of at least two");
    banks.push_back(std::move(bank));
  }
  return banks;
}
inline const Bank *select_bank(const std::vector<Bank> &banks, std::vector<int> keys, bool enabled) {
  if (!enabled || keys.size() < 2) return nullptr;
  std::sort(keys.begin(), keys.end());
  if (std::adjacent_find(keys.begin(), keys.end()) != keys.end()) throw std::invalid_argument("invalid: duplicate selected bucket");
  for (const auto &bank : banks) {
    std::vector<int> declared; for (const auto &m : bank.models) declared.push_back(m.first);
    if (bank.legacy ? std::includes(declared.begin(), declared.end(), keys.begin(), keys.end()) : declared == keys) return &bank;
  }
  return nullptr;
}
}
