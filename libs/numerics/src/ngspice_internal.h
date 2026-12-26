#pragma once
#include <string>
#include <vector>

namespace spice_detail {
bool group_model_expressions(std::string& text);
bool engine_available();

struct Transient {
    std::vector<std::string> cards, nodes;
    bool pspice = false, digital = false;
};
void simulate(Transient& deck, double h, double duration, int points,
              std::vector<std::vector<double>>& samples);
}
