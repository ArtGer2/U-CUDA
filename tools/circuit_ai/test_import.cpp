// Use the very same record reader, validator and editor as "Import AI copy".
#include "ucuda/application/system_editor.h"
#include "ucuda/platform/platform_paths.h"
#include "ucuda/storage/system_library.h"
#include <fstream>
#include <iostream>
#include <stdexcept>

std::string exe_dir() {
    return platform::executable_dir();
}

int main(int argc, char** argv) try {
    const std::string fixture = R"({"name":"AI example","kind":"dae","mode":"Plain",
        "vars_text":"q0","alg_text":"q1","init_conditions":{"q0":"1","q1":"2"},
        "plain_text":"q0' = -q1\n0 = q1-2*q0","note":"Circuit AI / test",
        "step_h":"1e-6","circuit_t_stop":"0.001"})";
    for (int i = 1; i < std::max(argc, 2); ++i) {
        std::string data = fixture;
        if (argc > 1) {
            std::ifstream input(argv[i], std::ios::binary);
            if (!input)
                throw std::runtime_error(argv[i]);
            data.assign(std::istreambuf_iterator<char>(input), {});
        }
        auto record = record_from_json(data);
        if (!record.is_dae || record.mode != "Plain" || record.circuit_ngspice || record.use_aux_funcs ||
            record.plain_text.empty() || !record.circuit_source.empty() ||
            record.note.rfind("Circuit AI / ", 0) != 0)
            throw std::runtime_error("Bad record");
        SystemEditor draft([](const std::vector<unsigned char>&) { return std::string{}; });
        draft.from_record(record);
        if (!draft.generate())
            throw std::runtime_error(record.name + " " + draft.error_message);
        auto copy = draft.to_record();
        if (!copy.is_dae || copy.vars_text != record.vars_text || copy.alg_text != record.alg_text ||
            copy.plain_text != record.plain_text || copy.init_conditions != record.init_conditions ||
            copy.params_text != record.params_text || copy.param_values != record.param_values ||
            copy.step_h != record.step_h || copy.circuit_t_stop != record.circuit_t_stop)
            throw std::runtime_error(record.name + " changed on round trip");
        std::cout << record.name << " OK\n";
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
