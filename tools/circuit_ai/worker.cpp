// Standalone numeric worker, no provider credentials and no GUI state.
#include "ucuda/domain/num_parse.h"
#include "ucuda/numerics/spice_parse.h"
#include "ucuda/numerics/krs_cpu.h"
#include "ucuda/equations/dae_devices.h"
#include "ucuda/equations/dae_ir.h"
#include "ucuda/platform/platform_paths.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <stdexcept>
using namespace std;
using json = nlohmann::json;
string exe_dir() {
    return platform::executable_dir();
}
double now_s() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
string read_file(const string& path) {
    ifstream f(filesystem::u8path(path), ios::binary);
    if (!f)
        throw runtime_error("cannot open " + path);
    return {istreambuf_iterator<char>(f), {}};
}
void check(bool good, const string& msg) {
    if (!good)
        throw runtime_error(msg);
}
void save(const string& label, const json& meta) {
    ofstream f(label + ".json");
    f << meta.dump(2);
    f.close();
    check(bool(f), "metadata write failed");
}
#ifdef CIRCUIT_GPU
#include "device.hpp"
#endif
int main(int argc, char** argv) try {
    check(argc == 2, "worker derive|native|candidate|native_gpu|candidate_gpu");
    const string label = argv[1];
    const bool derive = label == "derive";
    const bool native = derive || label == "native" || label == "native_gpu";
    const bool gpu = label == "native_gpu" || label == "candidate_gpu";
    check(native || label == "candidate" || label == "candidate_gpu", "bad mode");
    const auto c = json::parse(read_file("case.json"));
    int count = c.at("count");
    double h = c.at("h");
    check(count >= 0 && count <= 3000000 && (count == 0 ? h == 0 : h > 0 && isfinite(h)), "analysis bounds");
    const double started = now_s();
    string err;
    SpiceImportResult r;
    json candidate;
    if (native) {
        SpiceImportOptions opt;
        opt.base_dir = c.at("base").get<string>();
        const auto input = read_file("input.cir");
        if (derive || c.value("verify_native", false)) {
            // This branch is a candidate only. Never benchmark a delegated
            // ngspice trajectory as native, or solve it a second time here.
            opt.verify_transient = count > 0;
            if (!spice_import(input, opt, r, &err)) {
                if (!filesystem::is_regular_file("expanded.cir"))
                    throw runtime_error(err);
                const auto original = err;
                r = SpiceImportResult{};
                if (!spice_import(read_file("expanded.cir"), opt, r, &err))
                    throw runtime_error(original + " / expanded: " + err);
                r.notes.push_back("Derived from expanded ngspice cards");
            }
        } else {
            check(spice_import_for_phase(input, opt, c.at("source"), r, &err), err);
        }
    } else {
        candidate = json::parse(read_file("system.json"));
        r.plain_text = candidate.at("equations").get<string>();
        r.vars_text = candidate.at("vars").get<string>();
        r.alg_text = candidate.at("alg").get<string>();
        const int steps = candidate.value("substeps", 1);
        check((steps == 1 || steps == 2 || steps == 4 || steps == 8) &&
                  int64_t(count) * steps <= 3000000,
              "invalid internal time grid");
        count *= steps;
        h /= steps;
        r.uic = true;
    }
    json meta = {{"mode", label}, {"engine", gpu ? "U-CUDA CUDA" : "U-CUDA CPU"}, {"nodes", r.node_vars}};
    if (native) {
        meta["notes"] = r.notes;
        const int steps = c.value("native_substeps", 1);
        check(steps == 1 || ((steps == 2 || steps == 4 || steps == 8) &&
              c.value("verify_native", false) && count > 0 && int64_t(count)*steps <= 3000000),
              "invalid native substeps");
        meta["substeps"] = steps;
        count *= steps;
        h /= steps;
    }
    if (!native)
        meta["substeps"] = candidate.value("substeps", 1);
    if (r.ngspice) {
        check(!gpu && count > 0, "SPICE delegation only available on CPU");
        vector<string> vars;
        for (auto& pair : r.node_vars)
            vars.push_back(pair.second);
        meta["engine"] = "U-CUDA -> ngspice";
        meta["vars"] = vars;
        meta["delegated"] = true;
        save(label, meta);
        vector<vector<double>> data;
        const double t = now_s();
        check(ngspice_transient(r.plain_text, vars, h, c.at("stop"), count + 1, data, err), err);
        meta["solve_s"] = now_s() - t;
        check(data.size() == size_t(count + 1), "incomplete delegated transient");
        ofstream f(label + ".bin", ios::binary);
        for (size_t j = 1; j < data.size(); ++j) {
            check(data[j].size() == vars.size(), "wrong delegated width");
            f.write(reinterpret_cast<const char*>(data[j].data()), vars.size() * sizeof(double));
        }
        f.close();
        check(bool(f), "data write failed");
        meta["total_s"] = now_s() - started;
        save(label, meta);
        return 0;
    }
    auto d = parse_dae(r.plain_text, r.vars_text, r.alg_text, r.params_text);
    auto sys = d.as_codegen_system();
    vector<double> a = {0.5}, x;
    for (auto& par : d.params)
        a.push_back(parse_num(r.param_values.at(par), 0.));
    a.insert(a.end(), {4, 1e-12, 25, 1});
    for (auto& v : sys.vars)
        x.push_back(native ? parse_num(r.init_conditions[v], 0.)
                           : candidate.at("initial").at(v).get<double>());
    const int n = int(x.size()), m = int(a.size());
    check(n > 0 && n <= 512, "system too large");
    meta["vars"] = sys.vars;
    meta["nx"] = sys.dae_nx;
    meta["rhs"] = sys.rhs;
    if (!r.uic) {
        auto op =
            r.op_plain_text.empty()
                ? sys
                : parse_dae(r.op_plain_text, r.vars_text, r.alg_text, r.params_text).as_codegen_system();
        int it = 0;
        check(dae_dc_operating_point(op, a.data(), m, 0., x.data(), &it, &err), err);
    }
    check(dae_consistent_z(sys, a.data(), m, 0., x.data(), &err), err);
    meta["initial"] = x;
    if (native && !gpu && count) {
        // Preserve the actual DAE and the consistent starting point for a local copy.
        json initial = json::object();
        for (int j = 0; j < n; ++j)
            initial[sys.vars[j]] = x[j];
        save("native-system", {{"equations", r.plain_text}, {"vars", r.vars_text},
                               {"alg", r.alg_text}, {"parameters", r.params_text},
                               {"values", r.param_values}, {"initial", initial}, {"nodes", r.node_vars}});
    }
    if (derive) {
        meta["total_s"] = now_s() - started;
        save(label, meta);
        return 0;
    }
    if (!count) {
        check(native && !gpu, "AC handled separately");
        for (auto& eq : sys.rhs)
            eq = regex_replace(eq, regex("\\bt\\b"), "0");
        sys.dae_nx = -1;
        SystemEvaluator ev(sys);
        check(ev.has_jacobian(), "no AC Jacobian");
        vector<double> J(n * n);
        ev.eval_jacobian(x.data(), a.data(), J.data());
        ofstream f("jacobian.bin", ios::binary);
        f.write(reinterpret_cast<const char*>(J.data()), n * n * sizeof(double));
        f.close();
        check(bool(f), "write Jacobian");
        meta["total_s"] = now_s() - started;
        save(label, meta);
        return 0;
    }
    check(int64_t(count) * n <= 64000000, "system too large");
    const bool radau = c.value("scheme", "Rodas4") == "Radau5";
    meta["scheme"] = radau ? "Radau5" : "Rodas4";
    auto body = codegen_dae_scheme(sys, radau ? DaeScheme::Radau5 : DaeScheme::Rodas4);
    vector<double> values(size_t(n) * count);
    if (gpu) {
#ifdef CIRCUIT_GPU
        device_run(body, h, count, x, a, values, meta);
#else
        throw runtime_error("built without CUDA");
#endif
    } else {
        KrsCpuStep k;
        vector<KrsCpuDiag> di;
        const double t0 = now_s();
        if (!k.compile(body, n, m, di)) {
            for (auto& item : di)
                cerr << item.message << '\n';
            throw runtime_error("U-CUDA compile failed");
        }
        meta["compile_s"] = now_s() - t0;
        k.step_index(0);
        const auto fn = k.fn();
        const double t = now_s();
        for (int j = 0; j < count; ++j) {
            fn(x.data(), a.data(), h);
            if ((j % 256 == 0) && !all_of(x.begin(), x.end(), [](double v) { return isfinite(v); }))
                throw runtime_error("non-finite trajectory");
            copy(x.begin(), x.end(), values.begin() + size_t(j) * n);
        }
        meta["solve_s"] = now_s() - t;
    }
    for (double v : values)
        check(isfinite(v), "non-finite trajectory");
    ofstream f(label + ".bin", ios::binary);
    f.write(reinterpret_cast<const char*>(values.data()), sizeof(double) * values.size());
    f.close();
    check(bool(f), "data write failed");
    meta["total_s"] = now_s() - started;
    save(label, meta);
    return 0;
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
}
