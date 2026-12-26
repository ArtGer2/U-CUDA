#include "ngspice_internal.h"
#include "ucuda/numerics/kicad_import.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

namespace spice_detail {
#ifdef _WIN32
namespace {
namespace fs = std::filesystem;
fs::path library() {
    const auto cli = kicad_find_cli();
    if (cli.empty()) return {};
    return fs::absolute(fs::u8path(cli)).parent_path() / "ngspice.dll";
}

// Public sharedspice.h ABI. Copy all data before issuing another command.
struct VectorInfo { char* name; int type; short flags; double* real; void* complex_data; int length; };
using Message = int(char*, int, void*);
using Exit = int(int, bool, bool, int, void*);
using Data = int(void*, int, int, void*);
using InitData = int(void*, int, void*);
using Background = int(bool, int, void*);

class Engine {
    fs::path file = library();
    HMODULE dll = nullptr;
    int (*init)(Message*, Message*, Exit*, Data*, InitData*, Background*, void*) = nullptr;
    int (*circuit)(char**) = nullptr;
    int (*command)(char*) = nullptr;
    VectorInfo* (*lookup)(char*) = nullptr;
    bool initialized = false, models = false, stopped = false;
    std::string log;

    static int message(char* line, int, void* ctx) {
        auto& self = *static_cast<Engine*>(ctx);
        if (line && self.log.size() < 2048 && std::string(line).find("stderr") == 0)
            self.log.append(line).append("\n");
        return 0;
    }
    static int on_exit(int, bool, bool, int, void* ctx) {
        static_cast<Engine*>(ctx)->stopped = true;
        return 0;
    }
    void check(bool ok, const std::string& context) const {
        if (!ok || stopped) throw std::runtime_error(context + "\n" + log);
    }
    void send(std::string text) { check(command(text.data()) == 0, text); }

    void open(bool digital) {
        if (!initialized) {
            if (!dll) dll = LoadLibraryExW(file.c_str(), nullptr,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
            check(dll != nullptr, "cannot load " + file.u8string());
            init = reinterpret_cast<decltype(init)>(GetProcAddress(dll, "ngSpice_Init"));
            circuit = reinterpret_cast<decltype(circuit)>(GetProcAddress(dll, "ngSpice_Circ"));
            command = reinterpret_cast<decltype(command)>(GetProcAddress(dll, "ngSpice_Command"));
            lookup = reinterpret_cast<decltype(lookup)>(GetProcAddress(dll, "ngGet_Vec_Info"));
            check(init && circuit && command && lookup, "missing sharedspice entry point");
            check(init(message, nullptr, on_exit, nullptr, nullptr, nullptr, this) == 0, "initialization failed");
            initialized = true;
        }
        if (digital && !models) {
            const auto dir = file.parent_path().parent_path() / "lib/ngspice";
            for (auto name : {"analog.cm", "digital.cm", "xtradev.cm", "spice2poly.cm"}) {
                const auto path = dir / name;
                check(fs::is_regular_file(path), "missing " + path.u8string());
                std::wstring short_name(32768, L'\0');
                const auto n = GetShortPathNameW(path.c_str(), short_name.data(), (DWORD)short_name.size());
                const auto model = n && n < short_name.size() ? fs::path(short_name.substr(0, n)) : path;
                send("codemodel " + model.generic_u8string());
            }
            models = true;
        }
    }

    VectorInfo vector(std::string name) {
        const auto v = lookup(name.data());
        check(v && v->length > 0 && v->real, "missing transient output " + name);
        return *v;
    }

public:
    ~Engine() { if (dll) FreeLibrary(dll); }
    void clear() noexcept {
        if (initialized && !stopped) {
            char destroy[] = "destroy all", remove[] = "remcirc";
            command(destroy);
            command(remove);
        }
    }
    void run(Transient& deck, double h, double duration, int points,
             std::vector<std::vector<double>>& samples) {
        log.clear();
        open(deck.digital || deck.pspice);
        send(deck.pspice ? "set ngbehavior=psa" : "unset ngbehavior");
        deck.cards.insert(deck.cards.begin(), "U-CUDA transient");
        for (const auto& node : deck.nodes) deck.cards.push_back(".save v(" + node + ")");
        deck.cards.push_back(".end");
        std::vector<char*> lines;
        for (auto& s : deck.cards) lines.push_back(s.data());
        lines.push_back(nullptr);
        check(circuit(lines.data()) == 0, "failed to load circuit");
        send("run");
        const auto t = vector("time");
        for (int i = 0; i < t.length; ++i)
            if (!std::isfinite(t.real[i]) || (i && t.real[i] < t.real[i-1]))
                throw std::runtime_error("invalid time vector");
        check(t.real[t.length-1] >= duration * (1.-1e-9), "incomplete transient");
        std::vector<const double*> signals;
        for (const auto& node : deck.nodes) {
            const auto v = vector(node);
            check(v.length == t.length, "incomplete output " + node);
            signals.push_back(v.real);
        }
        // ngspice chooses internal steps. Phase and its signal analysis use
        // a uniform grid. UIC can start a fraction of a step after zero.
        samples.resize(points);
        int right = 0;
        for (int i = 0; i < points; ++i) {
            const double x = i * h;
            while (right + 1 < t.length && t.real[right] < x) ++right;
            const int left = right > 0 ? right - 1 : right;
            const double dt = t.real[right] - t.real[left];
            const double w = dt > 0 ? std::clamp((x - t.real[left]) / dt, 0., 1.) : 1.;
            auto& row = samples[i];
            row.reserve(signals.size());
            for (const auto v : signals) {
                const double value = v[left] + w * (v[right] - v[left]);
                if (!std::isfinite(value)) throw std::runtime_error("non-finite transient output");
                row.push_back(value);
            }
        }
    }
};
}

bool engine_available() { return fs::is_regular_file(library()); }

void simulate(Transient& deck, double h, double duration, int points,
              std::vector<std::vector<double>>& samples) {
    // All circuits, callbacks and vectors in the shared library are process-global.
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    static Engine engine;
    struct Cleanup { ~Cleanup() { engine.clear(); } } cleanup;
    engine.run(deck, h, duration, points, samples);
}
#else
bool engine_available() { return false; }
void simulate(Transient&, double, double, int, std::vector<std::vector<double>>&) {
    throw std::runtime_error("KiCad ngspice.dll requires Windows");
}
#endif
}
