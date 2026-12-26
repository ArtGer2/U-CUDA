#include "ucuda/numerics/kicad_import.h"
#include "ngspice_internal.h"

#ifdef _WIN32
#include <windows.h>
#else
#include "ucuda/platform/platform_posix.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace fs = std::filesystem;

namespace {

#ifdef _WIN32
std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}

std::string narrow(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

// Старшая версия среди <root>\<версия>\bin\kicad-cli.exe ("9.0" > "8.0" > "7.0").
std::string newest_under(const fs::path& root) {
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return {};
    std::vector<std::pair<std::vector<int>, fs::path>> found;
    for (const auto& e : fs::directory_iterator(root, ec)) {
        const fs::path cli = e.path() / "bin" / "kicad-cli.exe";
        if (!fs::exists(cli, ec)) continue;
        std::vector<int> ver;
        int cur = -1;
        for (wchar_t c : e.path().filename().wstring()) {
            if (c >= L'0' && c <= L'9') cur = (cur < 0 ? 0 : cur * 10) + (c - L'0');
            else if (cur >= 0) { ver.push_back(cur); cur = -1; }
        }
        if (cur >= 0) ver.push_back(cur);
        found.push_back({ ver, cli });
    }
    if (found.empty()) return {};
    std::sort(found.begin(), found.end());
    return narrow(found.back().second.wstring());
}

std::wstring env(const wchar_t* name) {
    wchar_t buf[32768];
    const DWORD n = GetEnvironmentVariableW(name, buf, 32768);
    return (n > 0 && n < 32768) ? std::wstring(buf, n) : std::wstring();
}

#endif
std::string lower_ext(const std::string& path) {
    std::string e = fs::u8path(path).extension().u8string();
    for (char& c : e) c = (char)std::tolower((unsigned char)c);
    return e;
}

}  // namespace

std::string kicad_find_cli() {
#ifdef _WIN32
    std::error_code ec;
    const std::wstring user = env(L"UCUDA_KICAD_CLI");
    if (!user.empty() && fs::exists(user, ec)) return narrow(user);
    wchar_t buf[MAX_PATH];
    if (SearchPathW(nullptr, L"kicad-cli.exe", nullptr, MAX_PATH, buf, nullptr)) return narrow(buf);
    for (const wchar_t* var : { L"ProgramFiles", L"ProgramW6432", L"LOCALAPPDATA" }) {
        const std::wstring base = env(var);
        if (base.empty()) continue;
        fs::path root = fs::path(base);
        root /= (std::wstring(var) == L"LOCALAPPDATA") ? fs::path(L"Programs") / L"KiCad" : fs::path(L"KiCad");
        const std::string cli = newest_under(root);
        if (!cli.empty()) return cli;
    }
    return {};
#else
    if (const char* explicitCli = std::getenv("UCUDA_KICAD_CLI"))
        if (*explicitCli && access(explicitCli, X_OK) == 0) return explicitCli;
    const char* raw = std::getenv("PATH");
    std::istringstream paths(raw ? raw : "");
    for (std::string directory; std::getline(paths, directory, ':');) {
        const auto candidate = fs::path(directory.empty() ? "." : directory) / "kicad-cli";
        if (access(candidate.c_str(), X_OK) == 0) return candidate.string();
    }
    return {};
#endif
}

bool circuit_source_is_kicad(const std::string& path) {
    return lower_ext(path) == ".kicad_sch";
}

long long circuit_source_mtime(const std::string& path) {
    std::error_code ec;
    const auto t = fs::last_write_time(fs::u8path(path), ec);
    if (ec) return -1;
    return (long long)t.time_since_epoch().count();
}

static bool read_file(const fs::path& p, std::string& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    if (out.size() >= 3 && (unsigned char)out[0] == 0xEF && (unsigned char)out[1] == 0xBB && (unsigned char)out[2] == 0xBF)
        out.erase(0, 3);
    return true;
}

static bool export_netlist(const fs::path& src, const std::string& cli, std::string& netlist,
                           std::string* log, std::string* err) {
    std::error_code ec;
    static std::atomic<int> seq{ 0 };
#ifdef _WIN32
    const fs::path out = fs::temp_directory_path(ec) /
        (L"ucuda_kicad_" + std::to_wstring(GetCurrentProcessId()) + L"_" + std::to_wstring(++seq) + L".cir");
    std::wstring cmd = L"\"" + widen(cli) + L"\" sch export netlist --format spice -o \"" + out.wstring()
                     + L"\" \"" + src.wstring() + L"\"";

    SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, TRUE };
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) { if (err) *err = "CreatePipe failed"; return false; }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdOutput = wr;
    si.hStdError = wr;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> line(cmd.begin(), cmd.end());
    line.push_back(L'\0');
    const BOOL ok = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                                   nullptr, nullptr, &si, &pi);
    CloseHandle(wr);
    if (!ok) {
        CloseHandle(rd);
        if (err) *err = "cannot start " + cli;
        return false;
    }
    std::string text;
    char buf[4096];
    DWORD n = 0;
    while (ReadFile(rd, buf, sizeof(buf), &n, nullptr) && n > 0) text.append(buf, n);
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, 120000);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
#else
    const fs::path out = fs::temp_directory_path(ec) /
        ("ucuda_kicad_" + std::to_string(getpid()) + "_" + std::to_string(++seq) + ".cir");
    std::string text;
    int code = -1;
    try {
        code = platform::run({cli, "sch", "export", "netlist", "--format", "spice", "-o", out.string(), src.string()}, text, {}, true);
    } catch (const std::exception& exception) {
        fs::remove(out, ec);
        if (err) *err = exception.what();
        return false;
    }
#endif
    if (log) *log = text;
    const bool have = read_file(out, netlist);
    fs::remove(out, ec);
    if (code != 0 || !have) {
        if (err) *err = "kicad-cli failed (exit code " + std::to_string((int)code) + ")" + (text.empty() ? "" : ": " + text);
        return false;
    }
    return true;
}

// Some vendor libraries nest braces inside an expression. KiCad's library
// reader stops at the inner '}', drops devices and still writes a partial deck.
// Only retry on a private copy and never use the failed export.
bool spice_detail::group_model_expressions(std::string& text) {
    bool changed = false, in_model = false;
    size_t i = 0;
    while (i < text.size()) {
        const auto end = text.find('\n', i);
        const auto first = text.find_first_not_of(" \t", i);
        if (first < end) {
            if (text[first] != '+') {
                std::string tag = text.substr(first, 6);
                for (char& ch : tag) ch = (char)std::tolower((unsigned char)ch);
                in_model = tag == ".model";
            }
            if (in_model) {
                int level = 0;
                for (size_t j = first; j < text.size() && j < end; ++j) {
                    char& ch = text[j];
                    if (ch == ';' || ch == '$') break;
                    if (ch == '{') {
                        if (level++ > 0) { ch = '('; changed = true; }
                    } else if (ch == '}') {
                        if (--level < 0) return false;
                        if (level > 0) ch = ')';
                    }
                }
                if (level) return false;
            }
        }
        if (end == std::string::npos) break;
        i = end + 1;
    }
    return changed;
}

namespace {
bool retry_model_export(const fs::path& src, const std::string& cli, std::string& netlist, std::string* log) {
    std::string sheet;
    if (!read_file(src, sheet)) return false;
    const auto parent = fs::absolute(src).parent_path();
    std::map<std::string, std::string> files;
    const std::string field = "(property \"Sim.Library\" \"";
    bool corrected = false;
    for (size_t i = 0; (i = sheet.find(field, i)) != std::string::npos;) {
        i += field.size();
        const auto end = sheet.find('"', i);
        if (end == std::string::npos) return false;
        const auto name = sheet.substr(i, end - i);
        if (name.empty() || files.count(name)) continue;
        const auto path = fs::u8path(name);
        // Only local library files belonging to this single sheet.
        if (path.has_parent_path() || name.find_first_of(":/\\") != std::string::npos ||
            lower_ext(name) != ".lib" || !fs::is_regular_file(parent / path)) return false;
        std::string contents;
        if (!read_file(parent / path, contents)) return false;
        auto copy = contents;
        if (spice_detail::group_model_expressions(copy)) { contents.swap(copy); corrected = true; }
        files.emplace(name, std::move(contents));
    }
    if (!corrected) return false;
    static std::atomic<unsigned> count{0};
    const auto dir = fs::temp_directory_path() / ("ucuda_export_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" + std::to_string(++count));
    if (!fs::create_directory(dir)) return false;
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{dir};
    auto project = src.filename();
    project.replace_extension(".kicad_pro");
    std::string settings;
    if (read_file(parent / project, settings)) files.emplace(project.u8string(), std::move(settings));
    files.emplace(src.filename().u8string(), sheet);
    for (const auto& file : files) {
        std::ofstream out(dir / fs::u8path(file.first), std::ios::binary);
        out << file.second;
        out.close();
        if (!out) return false;
    }
    std::string result, details;
    if (!export_netlist(dir / src.filename(), cli, result, &details, nullptr)) throw std::runtime_error(details.substr(0, 400));
    // Keep references to original files for Watch and reopening the saved record.
    const std::string prefix = dir.generic_u8string() + "/";
    const std::string original = parent.generic_u8string() + "/";
    for (size_t pos = 0; (pos = result.find(prefix, pos)) != std::string::npos; pos += original.size())
        result.replace(pos, prefix.size(), original);
    netlist.swap(result);
    if (log) *log = "KiCad export retried with grouped nested .model expressions on a temporary copy.\n" + details;
    return true;
}
} // namespace

bool circuit_source_load(const std::string& path, std::string& netlist,
                         std::string* log, std::string* err) {
    const fs::path src = fs::u8path(path);
    std::error_code ec;
    if (!fs::exists(src, ec)) { if (err) *err = "file not found: " + path; return false; }
    if (!circuit_source_is_kicad(path)) {
        if (!read_file(src, netlist)) { if (err) *err = "cannot read " + path; return false; }
        return true;
    }

    const std::string cli = kicad_find_cli();
    if (cli.empty()) {
        if (err) *err = "kicad-cli.exe not found (KiCad 7 or newer). Install KiCad, add its bin folder to PATH "
                        "or set UCUDA_KICAD_CLI; or export the netlist in KiCad (Simulator -> Export SPICE netlist) "
                        "and open the .cir file.";
        return false;
    }
    std::string failure;
    if (export_netlist(src, cli, netlist, log, &failure)) return true;
    netlist.clear();
    if (failure.find("expected newline") != std::string::npos) {
        try {
            if (retry_model_export(src, cli, netlist, log)) return true;
        } catch (const std::exception& e) {
            failure += "\nModel export retry: " + std::string(e.what());
        }
    }
    if (err) *err = failure;
    return false;
}
