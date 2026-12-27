#pragma once
#include <cuda.h>
#include <nvrtc.h>
struct Device {
    CUdevice dev = 0;
    CUcontext context = nullptr;
    CUmodule mod = nullptr;
    CUdeviceptr state = 0, args = 0, out = 0;
    nvrtcProgram prog = nullptr;
    ~Device() {
        if (prog)
            nvrtcDestroyProgram(&prog);
        if (out)
            cuMemFree(out);
        if (args)
            cuMemFree(args);
        if (state)
            cuMemFree(state);
        if (mod)
            cuModuleUnload(mod);
        if (context)
            cuDevicePrimaryCtxRelease(dev);
    }
};
static void cu_ok(CUresult ret) {
    if (ret != CUDA_SUCCESS) {
        const char* msg = nullptr;
        cuGetErrorString(ret, &msg);
        throw runtime_error(msg ? msg : "CUDA error");
    }
}
static void rt_ok(nvrtcResult ret) {
    if (ret != NVRTC_SUCCESS)
        throw runtime_error(nvrtcGetErrorString(ret));
}
// An individual trajectory, for parity testing. No repeated identical lanes.
static void device_run(const string& body, double h, int count, vector<double>& x, vector<double>& a,
                       vector<double>& values, json& meta) {
    double t = now_s();
    Device d;
    cu_ok(cuInit(0));
    cu_ok(cuDeviceGet(&d.dev, 0));
    cu_ok(cuDevicePrimaryCtxRetain(&d.context, d.dev));
    cu_ok(cuCtxSetCurrent(d.context));
    int major = 0, minor = 0;
    cu_ok(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d.dev));
    cu_ok(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d.dev));
    char name[256] = {};
    cu_ok(cuDeviceGetName(name, sizeof(name), d.dev));
    meta["device"] = name;
    const string arch = "--gpu-architecture=sm_" + to_string(10 * major + minor);
    string src = "using numb=double;\n__device__ __forceinline__ void step(numb* X,const numb* a,numb h,numb "
                 "ucuda_t) {\n"
                 "if(h==0.)return;\n" +
                 body + "\n}\n";
    src += "enum {N=" + to_string(x.size()) + ",M=" + to_string(a.size()) + "};\n";
    src += R"GPU(
extern "C" __global__ void evolve(double* state,const double* args, double* output,int offset,int size,double h) {
    double X[N],a[M];
    for(int k=0;k<N;k++)X[k]=state[k];
    for(int k=0;k<M;k++)a[k]=args[k];
    #pragma unroll 1
    for(int i=0;i<size;++i) {
        step(X,a,h,(i+offset)*h);
        for(int k=0;k<N;++k)output[i*N+k]=X[k];
    }
    for(int k=0;k<N;k++)state[k]=X[k];
}
)GPU";
    rt_ok(nvrtcCreateProgram(&d.prog, src.c_str(), "model.cu", 0, nullptr, nullptr));
    const char* opts[] = {arch.c_str(), "--fmad=false", "--std=c++17"};
    if (nvrtcCompileProgram(d.prog, 3, opts) != NVRTC_SUCCESS) {
        size_t n;
        rt_ok(nvrtcGetProgramLogSize(d.prog, &n));
        vector<char> log(n);
        rt_ok(nvrtcGetProgramLog(d.prog, log.data()));
        throw runtime_error(log.data());
    }
    size_t size;
    rt_ok(nvrtcGetCUBINSize(d.prog, &size));
    vector<char> bin(size);
    rt_ok(nvrtcGetCUBIN(d.prog, bin.data()));
    cu_ok(cuModuleLoadData(&d.mod, bin.data()));
    CUfunction fn = nullptr;
    cu_ok(cuModuleGetFunction(&fn, d.mod, "evolve"));
    constexpr int limit = 1024;
    cu_ok(cuMemAlloc(&d.state, x.size() * 8));
    cu_ok(cuMemAlloc(&d.args, a.size() * 8));
    cu_ok(cuMemAlloc(&d.out, x.size() * limit * 8));
    meta["compile_s"] = now_s() - t;
    t = now_s();
    cu_ok(cuMemcpyHtoD(d.state, x.data(), x.size() * 8));
    cu_ok(cuMemcpyHtoD(d.args, a.data(), a.size() * 8));
    int chunk = 1;
    for (int i = 0; i < count;) {
        int n = min(chunk, count - i);
        void* args[] = {&d.state, &d.args, &d.out, &i, &n, &h};
        const double before = now_s();
        cu_ok(cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr));
        cu_ok(cuCtxSynchronize());
        double dt = now_s() - before;
        cu_ok(cuMemcpyDtoH(values.data() + size_t(i) * x.size(), d.out, n * x.size() * 8));
        chunk = int(clamp(.04 * n / max(dt, 1.e-6), 1., double(min(limit, chunk * 4))));
        i += n;
    }
    meta["solve_s"] = now_s() - t;
}
