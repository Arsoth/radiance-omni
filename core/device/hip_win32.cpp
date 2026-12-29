/* hip_win32.cpp -- Native Windows 11 pure-HIP device backend replacing Linux HSA/AQL (aql.cpp).
 *
 * Key Windows AMD ROCm/HIP invariants:
 *   1. Backend name is "hip-win32" (never "aql"), so `rad_dev_chain_enabled()` remains 0 and
 *      kernel plugins never issue AQL-only `r4dchain*` forms.
 *   2. Early CRT constructor sets R9700/PAL safety defaults before any HIP runtime initialization
 *      (unless already overridden in the process environment):
 *        - GPU_MAX_ALLOC_PERCENT=100, GPU_SINGLE_ALLOC_PERCENT=100, GPU_MAX_HEAP_SIZE=100
 *        - PAL_DISABLE_SDMA=1 (avoids gfx1201 SDMA write-after-read race rocm-systems#12571)
 *        - GPU_RESOURCE_CACHE_SIZE=0 (prevents PAL's 1/8 VRAM resource cache from leaking
 *          ~4 GiB per model swap on 32 GiB R9700)
 *   3. DXGI (IDXGIAdapter3::QueryVideoMemoryInfo) VRAM accounting + Strix Halo (gfx1151) WDDM
 *      carve-out / GlobalMemoryStatusEx bounding without blocking on HIP runtime locks.
 *   4. Compute-queue blit kernels (hip_copy.hip) for GPU-accessible copies, fills, ranged copies,
 *      and dtype-converting 2D copies; pageable host transfers flush active capture and delegate
 *      to hipMemcpyAsync / hipMemcpy2DAsync.
 *   5. Windows HIP Graph tape capture via `rad::cuda_tape::TapeEngine<HipWin32TapeOps>`, with
 *      first-pass stream warmup, null-stream fence clear (`hipStreamQuery(nullptr)`), host-join
 *      cuts, and `RADIANCE_WIN32_HIPGRAPH=0` kill-switch.
 *
 * Adapted from Apache-2.0 patterns in `adamczhang/Brilliance` (PAL/SDMA/DXGI findings) and
 * `matthewhale/radiance-2.10.1-windows` (Windows HIP Graph warmup/fence-clear & Strix Halo
 * carve-out handling).
 */
#include "device.h"

#if defined(_WIN32) && defined(RAD_HAVE_HIP) && RAD_HAVE_HIP

#include "cuda_tape.h"
#include "cvt.h"
#include "hip_copy.h"
#include "../rad_internal.h"
#include "sysinfo_win32.h"

#include <windows.h>
#include <objbase.h>
#include <dxgi1_4.h>
#include <hip/hip_runtime.h>
#ifdef __noinline__
#undef __noinline__
#endif

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <mutex>
#include <new>
#include <unordered_set>
#include <vector>

namespace rad {
namespace {

/* ------------------------------------------------------------------ early PAL / SDMA defaults */

void set_env_if_unset(const char* name, const char* value) {
    if (GetEnvironmentVariableA(name, nullptr, 0) != 0 ||
        GetLastError() != ERROR_ENVVAR_NOT_FOUND) {
        return;
    }
    SetEnvironmentVariableA(name, value);
    _putenv_s(name, value);
}

struct Win32HipEarlyEnv {
    Win32HipEarlyEnv() {
        set_env_if_unset("GPU_MAX_ALLOC_PERCENT", "100");
        set_env_if_unset("GPU_SINGLE_ALLOC_PERCENT", "100");
        set_env_if_unset("GPU_MAX_HEAP_SIZE", "100");
        set_env_if_unset("PAL_DISABLE_SDMA", "1");
        set_env_if_unset("GPU_RESOURCE_CACHE_SIZE", "0");
    }
};

/* Runs in .CRT$XCU before main() and before any plugin dlopen() / hipGetDeviceCount(). */
Win32HipEarlyEnv g_win32_hip_early_env;

bool sdma_disabled() {
    static const bool v = [] {
        const char* e = std::getenv("PAL_DISABLE_SDMA");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return v;
}

bool hipgraph_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("RADIANCE_WIN32_HIPGRAPH");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return v;
}

bool hipgraph_warmup_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("RADIANCE_WIN32_HIPGRAPH_WARMUP");
        return !(e && e[0] == '0' && !e[1]);
    }();
    return v;
}

/* ------------------------------------------------------------------ error helpers */

int hip_fail(hipError_t e, const char* who) {
    device_set_error("%s: %s (%s)", who, hipGetErrorString(e), hipGetErrorName(e));
    switch (e) {
        case hipErrorOutOfMemory:      return RAD_E_NOMEM;
        case hipErrorInvalidValue:
        case hipErrorInvalidDevice:
        case hipErrorInvalidHandle:    return RAD_E_INVAL;
        case hipErrorNotSupported:     return RAD_E_UNSUPPORTED;
        default:                       return RAD_E_DEVICE;
    }
}

#define HIP_TRY(call)                                                            \
    do {                                                                         \
        hipError_t _e = (call);                                                  \
        if (_e != hipSuccess) return hip_fail(_e, #call);                        \
    } while (0)

void hip_note(hipError_t e, const char* who) {
    if (e != hipSuccess) RAD_WARN("device(hip-win32): %s: %s", who, hipGetErrorString(e));
}
#define HIP_NOTE(call) hip_note((call), #call)

/* ------------------------------------------------------------------ DXGI VRAM accounting */

struct DxgiVramInfo {
    bool     ok             = false;
    uint64_t local_budget   = 0;
    uint64_t local_usage    = 0;
    uint64_t nonlocal_budget = 0;
    uint64_t nonlocal_usage  = 0;
    uint64_t dedicated_vram = 0;
};

static bool luid_nonzero(const char luid[8]) {
    for (int i = 0; i < 8; ++i)
        if (luid[i] != 0) return true;
    return false;
}

static DxgiVramInfo query_dxgi_vram(int hip_device, const hipDeviceProp_t& prop) {
    DxgiVramInfo info{};
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || !factory) return info;

    const bool have_luid = luid_nonzero(prop.luid);
    IDXGIAdapter3* best = nullptr;
    DXGI_ADAPTER_DESC1 best_desc{};
    int amd_idx = 0;

    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* ad1 = nullptr;
        if (factory->EnumAdapters1(i, &ad1) == DXGI_ERROR_NOT_FOUND) break;
        if (!ad1) continue;
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(ad1->GetDesc1(&desc)) &&
            (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 &&
            desc.VendorId == 0x1002u) {
            IDXGIAdapter3* ad3 = nullptr;
            if (SUCCEEDED(ad1->QueryInterface(IID_PPV_ARGS(&ad3))) && ad3) {
                bool exact = false;
                if (have_luid && std::memcmp(&desc.AdapterLuid, prop.luid, 8) == 0) {
                    exact = true;
                }
                if (exact) {
                    if (best) best->Release();
                    best = ad3;
                    best_desc = desc;
                    ad1->Release();
                    break;
                }
                if (!best && amd_idx == hip_device) {
                    best = ad3;
                    best_desc = desc;
                } else {
                    ad3->Release();
                }
            }
            ++amd_idx;
        }
        ad1->Release();
    }

    if (best) {
        DXGI_QUERY_VIDEO_MEMORY_INFO loc{}, nonloc{};
        if (SUCCEEDED(best->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &loc))) {
            info.ok = true;
            info.local_budget = loc.Budget;
            info.local_usage = loc.CurrentUsage;
            info.dedicated_vram = (uint64_t)best_desc.DedicatedVideoMemory;
        }
        if (SUCCEEDED(best->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonloc))) {
            info.nonlocal_budget = nonloc.Budget;
            info.nonlocal_usage = nonloc.CurrentUsage;
        }
        best->Release();
    }
    factory->Release();
    return info;
}

/* ------------------------------------------------------------------ pinned range tracking */

struct PinnedRange {
    uintptr_t lo     = 0;
    uintptr_t hi     = 0;
    uintptr_t dev_lo = 0;
};

std::mutex               g_pinned_mu;
std::vector<PinnedRange> g_pinned_ranges;

void pinned_add(void* p, int64_t bytes, void* dev_p) {
    if (!p || bytes <= 0 || !dev_p) return;
    const uintptr_t lo = (uintptr_t)p;
    const uintptr_t hi = lo + (uintptr_t)bytes;
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    g_pinned_ranges.push_back({ lo, hi, (uintptr_t)dev_p });
}

void pinned_drop(void* p) {
    if (!p) return;
    const uintptr_t lo = (uintptr_t)p;
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    for (size_t i = 0; i < g_pinned_ranges.size(); ++i) {
        if (g_pinned_ranges[i].lo == lo) {
            g_pinned_ranges[i] = g_pinned_ranges.back();
            g_pinned_ranges.pop_back();
            return;
        }
    }
}

bool pinned_lookup_dev(const void* p, int64_t bytes, const void** dev_out) {
    if (!p || bytes < 0) return false;
    const uintptr_t a = (uintptr_t)p;
    const uintptr_t b = a + (uintptr_t)bytes;
    if (b < a) return false;
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    for (const auto& r : g_pinned_ranges) {
        if (a >= r.lo && (bytes == 0 ? a < r.hi : b <= r.hi)) {
            if (dev_out) *dev_out = (const void*)(r.dev_lo + (a - r.lo));
            return true;
        }
    }
    return false;
}

enum class PtrLoc : uint8_t { Device = 0, PinnedHost = 1, PageableHost = 2 };

PtrLoc classify_ptr_dev(const void* p, int64_t bytes, const void** dev_out) {
    if (dev_out) *dev_out = nullptr;
    if (!p) return PtrLoc::PageableHost;
    if (pinned_lookup_dev(p, bytes, dev_out)) return PtrLoc::PinnedHost;
    hipPointerAttribute_t attr{};
    const hipError_t e = hipPointerGetAttributes(&attr, p);
    if (e != hipSuccess) {
        (void)hipGetLastError();
        return PtrLoc::PageableHost;
    }
    switch (attr.type) {
        case hipMemoryTypeDevice:
        case hipMemoryTypeManaged:
            if (dev_out) *dev_out = attr.devicePointer ? attr.devicePointer : p;
            return PtrLoc::Device;
        case hipMemoryTypeHost:
            if (attr.devicePointer) {
                if (dev_out) *dev_out = attr.devicePointer;
                return PtrLoc::PinnedHost;
            }
            return PtrLoc::PageableHost;
        default:
            return PtrLoc::PageableHost;
    }
}

/* ------------------------------------------------------------------ HIP Graph tape engine */

struct HipWin32TapeOps {
    using StreamT = hipStream_t;
    using EventT  = hipEvent_t;
    using GraphT  = hipGraph_t;
    using ExecT   = hipGraphExec_t;

    void set_error(const char* msg) const {
        device_set_error("%s", msg ? msg : "hip-win32 tape error");
    }

    int begin_capture(StreamT s) const {
        /* Clear any pending legacy null-stream implicit fence state in Windows ROCclr/PAL
         * before opening stream capture. */
        (void)hipStreamQuery(nullptr);
        (void)hipGetLastError();
        HIP_TRY(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
        return RAD_OK;
    }

    int end_capture(StreamT s, GraphT* out_graph) const {
        HIP_TRY(hipStreamEndCapture(s, out_graph));
        return RAD_OK;
    }

    int capture_node_count(StreamT s, int* out_count) const {
        if (!out_count) return RAD_E_INVAL;
        *out_count = 0;
        hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
        hipGraph_t g = nullptr;
        HIP_TRY(hipStreamGetCaptureInfo_v2(s, &st, nullptr, &g, nullptr, nullptr));
        if (st == hipStreamCaptureStatusInvalidated) {
            device_set_error("hipStreamGetCaptureInfo_v2: stream capture was invalidated");
            return RAD_E_STATE;
        }
        if (st != hipStreamCaptureStatusActive || !g) return RAD_OK;
        size_t n = 0;
        HIP_TRY(hipGraphGetNodes(g, nullptr, &n));
        if (n > (size_t)INT_MAX) return RAD_E_FULL;
        *out_count = (int)n;
        return RAD_OK;
    }

    int instantiate(GraphT g, ExecT* out_exec) const {
        HIP_TRY(hipGraphInstantiate(out_exec, g, nullptr, nullptr, 0));
        return RAD_OK;
    }

    int launch(ExecT exec, StreamT s) const {
        HIP_TRY(hipGraphLaunch(exec, s));
        return RAD_OK;
    }

    void destroy_exec(ExecT exec) const {
        if (exec) HIP_NOTE(hipGraphExecDestroy(exec));
    }

    void destroy_graph(GraphT g) const {
        if (g) HIP_NOTE(hipGraphDestroy(g));
    }

    int create_event(EventT* out) const {
        HIP_TRY(hipEventCreateWithFlags(out, hipEventDisableTiming));
        return RAD_OK;
    }

    void destroy_event(EventT ev) const {
        if (ev) HIP_NOTE(hipEventDestroy(ev));
    }

    int record_event_internal(EventT ev, StreamT s) const {
        HIP_TRY(hipEventRecord(ev, s));
        return RAD_OK;
    }

    int wait_event_internal(StreamT s, EventT ev) const {
        HIP_TRY(hipStreamWaitEvent(s, ev, 0));
        return RAD_OK;
    }

    int record_event_external(EventT ev, StreamT s) const {
#ifdef hipEventRecordExternal
        HIP_TRY(hipEventRecordWithFlags(ev, s, hipEventRecordExternal));
#else
        HIP_TRY(hipEventRecord(ev, s));
#endif
        return RAD_OK;
    }

    int wait_event_external(StreamT s, EventT ev) const {
#ifdef hipEventWaitExternal
        HIP_TRY(hipStreamWaitEvent(s, ev, hipEventWaitExternal));
#else
        HIP_TRY(hipStreamWaitEvent(s, ev, 0));
#endif
        return RAD_OK;
    }

    int sync_stream(StreamT s) const {
        HIP_TRY(hipStreamSynchronize(s));
        return RAD_OK;
    }

    int query_event(EventT ev) const {
        const hipError_t e = hipEventQuery(ev);
        if (e == hipSuccess) return 1;
        if (e == hipErrorNotReady) {
            (void)hipGetLastError();
            return 0;
        }
        (void)hipGetLastError();
        return RAD_E_DEVICE;
    }

    int stream_is_capturing(StreamT s, bool* out_active) const {
        if (!out_active) return RAD_E_INVAL;
        *out_active = false;
        hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
        const hipError_t e = hipStreamIsCapturing(s, &st);
        if (e != hipSuccess) {
            (void)hipGetLastError();
            return RAD_E_DEVICE;
        }
        *out_active = (st == hipStreamCaptureStatusActive);
        return RAD_OK;
    }

    int inspect_graph(GraphT g, cuda_tape::GraphSnapshot* out) const {
        if (!out) return RAD_E_INVAL;
        out->nodes.clear();
        out->edges.clear();

        size_t n_nodes = 0;
        HIP_TRY(hipGraphGetNodes(g, nullptr, &n_nodes));
        if (n_nodes == 0) return RAD_OK;
        if (n_nodes > (size_t)INT_MAX) return RAD_E_FULL;

        std::vector<hipGraphNode_t> nodes(n_nodes);
        HIP_TRY(hipGraphGetNodes(g, nodes.data(), &n_nodes));
        out->nodes.resize(n_nodes);

        std::unordered_map<hipGraphNode_t, int> node_idx;
        node_idx.reserve(n_nodes);
        for (size_t i = 0; i < n_nodes; ++i) {
            node_idx.emplace(nodes[i], (int)i);
            hipGraphNodeType ntype = hipGraphNodeTypeEmpty;
            HIP_TRY(hipGraphNodeGetType(nodes[i], &ntype));
            cuda_tape::NodeDesc& nd = out->nodes[i];
            switch (ntype) {
                case hipGraphNodeTypeKernel: {
                    hipKernelNodeParams kp{};
                    HIP_TRY(hipGraphKernelNodeGetParams(nodes[i], &kp));
                    nd.kind       = cuda_tape::NodeKind::Kernel;
                    nd.rec_kind   = 0;
                    nd.func       = kp.func;
                    nd.grid[0]    = kp.gridDim.x;
                    nd.grid[1]    = kp.gridDim.y;
                    nd.grid[2]    = kp.gridDim.z;
                    nd.block[0]   = kp.blockDim.x;
                    nd.block[1]   = kp.blockDim.y;
                    nd.block[2]   = kp.blockDim.z;
                    nd.smem_bytes = kp.sharedMemBytes;
                    break;
                }
                case hipGraphNodeTypeMemcpy: {
                    hipMemcpy3DParms mp{};
                    HIP_TRY(hipGraphMemcpyNodeGetParams(nodes[i], &mp));
                    nd.kind      = cuda_tape::NodeKind::Memcpy;
                    nd.rec_kind  = 0;
                    nd.src_ptr   = mp.srcPtr.ptr;
                    nd.dst_ptr   = mp.dstPtr.ptr;
                    nd.src_array = mp.srcArray;
                    nd.dst_array = mp.dstArray;
                    nd.src_pos[0] = mp.srcPos.x;
                    nd.src_pos[1] = mp.srcPos.y;
                    nd.src_pos[2] = mp.srcPos.z;
                    nd.dst_pos[0] = mp.dstPos.x;
                    nd.dst_pos[1] = mp.dstPos.y;
                    nd.dst_pos[2] = mp.dstPos.z;
                    nd.src_pitch = mp.srcPtr.pitch;
                    nd.dst_pitch = mp.dstPtr.pitch;
                    nd.width     = mp.extent.width;
                    nd.height    = mp.extent.height;
                    nd.depth     = mp.extent.depth;
                    nd.copy_kind = (int)mp.kind;
                    break;
                }
                case hipGraphNodeTypeMemset: {
                    hipMemsetParams ms{};
                    HIP_TRY(hipGraphMemsetNodeGetParams(nodes[i], &ms));
                    nd.kind      = cuda_tape::NodeKind::Memset;
                    nd.rec_kind  = 0;
                    nd.dst_ptr   = ms.dst;
                    nd.dst_pitch = ms.pitch;
                    nd.fill_val  = (int)ms.value;
                    nd.elem_size = ms.elementSize;
                    nd.width     = ms.width;
                    nd.height    = ms.height;
                    break;
                }
                case hipGraphNodeTypeHost: {
                    hipHostNodeParams hp{};
                    HIP_TRY(hipGraphHostNodeGetParams(nodes[i], &hp));
                    nd.kind      = cuda_tape::NodeKind::Host;
                    nd.rec_kind  = 0;
                    nd.host_fn   = reinterpret_cast<const void*>(hp.fn);
                    nd.host_data = hp.userData;
                    break;
                }
                case hipGraphNodeTypeEventRecord: {
                    hipEvent_t ev = nullptr;
                    HIP_TRY(hipGraphEventRecordNodeGetEvent(nodes[i], &ev));
                    nd.kind      = cuda_tape::NodeKind::EventRecord;
                    nd.rec_kind  = 1;
                    nd.event_ptr = ev;
                    break;
                }
                case hipGraphNodeTypeWaitEvent: {
                    hipEvent_t ev = nullptr;
                    HIP_TRY(hipGraphEventWaitNodeGetEvent(nodes[i], &ev));
                    nd.kind      = cuda_tape::NodeKind::EventWait;
                    nd.rec_kind  = 1;
                    nd.event_ptr = ev;
                    break;
                }
                case hipGraphNodeTypeEmpty:
                    nd.kind     = cuda_tape::NodeKind::Empty;
                    nd.rec_kind = 1;
                    break;
                default:
                    nd.kind       = cuda_tape::NodeKind::Other;
                    nd.rec_kind   = 0;
                    nd.other_type = (int)ntype;
                    break;
            }
        }

        size_t n_edges = 0;
        HIP_TRY(hipGraphGetEdges(g, nullptr, nullptr, &n_edges));
        if (n_edges > 0) {
            std::vector<hipGraphNode_t> from(n_edges), to(n_edges);
            HIP_TRY(hipGraphGetEdges(g, from.data(), to.data(), &n_edges));
            out->edges.reserve(n_edges);
            for (size_t i = 0; i < n_edges; ++i) {
                auto fi = node_idx.find(from[i]);
                auto ti = node_idx.find(to[i]);
                if (fi != node_idx.end() && ti != node_idx.end()) {
                    out->edges.emplace_back(fi->second, ti->second);
                }
            }
        }
        cuda_tape::canonicalize_snapshot(out);
        return RAD_OK;
    }
};

cuda_tape::TapeEngine<HipWin32TapeOps>& hip_tape_engine() {
    static cuda_tape::TapeEngine<HipWin32TapeOps> eng;
    return eng;
}

std::mutex                      g_warmed_mu;
std::unordered_set<hipStream_t> g_warmed_streams;

int hip_tape_note_uncapturable(hipStream_t s, const char* reason) {
    if (!hipgraph_enabled()) return RAD_OK;
    return hip_tape_engine().note_uncapturable(s, reason);
}

/* ------------------------------------------------------------------ devices */

int d_count(void) {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess) return 0;
    return n;
}

int d_set(int device) {
    HIP_TRY(hipSetDevice(device));
    return RAD_OK;
}

int d_integrated(int device) {
    int v = 0;
    return hipDeviceGetAttribute(&v, hipDeviceAttributeIntegrated, device) == hipSuccess ? v : 0;
}

int d_vram_used(int device, int64_t* out) {
    if (!out || device < 0) return RAD_E_INVAL;
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, device) != hipSuccess) return RAD_E_UNSUPPORTED;
    const DxgiVramInfo dx = query_dxgi_vram(device, p);
    if (!dx.ok) return RAD_E_UNSUPPORTED;
    const bool unified = d_integrated(device) != 0;
    const uint64_t used = unified ? (dx.local_usage + dx.nonlocal_usage) : dx.local_usage;
    *out = (int64_t)used;
    return RAD_OK;
}

int d_props(int device, RadDeviceProps* out) {
    if (!out) return RAD_E_INVAL;
    hipDeviceProp_t p{};
    HIP_TRY(hipGetDeviceProperties(&p, device));
    std::memset(out, 0, sizeof *out);

    std::snprintf(out->name, sizeof out->name, "%.*s", (int)(sizeof out->name) - 1, p.name);
    std::snprintf(out->arch, sizeof out->arch, "%.*s", (int)(sizeof out->arch) - 1, p.gcnArchName);
    if (char* c = std::strchr(out->arch, ':')) *c = '\0';

    out->device_id  = device;
    out->n_cu       = p.multiProcessorCount;
    out->warp_size  = p.warpSize;
    out->vram_bytes = (int64_t)p.totalGlobalMem;
    out->lds_bytes  = (int64_t)p.sharedMemPerBlock;
    out->mem_bw_bytes_per_s =
        (int64_t)p.memoryClockRate * 1000LL * ((int64_t)p.memoryBusWidth / 8) * 2;
    out->is_host_backend = 0;
    out->unified    = d_integrated(device);

    /* Query hipMemGetInfo while preserving the calling thread's selected device. */
    int prev = -1;
    const bool got_prev = (hipGetDevice(&prev) == hipSuccess);
    const bool selected = got_prev && (prev == device);
    if (selected || hipSetDevice(device) == hipSuccess) {
        size_t freeb = 0, totalb = 0;
        if (hipMemGetInfo(&freeb, &totalb) == hipSuccess) {
            out->vram_free = (int64_t)freeb;
            if (totalb) out->vram_bytes = (int64_t)totalb;
        }
        if (got_prev && !selected) HIP_NOTE(hipSetDevice(prev));
    }

    /* Cross-check with Windows WDDM / DXGI memory budget and Strix Halo carve-out handling. */
    const DxgiVramInfo dx = query_dxgi_vram(device, p);
    if (!out->unified) {
        if (dx.ok && dx.local_budget > 0) {
            const int64_t dxgi_avail = dx.local_budget > dx.local_usage
                                           ? (int64_t)(dx.local_budget - dx.local_usage)
                                           : 0;
            if (out->vram_free <= 0 || dxgi_avail < out->vram_free) {
                out->vram_free = dxgi_avail;
            }
        }
    } else {
        /* Integrated / APU (e.g. Strix Halo gfx1151): BIOS carve-out may report a smaller
         * totalGlobalMem than the WDDM local+shared budget, while free memory must never exceed
         * Windows available physical RAM (GlobalMemoryStatusEx). */
        if (dx.ok) {
            const uint64_t dxgi_total = dx.local_budget + dx.nonlocal_budget;
            const uint64_t dxgi_used  = dx.local_usage + dx.nonlocal_usage;
            const int64_t  dxgi_avail = dxgi_total > dxgi_used ? (int64_t)(dxgi_total - dxgi_used) : 0;
            if ((int64_t)dxgi_total > out->vram_bytes) {
                out->vram_bytes = (int64_t)dxgi_total;
            }
            if (dxgi_avail > out->vram_free) {
                out->vram_free = dxgi_avail;
            }
        }
        win::WinMemInfo mi{};
        if (win::query_mem_info(&mi) && mi.avail_phys >= 0) {
            if (out->vram_free <= 0 || mi.avail_phys < out->vram_free) {
                out->vram_free = mi.avail_phys;
            }
            if (mi.total_phys > 0 && out->vram_bytes > mi.total_phys) {
                out->vram_bytes = mi.total_phys;
            }
        }
    }

    const int n = d_count();
    for (int i = 0; i < n && !out->supports_p2p; ++i) {
        if (i == device) continue;
        int can = 0;
        if (hipDeviceCanAccessPeer(&can, device, i) == hipSuccess && can) out->supports_p2p = 1;
    }
    return RAD_OK;
}

int d_peer_access(int self, int peer) {
    int can = 0;
    HIP_TRY(hipDeviceCanAccessPeer(&can, self, peer));
    return can ? 1 : 0;
}

int d_pci_address(int device, char* out, int cap) {
    if (!out || cap <= 0) return RAD_E_INVAL;
    char bus[64] = { 0 };
    HIP_TRY(hipDeviceGetPCIBusId(bus, (int)sizeof bus, device));
    unsigned dom = 0, b = 0, d = 0, f = 0;
    if (std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) != 4) {
        device_set_error("hipDeviceGetPCIBusId(%d): '%s' is not a PCI address", device, bus);
        return RAD_E_IO;
    }
    std::snprintf(out, (size_t)cap, "%04x:%02x:%02x.%x", dom, b, d, f);
    return RAD_OK;
}

int d_runtime_version(char* out, int cap) {
    if (!out || cap <= 0) return RAD_E_INVAL;
    int v = 0;
    HIP_TRY(hipRuntimeGetVersion(&v));
    std::snprintf(out, (size_t)cap, "HIP %d.%d.%d (Win32)",
                  v / 10000000, (v / 100000) % 100, v % 100000);
    return RAD_OK;
}

int d_enable_peer(int self, int peer) {
    if (self == peer) return RAD_OK;
    int can = 0;
    HIP_TRY(hipDeviceCanAccessPeer(&can, self, peer));
    if (!can) {
        device_set_error("rad_dev_enable_peer(%d, %d): no peer path reported by driver", self, peer);
        return RAD_E_UNSUPPORTED;
    }
    int prev = 0;
    HIP_TRY(hipGetDevice(&prev));
    HIP_TRY(hipSetDevice(self));
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    HIP_NOTE(hipSetDevice(prev));
    if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled)
        return hip_fail(e, "hipDeviceEnablePeerAccess");
    return RAD_OK;
}

/* ------------------------------------------------------------------ memory */

void* d_alloc(int64_t bytes, int kind) {
    if (bytes <= 0) {
        device_set_error("rad_dev_alloc(%lld): size must be positive", (long long)bytes);
        return nullptr;
    }
    if (kind != RAD_MEM_HOST) {
        if (hip_tape_note_uncapturable(nullptr, "rad_dev_alloc during HIP graph capture") != RAD_OK)
            return nullptr;
    }
    void* p = nullptr;
    hipError_t e = hipSuccess;
    switch (kind) {
        case RAD_MEM_DEVICE:
            e = hipMalloc(&p, (size_t)bytes);
            break;
        case RAD_MEM_HOST_PINNED:
        case RAD_MEM_HOST_MAPPED:
            e = hipHostMalloc(&p, (size_t)bytes, hipHostMallocMapped);
            if (e == hipSuccess && p) {
                void* dp = nullptr;
                if (hipHostGetDevicePointer(&dp, p, 0) != hipSuccess || !dp) {
                    (void)hipGetLastError();
                    hipPointerAttribute_t attr{};
                    if (hipPointerGetAttributes(&attr, p) == hipSuccess) dp = attr.devicePointer;
                    else (void)hipGetLastError();
                }
                pinned_add(p, bytes, dp);
            }
            break;
        case RAD_MEM_HOST: {
            const size_t aligned = (size_t)(((uint64_t)bytes + 4095ull) & ~4095ull);
            p = _aligned_malloc(aligned, 4096);
            if (!p) e = hipErrorOutOfMemory;
            break;
        }
        default:
            device_set_error("rad_dev_alloc: unknown memory kind %d", kind);
            return nullptr;
    }
    if (e != hipSuccess || !p) {
        hip_fail(e == hipSuccess ? hipErrorOutOfMemory : e, "rad_dev_alloc");
        return nullptr;
    }
    return p;
}

void d_free(void* p, int kind) {
    if (!p) return;
    if (kind != RAD_MEM_HOST) {
        (void)hip_tape_note_uncapturable(nullptr, "rad_dev_free during HIP graph capture");
    }
    switch (kind) {
        case RAD_MEM_DEVICE:
            HIP_NOTE(hipFree(p));
            break;
        case RAD_MEM_HOST_PINNED:
        case RAD_MEM_HOST_MAPPED:
            pinned_drop(p);
            HIP_NOTE(hipHostFree(p));
            break;
        case RAD_MEM_HOST:
            _aligned_free(p);
            break;
        default:
            RAD_WARN("device(hip-win32): rad_dev_free(%p): unknown kind %d", p, kind);
            break;
    }
}

void* d_host_ptr(void* p) {
    if (!p) return nullptr;
    hipPointerAttribute_t a{};
    if (hipPointerGetAttributes(&a, p) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }
    return a.hostPointer;
}

void* d_device_ptr(void* p) {
    if (!p) return nullptr;
    hipPointerAttribute_t a{};
    if (hipPointerGetAttributes(&a, p) == hipSuccess && a.devicePointer) return a.devicePointer;
    (void)hipGetLastError();
    void* d = nullptr;
    if (hipHostGetDevicePointer(&d, p, 0) == hipSuccess) return d;
    (void)hipGetLastError();
    return nullptr;
}

/* ------------------------------------------------------------------ streams & events */

int d_stream_create(RadStream* out, int high_priority) {
    if (!out) return RAD_E_INVAL;
    hipStream_t s = nullptr;
    if (high_priority) {
        int lo = 0, hi = 0;
        if (hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess && hi != lo) {
            HIP_TRY(hipStreamCreateWithPriority(&s, hipStreamNonBlocking, hi));
            *out = (RadStream)s;
            return RAD_OK;
        }
        (void)hipGetLastError();
    }
    HIP_TRY(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    *out = (RadStream)s;
    return RAD_OK;
}

void d_stream_destroy(RadStream s) {
    if (!s) return;
    const hipStream_t hs = (hipStream_t)s;
    if (hipgraph_enabled()) hip_tape_engine().forget_stream(hs);
    {
        std::lock_guard<std::mutex> lk(g_warmed_mu);
        g_warmed_streams.erase(hs);
    }
    HIP_NOTE(hipStreamDestroy(hs));
}

int d_stream_sync(RadStream s) {
    if (!s) {
        device_set_error("rad_stream_sync: null stream");
        return RAD_E_INVAL;
    }
    const hipStream_t hs = (hipStream_t)s;
    RAD_TRY(hip_tape_note_uncapturable(hs, "rad_stream_sync during HIP graph capture"));
    HIP_TRY(hipStreamSynchronize(hs));
    return RAD_OK;
}

struct HipWin32Event {
    hipEvent_t ev    = nullptr;
    unsigned   flags = 0;
};

int d_event_create(RadEvent* out, unsigned flags) {
    if (!out) return RAD_E_INVAL;
    /* Keep timing enabled so rad_event_elapsed_ms works uniformly; use blocking sync when
     * RAD_EVENT_HOST_WAIT is requested so host waits do not busy-spin a CPU core. */
    const unsigned hflags = (flags & RAD_EVENT_HOST_WAIT) ? hipEventBlockingSync : hipEventDefault;
    hipEvent_t ev = nullptr;
    HIP_TRY(hipEventCreateWithFlags(&ev, hflags));
    auto* wrap = new (std::nothrow) HipWin32Event{ ev, flags };
    if (!wrap) {
        HIP_NOTE(hipEventDestroy(ev));
        return RAD_E_NOMEM;
    }
    *out = static_cast<RadEvent>(wrap);
    return RAD_OK;
}

void d_event_destroy(RadEvent e) {
    if (!e) return;
    auto* wrap = static_cast<HipWin32Event*>(e);
    if (wrap->ev) {
        if (hipgraph_enabled()) hip_tape_engine().forget_event(wrap->ev);
        HIP_NOTE(hipEventDestroy(wrap->ev));
    }
    delete wrap;
}

int d_event_record(RadEvent e, RadStream s) {
    if (!e || !s) {
        device_set_error("rad_event_record: null event or stream");
        return RAD_E_INVAL;
    }
    auto* wrap = static_cast<HipWin32Event*>(e);
    const hipStream_t hs = (hipStream_t)s;
    const bool capturing = hipgraph_enabled() && hip_tape_engine().is_capturing_stream(hs);
    if (capturing && (wrap->flags & RAD_EVENT_HOST_WAIT)) {
        /* Host-waited events recorded inside graph capture must emit an external record node
         * so every replay re-signals the event for host rad_event_sync(). */
#ifdef hipEventRecordExternal
        HIP_TRY(hipEventRecordWithFlags(wrap->ev, hs, hipEventRecordExternal));
#else
        HIP_TRY(hipEventRecord(wrap->ev, hs));
#endif
        hip_tape_engine().forget_event(wrap->ev);
    } else {
        HIP_TRY(hipEventRecord(wrap->ev, hs));
        if (hipgraph_enabled()) {
            if (capturing) hip_tape_engine().note_event_record(wrap->ev, hs);
            else           hip_tape_engine().forget_event(wrap->ev);
        }
    }
    return RAD_OK;
}

int d_event_wait(RadStream s, RadEvent e) {
    if (!s || !e) {
        device_set_error("rad_event_wait: null stream or event");
        return RAD_E_INVAL;
    }
    auto* wrap = static_cast<HipWin32Event*>(e);
    const hipStream_t hs = (hipStream_t)s;
    const bool capturing = hipgraph_enabled() && hip_tape_engine().is_capturing_stream(hs);
#ifdef hipEventWaitExternal
    const unsigned wait_flags =
        (capturing && !hip_tape_engine().is_event_captured(wrap->ev))
            ? static_cast<unsigned>(hipEventWaitExternal)
            : 0u;
#else
    const unsigned wait_flags = 0u;
#endif
    HIP_TRY(hipStreamWaitEvent(hs, wrap->ev, wait_flags));
    if (hipgraph_enabled()) hip_tape_engine().note_event_wait(hs, wrap->ev);
    return RAD_OK;
}

int d_event_query(RadEvent e) {
    if (!e) return RAD_E_INVAL;
    auto* wrap = static_cast<HipWin32Event*>(e);
    const hipError_t st = hipEventQuery(wrap->ev);
    if (st == hipSuccess) return 1;
    if (st == hipErrorNotReady) {
        (void)hipGetLastError();
        return 0;
    }
    return hip_fail(st, "hipEventQuery");
}

int d_event_sync(RadEvent e) {
    if (!e) return RAD_E_INVAL;
    auto* wrap = static_cast<HipWin32Event*>(e);
    /* Contract (device.h:32-33, host.cpp, aql.cpp, cuda_device.cpp): refuse host sync on
     * events created without RAD_EVENT_HOST_WAIT. */
    if (!(wrap->flags & RAD_EVENT_HOST_WAIT)) {
        device_set_error("rad_event_sync: event was created without RAD_EVENT_HOST_WAIT");
        return RAD_E_INVAL;
    }
    if (hipgraph_enabled() && hip_tape_engine().is_event_captured(wrap->ev)) {
        RAD_TRY(hip_tape_note_uncapturable(nullptr, "rad_event_sync on captured event"));
    }
    HIP_TRY(hipEventSynchronize(wrap->ev));
    return RAD_OK;
}

int d_event_elapsed_ms(RadEvent a, RadEvent b, float* out) {
    if (!a || !b || !out) return RAD_E_INVAL;
    auto* wa = static_cast<HipWin32Event*>(a);
    auto* wb = static_cast<HipWin32Event*>(b);
    float ms = 0.0f;
    HIP_TRY(hipEventElapsedTime(&ms, wa->ev, wb->ev));
    *out = ms;
    return RAD_OK;
}

void d_host_wrote(void) {
    /* HIP/PAL on Windows issues system-scope visibility around kernel launches. */
}

/* ------------------------------------------------------------------ copies & fills */

int d_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream s) {
    if (!s) {
        device_set_error("rad_memcpy_async: null stream");
        return RAD_E_INVAL;
    }
    if (bytes < 0) {
        device_set_error("rad_memcpy_async: negative size %lld", (long long)bytes);
        return RAD_E_INVAL;
    }
    if (bytes == 0) return RAD_OK;
    if (!dst || !src) return RAD_E_INVAL;

    const hipStream_t hs = (hipStream_t)s;
    const void* gd = nullptr;
    const void* gs = nullptr;
    const PtrLoc dl = classify_ptr_dev(dst, bytes, &gd);
    const PtrLoc sl = classify_ptr_dev(src, bytes, &gs);
    const bool both_gpu = (dl != PtrLoc::PageableHost && sl != PtrLoc::PageableHost && gd && gs);
    const bool capturing = hipgraph_enabled() && hip_tape_engine().is_capturing_stream(hs);

    if (both_gpu && (sdma_disabled() || capturing)) {
        const bool link = (dl == PtrLoc::PinnedHost || sl == PtrLoc::PinnedHost);
        if (rad_win_hip_copy(const_cast<void*>(gd), gs, (uint64_t)bytes, s, link) != 0) {
            device_set_error("rad_memcpy_async: compute blit kernel launch failed");
            return RAD_E_DEVICE;
        }
        return RAD_OK;
    }

    if (!both_gpu) {
        RAD_TRY(hip_tape_note_uncapturable(hs, "pageable rad_memcpy_async during HIP graph capture"));
    }
    HIP_TRY(hipMemcpyAsync(dst, src, (size_t)bytes, hipMemcpyDefault, hs));
    return RAD_OK;
}

int d_memcpy_2d_async(void* dst, int64_t dpitch, const void* src, int64_t spitch,
                      int64_t width, int64_t height, RadStream s) {
    if (!s) {
        device_set_error("rad_memcpy_2d_async: null stream");
        return RAD_E_INVAL;
    }
    if (width < 0 || height < 0 || dpitch < width || spitch < width) {
        device_set_error("rad_memcpy_2d_async: invalid geometry");
        return RAD_E_INVAL;
    }
    if (width == 0 || height == 0) return RAD_OK;
    if (!dst || !src) return RAD_E_INVAL;

    const hipStream_t hs = (hipStream_t)s;
    const int64_t dspan = (height - 1) * dpitch + width;
    const int64_t sspan = (height - 1) * spitch + width;
    const void* gd = nullptr;
    const void* gs = nullptr;
    const PtrLoc dl = classify_ptr_dev(dst, dspan, &gd);
    const PtrLoc sl = classify_ptr_dev(src, sspan, &gs);
    const bool both_gpu = (dl != PtrLoc::PageableHost && sl != PtrLoc::PageableHost && gd && gs);
    const bool capturing = hipgraph_enabled() && hip_tape_engine().is_capturing_stream(hs);

    if (both_gpu && (sdma_disabled() || capturing)) {
        if (rad_win_hip_copy2d(const_cast<void*>(gd), (uint64_t)dpitch, gs, (uint64_t)spitch,
                               (uint64_t)width, (uint64_t)height, s) != 0) {
            device_set_error("rad_memcpy_2d_async: compute 2D blit kernel launch failed");
            return RAD_E_DEVICE;
        }
        return RAD_OK;
    }

    if (!both_gpu) {
        RAD_TRY(hip_tape_note_uncapturable(hs, "pageable rad_memcpy_2d_async during HIP graph capture"));
    }
    HIP_TRY(hipMemcpy2DAsync(dst, (size_t)dpitch, src, (size_t)spitch,
                             (size_t)width, (size_t)height, hipMemcpyDefault, hs));
    return RAD_OK;
}

int d_memset_async(void* dst, int value, int64_t bytes, RadStream s) {
    if (!s) {
        device_set_error("rad_memset_async: null stream");
        return RAD_E_INVAL;
    }
    if (bytes < 0) {
        device_set_error("rad_memset_async: negative size %lld", (long long)bytes);
        return RAD_E_INVAL;
    }
    if (bytes == 0) return RAD_OK;
    if (!dst) return RAD_E_INVAL;

    const void* gd = nullptr;
    const PtrLoc dl = classify_ptr_dev(dst, bytes, &gd);
    if (dl == PtrLoc::PageableHost || !gd) {
        device_set_error("rad_memset_async: destination must be device or pinned/mapped host memory");
        return RAD_E_INVAL;
    }
    if (rad_win_hip_fill(const_cast<void*>(gd), value, (uint64_t)bytes, s) != 0) {
        device_set_error("rad_memset_async: compute fill kernel launch failed");
        return RAD_E_DEVICE;
    }
    return RAD_OK;
}

int d_memcpy_ranges_async(void* dst, const void* src, int64_t prefix,
                          const RadCopyRange* ranges, int n, RadStream s) {
    if (!s) {
        device_set_error("rad_memcpy_ranges_async: null stream");
        return RAD_E_INVAL;
    }
    if (prefix < 0 || (prefix & 15) != 0 || n < 0 || (n > 0 && !ranges)) {
        device_set_error("rad_memcpy_ranges_async: invalid prefix or range list");
        return RAD_E_INVAL;
    }
    if (prefix == 0 && n == 0) return RAD_OK;
    if (!dst || !src) return RAD_E_INVAL;
    if (((uintptr_t)dst & 15u) != 0 || ((uintptr_t)src & 15u) != 0) {
        device_set_error("rad_memcpy_ranges_async: bases must be 16-byte aligned");
        return RAD_E_INVAL;
    }
    const void* gd = nullptr;
    const void* gs = nullptr;
    const void* gr = nullptr;
    const PtrLoc dl = classify_ptr_dev(dst, prefix, &gd);
    const PtrLoc sl = classify_ptr_dev(src, prefix, &gs);
    const PtrLoc rl = n > 0 ? classify_ptr_dev(ranges, (int64_t)n * (int64_t)sizeof(RadCopyRange), &gr)
                            : PtrLoc::Device;

    /* Validate range descriptors when host-readable (either pinned/mapped or pageable host). */
    if (n > 0 && rl != PtrLoc::Device) {
        for (int i = 0; i < n; ++i) {
            if (ranges[i].src < 0 || ranges[i].dst < 0 || ranges[i].bytes < 0 ||
                (ranges[i].src & 3) || (ranges[i].dst & 3) || (ranges[i].bytes & 3)) {
                device_set_error("rad_memcpy_ranges_async: unaligned/negative range %d", i);
                return RAD_E_INVAL;
            }
        }
    }

    if (dl != PtrLoc::PageableHost && sl != PtrLoc::PageableHost && gd && gs &&
        (n == 0 || (rl != PtrLoc::PageableHost && gr)) &&
        (((uintptr_t)gd | (uintptr_t)gs) & 15u) == 0u) {
        if (rad_win_hip_ranges(const_cast<void*>(gd), gs, (uint64_t)prefix,
                               (const RadCopyRange*)gr, n, s) != 0) {
            device_set_error("rad_memcpy_ranges_async: compute range-copy kernel launch failed");
            return RAD_E_DEVICE;
        }
        return RAD_OK;
    }

    /* Fallback when `ranges` is host-only or either endpoint is pageable: decompose into
     * per-range copies (still compute-queue blits when dst/src are GPU-accessible!). */
    if (n > 0 && rl == PtrLoc::Device) {
        device_set_error("rad_memcpy_ranges_async: device-only ranges require GPU-accessible src/dst");
        return RAD_E_UNSUPPORTED;
    }
    if (prefix > 0) RAD_TRY(d_memcpy_async(dst, src, prefix, s));
    auto* db = static_cast<uint8_t*>(dst);
    const auto* sb = static_cast<const uint8_t*>(src);
    for (int i = 0; i < n; ++i) {
        if (ranges[i].bytes > 0) {
            RAD_TRY(d_memcpy_async(db + ranges[i].dst, sb + ranges[i].src, ranges[i].bytes, s));
        }
    }
    return RAD_OK;
}

int d_memcpy_2d_cvt_async(void* dst, int64_t dpitch, int dst_dtype, const void* src,
                          int64_t spitch, int src_dtype, int64_t n, int64_t height,
                          RadStream s) {
    if (!s) {
        device_set_error("rad_memcpy_2d_cvt_async: null stream");
        return RAD_E_INVAL;
    }
    if (n == 0 || height == 0) return RAD_OK;
    if (!dst || !src) return RAD_E_INVAL;
    if (!rad_cvt::pair_ok(dst_dtype, src_dtype)) {
        device_set_error("rad_memcpy_2d_cvt_async: unsupported dtype pair %d -> %d",
                         src_dtype, dst_dtype);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t se = rad_dtype_bytes((uint32_t)src_dtype, 1);
    const int64_t de = rad_dtype_bytes((uint32_t)dst_dtype, 1);
    const int64_t sw = n * se;
    const int64_t dw = n * de;
    if (spitch < sw || dpitch < dw ||
        ((uintptr_t)src % (uintptr_t)se) != 0 || ((uintptr_t)dst % (uintptr_t)de) != 0 ||
        (spitch % se) != 0 || (dpitch % de) != 0) {
        device_set_error("rad_memcpy_2d_cvt_async: misaligned base or pitch");
        return RAD_E_INVAL;
    }

    const int64_t sspan = (height - 1) * spitch + sw;
    const int64_t dspan = (height - 1) * dpitch + dw;
    const void* gd = nullptr;
    const void* gs = nullptr;
    const PtrLoc dl = classify_ptr_dev(dst, dspan, &gd);
    const PtrLoc sl = classify_ptr_dev(src, sspan, &gs);

    if (dl != PtrLoc::PageableHost && sl != PtrLoc::PageableHost && gd && gs) {
        if (rad_win_hip_cvt2d(const_cast<void*>(gd), (uint64_t)dpitch, dst_dtype, gs,
                              (uint64_t)spitch, src_dtype, (uint64_t)n, (uint64_t)height, s) != 0) {
            device_set_error("rad_memcpy_2d_cvt_async: compute convert kernel launch failed");
            return RAD_E_DEVICE;
        }
        return RAD_OK;
    }

    /* Host-staged fallback when either side is pageable host memory. */
    const hipStream_t hs = (hipStream_t)s;
    RAD_TRY(hip_tape_note_uncapturable(hs, "pageable rad_memcpy_2d_cvt_async during capture"));
    std::vector<unsigned char> sbuf((size_t)(height * sw));
    std::vector<unsigned char> dbuf((size_t)(height * dw));
    if (sl == PtrLoc::PageableHost) {
        for (int64_t r = 0; r < height; ++r)
            std::memcpy(sbuf.data() + (size_t)(r * sw),
                        (const unsigned char*)src + r * spitch, (size_t)sw);
    } else {
        HIP_TRY(hipMemcpy2DAsync(sbuf.data(), (size_t)sw, src, (size_t)spitch,
                                 (size_t)sw, (size_t)height, hipMemcpyDefault, hs));
        HIP_TRY(hipStreamSynchronize(hs));
    }
    for (int64_t r = 0; r < height; ++r) {
        unsigned char* dr = dbuf.data() + (size_t)(r * dw);
        const unsigned char* sr = sbuf.data() + (size_t)(r * sw);
        if (src_dtype == RAD_F32 && dst_dtype == RAD_BF16) {
            const auto* s32 = reinterpret_cast<const float*>(sr);
            auto* d16 = reinterpret_cast<uint16_t*>(dr);
            for (int64_t c = 0; c < n; ++c) d16[c] = rad_cvt::f32_to_bf16(s32[c]);
        } else if (src_dtype == RAD_F32 && dst_dtype == RAD_F16) {
            const auto* s32 = reinterpret_cast<const float*>(sr);
            auto* d16 = reinterpret_cast<uint16_t*>(dr);
            for (int64_t c = 0; c < n; ++c) d16[c] = rad_cvt::f32_to_f16_sat(s32[c]);
        } else if (src_dtype == RAD_BF16 && dst_dtype == RAD_F32) {
            const auto* s16 = reinterpret_cast<const uint16_t*>(sr);
            auto* d32 = reinterpret_cast<float*>(dr);
            for (int64_t c = 0; c < n; ++c) d32[c] = rad_cvt::bf16_to_f32(s16[c]);
        } else {
            const auto* s16 = reinterpret_cast<const uint16_t*>(sr);
            auto* d32 = reinterpret_cast<float*>(dr);
            for (int64_t c = 0; c < n; ++c) d32[c] = rad_cvt::f16_to_f32(s16[c]);
        }
    }
    if (dl == PtrLoc::PageableHost) {
        for (int64_t r = 0; r < height; ++r)
            std::memcpy((unsigned char*)dst + r * dpitch,
                        dbuf.data() + (size_t)(r * dw), (size_t)dw);
    } else {
        HIP_TRY(hipMemcpy2DAsync(dst, (size_t)dpitch, dbuf.data(), (size_t)dw,
                                 (size_t)dw, (size_t)height, hipMemcpyDefault, hs));
        HIP_TRY(hipStreamSynchronize(hs));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ HIP Graph tape hooks */

void d_tape_set_stream(RadStream primary, RadStream secondary) {
    hip_tape_engine().set_stream((hipStream_t)primary, (hipStream_t)secondary);
}

int d_tape_begin(void) {
    auto& eng = hip_tape_engine();
    const hipStream_t primary = eng.tls().bound_primary;
    if (primary && hipgraph_warmup_enabled()) {
        std::lock_guard<std::mutex> lk(g_warmed_mu);
        if (g_warmed_streams.insert(primary).second) {
            /* Let the very first pass on a stream run eagerly so Windows ROCclr/PAL lazily
             * initializes modules and queue scratch outside stream capture. Ctx::record_pass
             * retries recording on the next pass without blacklisting the pass key. */
            device_set_error("hip-win32: first-pass stream warmup before HIP Graph capture");
            return RAD_E_STATE;
        }
    }
    return eng.tape_begin();
}

int     d_tape_mark(void)                               { return hip_tape_engine().tape_mark(); }
int     d_tape_cut(void)                                { return hip_tape_engine().tape_cut(); }
void    d_tape_pause(int on)                            { hip_tape_engine().tape_pause(on); }
RadTape d_tape_end(int keep)                            { return hip_tape_engine().tape_end(keep); }
int     d_tape_len(RadTape t)                           { return hip_tape_engine().tape_len(t); }
int     d_tape_play(RadTape t, int from, int to)        { return hip_tape_engine().tape_play(t, from, to); }
int     d_tape_diff(RadTape a, RadTape b, char* w, int c) { return hip_tape_engine().tape_diff(a, b, w, c); }
void    d_tape_destroy(RadTape t)                       { hip_tape_engine().tape_destroy(t); }
int     d_tape_record(RadTape t, int i, int* k, uint32_t* q) {
    return hip_tape_engine().tape_record(t, i, k, q);
}
int     d_tape_set_overlap(RadTape t, int i, int on)    {
    return hip_tape_engine().tape_set_overlap(t, i, on);
}

DeviceBackend g_hip_win32 = {};

void init_hip_win32_vtable() {
    DeviceBackend& b = g_hip_win32;
    std::memset(&b, 0, sizeof b);
    b.name                = "hip-win32";
    b.count               = d_count;
    b.set                 = d_set;
    b.props               = d_props;
    b.enable_peer         = d_enable_peer;
    b.alloc               = d_alloc;
    b.free                = d_free;
    b.host_ptr            = d_host_ptr;
    b.device_ptr          = d_device_ptr;
    b.stream_create       = d_stream_create;
    b.stream_destroy      = d_stream_destroy;
    b.stream_sync         = d_stream_sync;
    b.event_create        = d_event_create;
    b.event_destroy       = d_event_destroy;
    b.event_record        = d_event_record;
    b.event_wait          = d_event_wait;
    b.event_query         = d_event_query;
    b.event_sync          = d_event_sync;
    b.event_elapsed_ms    = d_event_elapsed_ms;
    b.host_wrote          = d_host_wrote;
    b.memcpy_async        = d_memcpy_async;
    b.memcpy_2d_async     = d_memcpy_2d_async;
    b.memset_async        = d_memset_async;
    b.memcpy_ranges_async = d_memcpy_ranges_async;
    b.memcpy_2d_cvt_async = d_memcpy_2d_cvt_async;
    b.vram_used           = d_vram_used;
    b.process_vram        = d_vram_used;
    b.integrated          = d_integrated;
    b.peer_access         = d_peer_access;
    b.pci_address         = d_pci_address;
    b.runtime_version     = d_runtime_version;
    if (hipgraph_enabled()) {
        b.tape_begin       = d_tape_begin;
        b.tape_mark        = d_tape_mark;
        b.tape_pause       = d_tape_pause;
        b.tape_end         = d_tape_end;
        b.tape_len         = d_tape_len;
        b.tape_play        = d_tape_play;
        b.tape_diff        = d_tape_diff;
        b.tape_destroy     = d_tape_destroy;
        b.tape_record      = d_tape_record;
        b.tape_set_overlap = d_tape_set_overlap;
        b.tape_set_stream  = d_tape_set_stream;
        b.tape_cut         = d_tape_cut;
    }
}

}  /* namespace */

const DeviceBackend* hip_win32_backend_if_present(void) {
    int n = 0;
    const hipError_t e = hipGetDeviceCount(&n);
    if (e != hipSuccess || n <= 0) {
        RAD_DEBUG("device(hip-win32): hipGetDeviceCount -> %s, %d device(s)",
                  hipGetErrorName(e), n);
        return nullptr;
    }
    static std::once_flag once;
    std::call_once(once, init_hip_win32_vtable);
    RAD_INFO("device(hip-win32): PAL_DISABLE_SDMA=%d, GPU_RESOURCE_CACHE_SIZE=%s, HIPGraph=%s",
             sdma_disabled() ? 1 : 0,
             std::getenv("GPU_RESOURCE_CACHE_SIZE") ? std::getenv("GPU_RESOURCE_CACHE_SIZE") : "unset",
             hipgraph_enabled() ? "on" : "off");
    return &g_hip_win32;
}

}  /* namespace rad */

#endif /* _WIN32 && RAD_HAVE_HIP */
