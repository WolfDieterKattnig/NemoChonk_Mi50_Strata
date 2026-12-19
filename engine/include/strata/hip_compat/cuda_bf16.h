#pragma once
// Included only by HIP builds. Maps the CUDA bfloat16 type names onto HIP's.
// hip_bf16.h declares its own __shfl_*_sync overloads, which the shims in intrinsics.hpp would rename: hide them while
// it is parsed.
#pragma push_macro("__shfl_xor_sync")
#pragma push_macro("__shfl_down_sync")
#pragma push_macro("__shfl_up_sync")
#pragma push_macro("__shfl_sync")
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#include <hip/hip_bf16.h>
#pragma pop_macro("__shfl_sync")
#pragma pop_macro("__shfl_up_sync")
#pragma pop_macro("__shfl_down_sync")
#pragma pop_macro("__shfl_xor_sync")
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;

// Some ROCm releases (e.g. the community 7.14 gfx906 build) declare __ldg for every arithmetic and
// half/vector type (hip_ldg.h: each one is a plain load with a read-only hint) but none for
// bfloat16, which the BF16 FWHT kernels call. Define the overload for a wrapper type instead of the exact
// const __hip_bfloat16*: if a platform header ever declares the exact overload it wins outright,
// and this header can never collide with it (no redefinition, no ambiguity) on any ROCm version.
// HIP implements __ldg as a plain const load, so routing through unsigned short is codegen-identical.
struct StrataBf16Ptr {
    const __hip_bfloat16* p;
    __host__ __device__ StrataBf16Ptr(const __hip_bfloat16* q) : p(q) {}
};
__device__ __forceinline__ __hip_bfloat16 __ldg(StrataBf16Ptr q) {
    static_assert(sizeof(__hip_bfloat16) == sizeof(unsigned short), "bfloat16 is one u16");
    const unsigned short raw = ::__ldg(reinterpret_cast<const unsigned short*>(q.p));
    __hip_bfloat16 v;
    __builtin_memcpy(&v, &raw, sizeof(v));
    return v;
}

