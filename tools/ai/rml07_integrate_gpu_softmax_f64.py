"""Install RML07 opt-in native CUDA F64 row-softmax forward/backward.

Fail-closed patch: only insert into clean, audited shared C/CUDA files when
the expected existing declaration/logic still matches. Keep ABI optional:
if the matching export is absent, current CPU path remains available.
The dedicated CUDA kernel is in src/cuda/rudy_cuda_softmax_f64.cuh.

Runtime changes MUST be validated by isolated build and numerical tests
before any claim that the neural pipeline is fully GPU resident.
"""
from pathlib import Path

def replace_once(file,before,after):
    p=Path(file)
    s=p.read_text(encoding="utf-8")
    if s.count(before)!=1:
        raise RuntimeError(f"RML07_UNSAFE_PATCH_ANCHOR:{file} count={s.count(before)}")
    p.write_text(s.replace(before,after,1),encoding="utf-8")

if __name__=="__main__":
    ext="src/cuda/rudy_cuda_ext.cu"
    replace_once(ext,
       '#include "rudy_cuda_common.cuh"',
       '#include "rudy_cuda_common.cuh"\n'
       '#include "rudy_cuda_softmax_f64.cuh" // RML07 GPU-resident softmax forward/backward')

    header="include/rudy/ai/cuda_autograd.h"
    replace_once(header,
        'bool cudaElemMathForward(ObjTensor* in, ObjTensor* out, int op_code, double scalar_param);',
        'bool cudaSoftmaxRowsForward(ObjTensor* in, ObjTensor* out);\n'
        'bool cudaSoftmaxRowsBackward(ObjTensor* y, ObjTensor* dy, ObjTensor* dx);\n'
        'bool cudaElemMathForward(ObjTensor* in, ObjTensor* out, int op_code, double scalar_param);')

    cuda="src/ai/cuda_autograd.c"
    replace_once(cuda,
        'typedef int (*fn_cuda_elem_math_fwd)(const double*, double*, int, int, double);',
        'typedef int (*fn_cuda_softmax_f64)(const double*, double*, int, int);\n'
        'typedef int (*fn_cuda_softmax_bwd_f64)(const double*, const double*, double*, int, int);\n'
        'typedef int (*fn_cuda_elem_math_fwd)(const double*, double*, int, int, double);')
    replace_once(cuda,
        'static fn_cuda_elem_math_fwd g_cudaElemMathFwd = NULL;',
        'static fn_cuda_softmax_f64 g_cudaSoftmaxFwd = NULL;\n'
        'static fn_cuda_softmax_bwd_f64 g_cudaSoftmaxBwd = NULL;\n'
        'static fn_cuda_elem_math_fwd g_cudaElemMathFwd = NULL;')
    replace_once(cuda,
        'g_cudaElemMathFwd = (fn_cuda_elem_math_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_elem_math_f64");',
        'g_cudaSoftmaxFwd = (fn_cuda_softmax_f64)GetProcAddress(g_cudaDll, "rudy_cuda_softmax_rows_forward_f64");\n'
        '        g_cudaSoftmaxBwd = (fn_cuda_softmax_bwd_f64)GetProcAddress(g_cudaDll, "rudy_cuda_softmax_rows_backward_f64");\n'
        '        g_cudaElemMathFwd = (fn_cuda_elem_math_fwd)GetProcAddress(g_cudaDll, "rudy_cuda_elem_math_f64");')
    replace_once(cuda,
        'g_cudaElemMathFwd = (fn_cuda_elem_math_fwd)dlsym(g_cudaDll, "rudy_cuda_elem_math_f64");',
        'g_cudaSoftmaxFwd = (fn_cuda_softmax_f64)dlsym(g_cudaDll, "rudy_cuda_softmax_rows_forward_f64");\n'
        '        g_cudaSoftmaxBwd = (fn_cuda_softmax_bwd_f64)dlsym(g_cudaDll, "rudy_cuda_softmax_rows_backward_f64");\n'
        '        g_cudaElemMathFwd = (fn_cuda_elem_math_fwd)dlsym(g_cudaDll, "rudy_cuda_elem_math_f64");')

    marker='bool cudaElemMathForward(ObjTensor* in, ObjTensor* out, int op_code, double scalar_param) {'
    wrapper='''/* RML07: optional CUDA F64 row softmax. ABI loaded at runtime.
 * All kernels use GPU-addressed tensors and mirror back for CPU consumers,
 * matching KI-1/KI-1b tensor residency contracts. */
bool cudaSoftmaxRowsForward(ObjTensor* in, ObjTensor* out) {
    if (!cudaAutogradIsAvailable() || !g_cudaSoftmaxFwd ||
        !in || !out || in->ndim != 2 || out->ndim != 2)
        return false;
    if (!in->onGpu || !in->gpuPointer) return false;
    if (in->shape[0] <= 0 || in->shape[1] <= 0) return false;
    if (!cudaTensorEnsureGpuBuffer(out)) return false;
    const double* src=(const double*)in->gpuPointer;
    double* dst=(double*)out->gpuPointer;
    if (!g_cudaSoftmaxFwd(src,dst,(int)in->shape[0],(int)in->shape[1]))
        return false;
    cudaAutogradMirrorBackwardOutput(out,dst);
    out->onGpu=true;
    return true;
}
bool cudaSoftmaxRowsBackward(ObjTensor* y, ObjTensor* dy, ObjTensor* dx) {
    if (!cudaAutogradIsAvailable() || !g_cudaSoftmaxBwd ||
        !y || !dy || !dx || y->ndim!=2)
        return false;
    if (!y->onGpu || !y->gpuPointer || !dx->onGpu)
        return false;
    if (dy->totalElements!=y->totalElements ||
        dx->totalElements!=y->totalElements)
        return false;
    if (!cudaTensorEnsureGpuBuffer(dx)) return false;
    if (dx->data != NULL && !cudaTensorSyncToDevice(dx)) return false;
    /* dy's host mirror can have been modified by CPU autograd nodes.
     * Upload it when present; this deliberately prioritizes correctness
     * over full zero-transfer CUDA training. */
    if (dy->onGpu && dy->gpuPointer && dy->data != NULL &&
        !cudaTensorSyncToDevice(dy)) return false;
    const double* src=(const double*)y->gpuPointer;
    const double* grad=(dy->onGpu && dy->gpuPointer) ?
        (const double*)dy->gpuPointer : dy->data;
    double* result=(double*)dx->gpuPointer;
    if (!grad || !g_cudaSoftmaxBwd(src,grad,result,(int)y->shape[0],(int)y->shape[1]))
        return false;
    cudaAutogradMirrorBackwardOutput(dx,result);
    return true;
}

'''
    replace_once(cuda,marker,wrapper+marker)

    ops="src/ai/autograd_ops.c"
    old='''    ObjTensor* out = newTensor(a->ndim, a->shape);
    const double* aData = tensorGetDataOrDequant(a);
    if (a->ndim == 2) {
        int64_t rows = a->shape[0];'''
    new='''    ObjTensor* out = newTensor(a->ndim, a->shape);
    bool cudaDone=(a->ndim==2 && a->onGpu && a->gpuPointer &&
                   cudaSoftmaxRowsForward(a,out));
    if (!cudaDone) {
    if (a->onGpu && a->data==NULL && cudaAutogradIsAvailable())
        cudaTensorSyncToHost(a);
    const double* aData = tensorGetDataOrDequant(a);
    if (a->ndim == 2) {
        int64_t rows = a->shape[0];'''
    # Limit to first occurrence within softmax only.
    s=Path(ops).read_text(encoding="utf-8")
    pos=s.index("ObjTensor* autogradSoftmax(")
    end=s.index("ObjTensor* autogradSum(",pos)
    segment=s[pos:end]
    if segment.count(old)!=1 or segment.count('    if (a->requiresGrad) {')!=1:
        raise RuntimeError("RML07_AUTOGRAD_SOFTMAX_SOURCE_CHANGED")
    segment=segment.replace(old,new,1)
    segment=segment.replace('    if (a->requiresGrad) {',
                            '    } /* !cudaDone */\n    if (a->requiresGrad) {',1)
    Path(ops).write_text(s[:pos]+segment+s[end:],encoding="utf-8")

    engine="src/ai/autograd_engine.c"
    old='''            case AUTOGRAD_SOFTMAX: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureHostGrad(node->prev1);
                    if (node->ndim == 2) {'''
    new='''            case AUTOGRAD_SOFTMAX: {
                if (node->prev1 && node->prev1->requiresGrad) {
                    ensureHostGrad(node->prev1);
                    if (node->ndim==2 && node->onGpu &&
                        node->grad && node->grad->onGpu &&
                        cudaSoftmaxRowsBackward(node,node->grad,node->prev1->grad))
                        break; /* Native CUDA row softmax gradient accumulated */
                    if (node->ndim == 2) {'''
    replace_once(engine,old,new)
    print("RML07_GPU_SOFTMAX_NATIVE_SOURCES_PATCHED")
