#include "cudaDefs_h.cu"
#include "cuComplex.h"
#include <curand_kernel.h>
#include "ptycho.hpp"

cuFunc(multiplyProbe,(complexFormat* object, complexFormat* probe, complexFormat* U, WindowParams w, complexFormat *window),(object,probe,U,w,window),{
  cudaIdx();
  cuComplex tmp;
  if(x+w.shiftx >= w.objrow || y+w.shifty >= w.objcol || x+w.shiftx < 0 || y+w.shifty < 0) tmp.x = tmp.y = 0;
  else tmp =  object[(x+w.shiftx)*w.objcol+y+w.shifty];
  if(window) window[index] = tmp;
  U[index] = cuCmulf(probe[index], tmp);
})

cuFunc(getWindow,(complexFormat* object, WindowParams w, complexFormat *window),(object,w,window),{
  cudaIdx();
  cuComplex tmp;
  if(x+w.shiftx >= w.objrow || y+w.shifty >= w.objcol || x+w.shiftx < 0 || y+w.shifty < 0) tmp.x = tmp.y = 0;
  else tmp =  object[(x+w.shiftx)*w.objcol+y+w.shifty];
  window[index] = tmp;
})

// Fused getWindow+multiply (non-shift): window=object[..]; esw=pupil*window. 2 launches -> 1.
cuFunc(windowMultiply,(complexFormat* object, WindowParams w, complexFormat* pupil, complexFormat* esw, complexFormat* window),(object,w,pupil,esw,window),{
  cudaIdx();
  cuComplex tmp;
  if(x+w.shiftx >= w.objrow || y+w.shifty >= w.objcol || x+w.shiftx < 0 || y+w.shifty < 0) tmp.x = tmp.y = 0;
  else tmp =  object[(x+w.shiftx)*w.objcol+y+w.shifty];
  window[index] = tmp;
  esw[index] = pupil[index] * tmp;
})

// Fused getWindow+multiply+Fresnel (non-shift path); mirrors multiplyFresnelPhase_Device.
cuFunc(windowMultiplyFresnel,(complexFormat* object, WindowParams w, complexFormat* pupil, complexFormat* esw, complexFormat* window, Real phaseFactor),(object,w,pupil,esw,window,phaseFactor),{
  cudaIdx();
  cuComplex tmp;
  if(x+w.shiftx >= w.objrow || y+w.shifty >= w.objcol || x+w.shiftx < 0 || y+w.shifty < 0) tmp.x = tmp.y = 0;
  else tmp =  object[(x+w.shiftx)*w.objcol+y+w.shifty];
  window[index] = tmp;
  cuComplex e = pupil[index] * tmp;
  Real phase = phaseFactor*(sq(x-(cuda_row>>1))+sq(y-(cuda_column>>1)));
  cuComplex p;
  sincosf(phase, &p.y, &p.x);
  if(cabs(e)!=0) e *= p;
  esw[index] = e;
})

cuFunc(updateWindow,(complexFormat* object, WindowParams w, complexFormat *window, bool isFrequency),(object,w,window,isFrequency),{
  cudaIdx();
  int ox = x + w.shiftx;
  int oy = y + w.shifty;
  if(isFrequency){
    // Inverse of cropinner: match its wrap-around mapping (FFT ordering, DC at corners)
    int halfw_row = cuda_row / 2;
    int halfw_col = cuda_column / 2;
    ox = x >= halfw_row ? x + w.objrow - cuda_row : x;
    oy = y >= halfw_col ? y + w.objcol - cuda_column : y;
  }
  if(ox >= w.objrow || oy >= w.objcol || ox < 0 || oy < 0) return;
  object[ox * w.objcol + oy] = window[index];
})

cuFunc(addWindow,(complexFormat* object, WindowParams w, complexFormat *window),(object,w,window),{
  cudaIdx();
  if(x+w.shiftx >= w.objrow || y+w.shifty >= w.objcol || x+w.shiftx < 0 || y+w.shifty < 0) return;
  int idx = (x+w.shiftx)*w.objcol+y+w.shifty;
  object[idx].x = w.norm*window[index].x + object[idx].x;
  object[idx].y = w.norm*window[index].y + object[idx].y;
})


cuFunc(addWindow,(Real* object, WindowParams w, Real *window),(object,w,window),{
  cudaIdx();
  if(x+w.shiftx >= w.objrow || y+w.shifty >= w.objcol || x+w.shiftx < 0 || y+w.shifty < 0) return;
  int idx = (x+w.shiftx)*w.objcol+y+w.shifty;
  object[idx] = w.norm*window[index] + object[idx];
})


__forceinline__ __device__ void ePIE(cuComplex &target, cuComplex source, cuComplex &diff, Real maxi, Real param){
  Real denom = param/(maxi);
  source = cuCmulf(cuConjf(source),diff);
  target.x -= source.x*denom;
  target.y -= source.y*denom;
}

__forceinline__ __device__ void rPIE(cuComplex &target, cuComplex source, cuComplex &diff, Real maxi, Real param, const UpdateParams& p, Real stepsize = 1){
  Real denom = source.x*source.x+source.y*source.y;
//  if(denom < 8e-4*maxi) return;
  denom = stepsize/max(denom, param*max(maxi,p.sigma));
  target.x -= (source.x*diff.x + source.y*diff.y)*denom;
  target.y -= (source.x*diff.y - source.y*diff.x)*denom;
}
__forceinline__ __device__ void rPIE_step(cuComplex &target, cuComplex source, cuComplex &diff, Real maxi, Real param, const UpdateParams& p){
  Real denom = source.x*source.x+source.y*source.y;
//  if(denom < 8e-4*maxi) return;
  denom = 1./max(denom,param*max(maxi,p.sigma));
  target.x =-(source.x*diff.x + source.y*diff.y)*denom;
  target.y =-(source.x*diff.y - source.y*diff.x)*denom;
}

cuFunc(updateObject,(complexFormat* object, complexFormat* probe, complexFormat* U, UpdateParams p),(object,probe,U,p),{
  cuda1Idx()
  rPIE(object[index], probe[index], U[index], p.mod2maxProbe, p.alpha, p, p.objectStepsize);
})

cuFunc(updateObjectStep,(complexFormat* object, complexFormat* probe, complexFormat* U, UpdateParams p),(object,probe,U,p),{
  cuda1Idx()
  rPIE_step(object[index], probe[index], U[index], p.mod2maxProbe, p.alpha, p);
})

cuFunc(updateObjectAndProbe,(complexFormat* object, complexFormat* probe, complexFormat* U, UpdateParams p),(object,probe,U,p),{
  cuda1Idx()
  cuComplex objectdat= object[index];
  cuComplex probedat= probe[index];
  cuComplex diff= U[index];
  rPIE(objectdat, probedat, diff, p.mod2maxProbe, p.alpha, p, 0.5);
  rPIE(probedat, objectdat, diff, p.mod2maxObj, p.beta, p, p.probeStepsize);
  probe[index] = probedat;
  object[index] = objectdat;
})

cuFunc(updateObjectAndProbeStep,(complexFormat* object, complexFormat* probe, complexFormat* probeStep, complexFormat* U, UpdateParams p),(object,probe,probeStep,U,p),{
  cuda1Idx()
  cuComplex objectdat= object[index];
  cuComplex probedat= probe[index];
  cuComplex diff= U[index];
  rPIE(objectdat, probedat, diff, p.mod2maxProbe, p.alpha, p, p.objectStepsize);
  rPIE_step(probedat, objectdat, diff, p.mod2maxObj, p.beta, p);
  probeStep[index].x = probeStep[index].x + probedat.x*p.probeStepsize;
  probeStep[index].y = probeStep[index].y + probedat.y*p.probeStepsize;
  object[index] = objectdat;
})

cuFunc(updateObjectStepAndProbeStep,(complexFormat* object, complexFormat* probe, complexFormat* probeStep, complexFormat* U, UpdateParams p),(object,probe,probeStep,U,p),{
  cuda1Idx()
  cuComplex objectdat= object[index];
  cuComplex probedat= probe[index];
  cuComplex diff= U[index];
  rPIE_step(object[index], probedat, diff, p.mod2maxProbe, p.alpha, p);
  rPIE_step(probedat, objectdat, diff, p.mod2maxObj, p.beta, p);
  probeStep[index].x = probeStep[index].x + probedat.x*p.norm;
  probeStep[index].y = probeStep[index].y + probedat.y*p.norm;
})

cuFunc(random,(complexFormat* object, void* state),(object, state),{
  cuda1Idx()
  sincosf(curand_uniform(&((curandStatePhilox4_32_10*)state)[index])*2*M_PI, &object[index].y, &object[index].x);
})

cuFunc(randommul,(complexFormat* object, void* state, Real phase),(object, state, phase),{
  cuda1Idx()
  cuComplex tmp;
  sincosf(curand_normal(&((curandStatePhilox4_32_10*)state)[index])*phase, &tmp.y, &tmp.x);
  object[index] = cuCmulf(tmp, object[index]);
})

cuFunc(pupilFuncSS,(complexFormat* object, Real pupilsize, int period),(object, pupilsize, period),{
  cudaIdx()
  int shiftx = x - cuda_row/2;
  int shifty = y - cuda_column/2;
  if(shiftx*shiftx + shifty*shifty > (pupilsize*pupilsize)/4 || x % period != 0  || y % period != 0 ) object[index].x = 0;
  else object[index].x = 1;//3*gaussian(shiftx,shifty,r);
  object[index].y = 0;
})

cuFunc(pupilFunc,(complexFormat* object, Real pupilsize),(object, pupilsize),{
  cudaIdx()
  int shiftx = x - cuda_row/2;
  int shifty = y - cuda_column/2;
  if(shiftx*shiftx + shifty*shifty > (pupilsize*pupilsize)/4) object[index].x = 0;
  else object[index].x = 1;//3*gaussian(shiftx,shifty,r);
  object[index].y = 0;
})

cuFunc(multiplyx,(complexFormat* object, complexFormat* out),
    (object, out),
{
    cuda1Idx();
    Real x = ((unsigned int)index) / (unsigned int)cuda_column;  // Encourage uint div
    Real scale = x * (1.0f / (Real)cuda_row) - 0.5f;
    out[index].x = object[index].x * scale;
    out[index].y = object[index].y * scale;
})


cuFunc(multiplyy,(complexFormat* object, complexFormat* out),
    (object, out),
{
    cuda1Idx();
    Real y = index % cuda_column;
    Real scale = y * (1.0f / (Real)cuda_column) - 0.5f;
    out[index].x = object[index].x * scale;
    out[index].y = object[index].y * scale;
})

cuFunc(calcPartial,(Real* out, complexFormat* object, complexFormat* Fn, Real* pattern, Real* beamstop, UpdateParams p),(out, object,Fn,pattern,beamstop,p),{
  cuda1Idx();
  if(beamstop && beamstop[index] > 0.5){
    object[index].x = 0;
    return;
  }
  auto fntmp = Fn[index];
  Real fnmod2 = fntmp.x*fntmp.x + fntmp.y*fntmp.y;
  Real ret = fntmp.x*object[index].y - fntmp.y*object[index].x;
  Real fact = pattern[index]+p.delta;
  if(fact<0) fact = 0;
  ret*=1-sqrtf(fact/(fnmod2+p.delta));
  out[index] = ret;
})

cuFunc(solve_poisson_frequency_domain,(complexFormat* d_fft_data),
       (d_fft_data),
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;  // x: 0 to cuda_row/2
    int y = blockIdx.y * blockDim.y + threadIdx.y;  // y: 0 to cuda_column-1

    int x_max = cuda_row / 2 + 1;  // number of stored x per row
    if (x >= x_max || y >= cuda_column) return;

    // Map x back to physical frequency: [0..w/2] corresponds to positive frequencies
    // Negative x are implicit via conjugate symmetry
    int x_phys = x;
    int y_phys = (y <= cuda_column/2) ? y : y - cuda_column;

    // Avoid DC component
    if (x_phys == 0 && y_phys == 0) {
        d_fft_data[y * x_max + x] = make_cuFloatComplex(0.0f, 0.0f);
        return;
    }

    // Compute discrete Laplacian denominator: 4*sin²(π x/N) + 4*sin²(π y/M)
    Real fx = sinf(M_PI * (Real)x_phys / (Real)((x_max-1)*2));
    Real fy = sinf(M_PI * (Real)abs(y_phys) / (Real)cuda_column);  // symmetric
    Real denom = 4.0f * (fx*fx + fy*fy);

    int idx = y * x_max + x;
    cuComplex& val = d_fft_data[idx];
    Real scale = 1.0f / denom;

    val.x *= scale;
    val.y *= scale;
})
cuFunc(phaseUnwrapping, 
       (Real* d_wrapped_phase), 
       (d_wrapped_phase),
{
    // Temporary buffers (assumed pre-allocated or managed externally)
    cudaIdx()
    extern __shared__ char shared_mem[];
    Real* d_gx = (Real*)shared_mem;                        // gradient x
    Real* d_gy = (Real*)(d_gx + cuda_row * cuda_column);           // gradient y
    Real* d_b  = (Real*)(d_gy + cuda_row * cuda_column);           // divergence (RHS of Poisson)


    Real right = (x + 1 < cuda_row) ? d_wrapped_phase[index + 1] : d_wrapped_phase[index];
    Real down  = (y + 1 < cuda_column) ? d_wrapped_phase[index + cuda_row] : d_wrapped_phase[index];

    // Forward differences
    Real dx = right - d_wrapped_phase[index];
    Real dy = down  - d_wrapped_phase[index];

    // Remove 2π discontinuities
    dx += round((M_PI - dx) / (2.0 * M_PI)) * 2.0 * M_PI;
    dy += round((M_PI - dy) / (2.0 * M_PI)) * 2.0 * M_PI;

    d_gx[index] = dx;
    d_gy[index] = dy;

    __syncthreads();
    // === Step 2: Compute divergence b = ∂²φ/∂x² + ∂²φ/∂y² ≈ div(grad φ) ===
    Real lapx = 0, lapy = 0;
    if (x > 0 && x < cuda_row - 1) {
        Real left_val = d_gx[index - 1];
        Real right_val = d_gx[index + 1];
        lapx = 0.5f * (right_val - left_val);  // central diff of gx
    } else {
        lapx = (x == 0) ? (d_gx[index+1] - d_gx[index]) : (d_gx[index] - d_gx[index-1]);
    }
    if (y > 0 && y < cuda_column - 1) {
        Real up_val   = d_gy[index - cuda_row];
        Real down_val = d_gy[index + cuda_row];
        lapy = 0.5f * (down_val - up_val);
    } else {
        lapy = (y == 0) ? (d_gy[index+cuda_row] - d_gy[index]) : (d_gy[index] - d_gy[index-cuda_row]);
    }
    d_b[index] = lapx + lapy;  // this is the "residue density" or source term
})


