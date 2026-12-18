#include "cudaConfig.hpp"
#include "format.hpp"
enum mode {MOD2,MOD, REAL, IMAG, PHASE};
#include "cudaDefs_h.cu"
#include "cuComplex.h"
#include "memManager.hpp"
#include <curand_kernel.h>
struct cudaVars{
  int rcolor;
  Real beta_HIO;
  Real scale;
  Real threshold;
};
__constant__ cudaVars vars;
cudaVars* cudaVarLocal = 0;
void init_cuda_image(int rcolor, Real scale){
  const int sz = sizeof(cudaVars);
  if(!cudaVarLocal){
    gpuErrchk(cudaFree(0));
    myMalloc(cudaVars, cudaVarLocal, 1);
    cudaVarLocal->threshold = 0.5;
    cudaVarLocal->beta_HIO = 0.9;
    cudaVarLocal->scale = scale;
    cudaVarLocal->rcolor = rcolor;
  }else{
    if(rcolor!=0) cudaVarLocal->rcolor = rcolor;
    if(scale==scale) cudaVarLocal->scale = scale;
  }
  gpuErrchk(cudaMemcpyToSymbol(vars, cudaVarLocal, sz));
};
__forceinline__ __device__ void hsvToRGB(Real H, Real S, Real V, char* rgb){
    H*=6;
    char hi = floor(H);
    Real f = H - hi;
    unsigned char p = floor(V*(1-S)*255);
    unsigned char q = floor(V*(1-f*S)*255);
    unsigned char t = floor(V*(1-(1-f)*S)*255);
    unsigned char Vi = floor(V*255);
    switch(hi){
        case -1:
        case 0:
          rgb[0] = Vi;
          rgb[1] = t;
          rgb[2] = p;
          break;
        case 1:
          rgb[0] = q;
          rgb[1] = Vi;
          rgb[2] = p;
          break;
        case 2:
          rgb[0] = p;
          rgb[1] = Vi;
          rgb[2] = t;
          break;
        case 3:
          rgb[0] = p;
          rgb[1] = q;
          rgb[2] = Vi;
          break;
        case 4:
          rgb[0] = t;
          rgb[1] = p;
          rgb[2] = Vi;
          break;
        case 5:
        case 6:
          rgb[0] = Vi;
          rgb[1] = p;
          rgb[2] = q;
          break;
        default:
          rgb[0] = rgb[1] = rgb[2] = -1;
    }
};
__forceinline__ __device__ Real cugetVal(mode m, cuComplex &data, Real decay, bool islog){
  Real target = 0;
  switch(m){
    case IMAG: target = data.y*decay; break;
    case MOD: target = cuCabsf(data)*decay; break;
    case MOD2: target = (data.x*data.x+data.y*data.y)*decay; break;
    case PHASE: target = atan2(data.y,data.x)/2/M_PI+0.5; break;
    case REAL:{
      target = data.x*decay;
      if(islog){
        if(target!=0){
          Real ab = fabs(target);
          Real logv = log2f(ab)/log2f(vars.rcolor)+1;
          if(logv < 0) target = 0;
          else target = target*logv/(2*ab);
        }
      }
      return (target+0.5)*vars.rcolor;
    }
    default: ;
  }
  if(target!=0){
    if(islog) target = log2f(target)/log2f(vars.rcolor)+1;
    target*=vars.rcolor;
  }
  return target;
}
__forceinline__ __device__ Real cugetVal(mode m, Real &data, Real decay, bool islog){
  Real ret = 0;
  if(m==REAL) {
    ret = data*decay; //-1~1
    if(islog){
      if(ret!=0){
        Real ab = fabs(ret);
        Real logv = log2f(ab)/log2f(vars.rcolor)+1;
        if(logv < 0) ret = 0;
        else ret = ret*logv/(2*ab);
      }
    }
    return (ret+0.5)*vars.rcolor;
  }
  if(m==MOD2) ret = data*data*decay;
  else if(m==MOD) ret = fabs(data)*decay;
  if(ret!=0){
    if(islog) ret = log2f(ret)/log2f(vars.rcolor)+1;
    ret*=vars.rcolor;
  }
  return ret;
}

cuFuncTemplate(process,(cuComplex* cudaData, pixeltype* cache, mode m, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0),(cudaData, cache, m, isFrequency, decay, islog, isFlip),{
  cudaIdx()
  int halfrow = cuda_row>>1;
  int halfcol = cuda_column>>1;
  int targetx = x;
  int targety = y;
  if(isFrequency) {
    targetx = x<halfrow?x+halfrow:(x-halfrow);
    targety = y<halfcol?y+halfcol:(y-halfcol);
  }
  if(isFlip){
    targetx = cuda_row-x-1;
  }
  Real target = cugetVal(m, ((T*)cudaData)[index],decay,islog);
  if(target < 0) target = 0;
  else if(target>=vars.rcolor) {
    target=vars.rcolor-1;
  }
  cache[targetx*cuda_column+targety] = floor(target);
})
void processFloat(Real* cudaData, pixeltype* cache, mode m, bool isFrequency, Real decay, bool islog, bool isFlip){
  processWrap<Real><<<numBlocks, threadsPerBlock>>>(addVar((cuComplex*)cudaData, cache, m, isFrequency, decay, islog, isFlip));
}
void processComplex(complexFormat* cudaData, pixeltype* cache, mode m, bool isFrequency, Real decay, bool islog, bool isFlip){
  processWrap<complexFormat><<<numBlocks, threadsPerBlock>>>(addVar((cuComplex*)cudaData, cache, m, isFrequency, decay, islog, isFlip));
}
// turbo colormap: quadratic fit per 32-step sector (same coefficients as the old host LUT);
// x is the 8-bit intensity (0-255)
__constant__ float d_turboFit[3][8][3] = {
  {{48.628736, 1.26493952, 0.0179480064}, {12.9012, 3.17599, -0.0432176},
   {550.736, -13.3905, 0.0850816}, {-377.035, 4.95565, -0.00546875},
   {-461.663, 6.91765, -0.0158418}, {-904.194, 12.7805, -0.0352175},
   {-397.815, 7.43316, -0.0210902}, {-513.745, 8.50106, -0.0235486}},
  {{18.3699, 2.98435, -0.00590619}, {25.5339, 2.60115, -0.000838337},
   {-65.9885, 5.48243, -0.023616}, {-90.9164, 5.82642, -0.024485},
   {-47.1592, 5.39126, -0.0237502}, {-65.915, 5.26759, -0.0222375},
   {1648.81, -12.6094, 0.0243797}, {1160.21, -8.10854, 0.014018}},
  {{59.4351, 7.57781, -0.0720408}, {29.4288, 9.18296, -0.0932682},
   {391.685, -2.3166, -0.0016649}, {770.071, -8.98098, 0.0266769},
   {606.475, -7.75046, 0.0270971}, {-638.138, 8.68843, -0.0270811},
   {1017.44, -8.76258, 0.0189386}, {625.18, -5.14916, 0.0106199}}
};
__forceinline__ __device__ void turbo8(Real x, col_rgb* out){
  int sec = (int)x / 32;
  char* col = (char*)out;
  for(int c = 0 ; c < 3; c++){
    int val = (int)(d_turboFit[c][sec][0] + d_turboFit[c][sec][1]*x + d_turboFit[c][sec][2]*x*x);
    if(val < 0) val = 0;
    else if(val > 255) val = 255;
    col[c] = val;
  }
}
// like process, but writes turbo-mapped col_rgb directly (one pass, no LUT init)
cuFuncTemplate(processColor,(cuComplex* cudaData, col_rgb* cache, mode m, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0),(cudaData, cache, m, isFrequency, decay, islog, isFlip),{
  cudaIdx()
  int halfrow = cuda_row>>1;
  int halfcol = cuda_column>>1;
  int targetx = x;
  int targety = y;
  if(isFrequency) {
    targetx = x<halfrow?x+halfrow:(x-halfrow);
    targety = y<halfcol?y+halfcol:(y-halfcol);
  }
  if(isFlip){
    targetx = cuda_row-x-1;
  }
  Real target = cugetVal(m, ((T*)cudaData)[index],decay,islog);
  if(target < 0) target = 0;
  else if(target>=vars.rcolor) {
    target=vars.rcolor-1;
  }
  turbo8((Real)((int)target >> 8), &(cache[targetx*cuda_column+targety]));
})
void processFloatColor(Real* cudaData, col_rgb* cache, mode m, bool isFrequency, Real decay, bool islog, bool isFlip){
  processColorWrap<Real><<<numBlocks, threadsPerBlock>>>(addVar((cuComplex*)cudaData, cache, m, isFrequency, decay, islog, isFlip));
}
void processComplexColor(complexFormat* cudaData, col_rgb* cache, mode m, bool isFrequency, Real decay, bool islog, bool isFlip){
  processColorWrap<complexFormat><<<numBlocks, threadsPerBlock>>>(addVar((cuComplex*)cudaData, cache, m, isFrequency, decay, islog, isFlip));
}

cuFunc(process_rgb,(cuComplex* cudaData, col_rgb* cache, bool isFrequency=0, Real decay = 1, bool islog = 0, bool isFlip = 0, bool fullSat = 0),(cudaData, cache, isFrequency, decay, islog, isFlip, fullSat),{
  cudaIdx()
  int halfrow = cuda_row>>1;
  int halfcol = cuda_column>>1;
  int targetx = x;
  int targety = y;
  if(isFrequency) {
    targetx = x<halfrow?x+halfrow:(x-halfrow);
    targety = y<halfcol?y+halfcol:(y-halfcol);
  }
  if(isFlip){
    targetx = cuda_row-x-1;
  }
  cuComplex data = (cudaData)[index];
  char* col = (char*)(&(cache[targetx*cuda_column+targety]));
  Real phase = atan2(data.y,data.x)/2/M_PI+0.5; //0-1
  if(phase < 0) phase += 1;
  if(phase == 1) phase = 0;
  // brightness (V): a 3-cycle triangle in [0.5,0.75] so colored pixels keep
  // a lower gray floor (V(1-S)) than a flat V=1 would give -> less washed out
  Real value = phase;
  value = 3*value + 0.5;
  value = fabs(value - round(value))/2 + 0.5;
  if(fullSat){
    // PUREHSV: saturation forced to 1 (|amp| := 1) -> phase-only color wheel
    hsvToRGB(phase, 1, value, col);
  }else{
    Real mod = cuCabsf(data)*decay;
    if(mod > 1) mod = 1;
    if(islog){
      if(mod!=0){
        Real ab = fabs(mod);
        Real logv = log2f(ab)/log2f(vars.rcolor)+1;
        if(logv < 0) mod = 0;
        else mod = mod*logv/(2*ab);
      }
    }
    // hue = phase, saturation = |amp|, value amplitude-blended (keeps colors rich)
    value = (1-mod) + mod*value;
    hsvToRGB(phase, mod, value, col);
  }
})
__forceinline__ __device__ void encode_float_to_rgb_interleaved(float x, col_rgb* out) {
    // Extract top 24 bits of IEEE 754 representation
    uint32_t bits = __float_as_uint(x);  // Raw 32-bit float bits
    bits = bits & 0xFFFFFF00u;           // Zero out lowest 8 bits (will be restored as zero)
    uint32_t top24 = bits >> 8;          // Shift down → now top 24 bits are in position [23:0]

    uint8_t r = 0, g = 0, b = 0;

    int bit_pos = 7;
    for (int global_bit = 0; global_bit < 24; ++global_bit) {
        int channel = global_bit % 3;           // 0=R, 1=G, 2=B
        uint8_t bit = (top24 >> (23 - global_bit)) & 1;

        if (channel == 0) {
            r |= (bit << bit_pos);
        } else if (channel == 1) {
            g |= (bit << bit_pos);
        } else {
            b |= (bit << bit_pos);
            bit_pos -= 1;
        }
    }

    out->r = r;
    out->g = g;
    out->b = b;
}
cuFunc(process_24bit,
       (cuComplex* cudaData, col_rgb* cache, bool isFrequency = 0, bool isFlip = 0),
       (cudaData, cache, isFrequency, isFlip),
{
    cudaIdx();  // Defines x,y,index from blockIdx/threadIdx

    int halfrow = cuda_row >> 1;
    int halfcol = cuda_column >> 1;
    int targetx = x;
    int targety = y;

    // Handle frequency domain shift if needed
    if (isFrequency) {
        targetx = (x < halfrow) ? x + halfrow : x - halfrow;
        targety = (y < halfcol) ? y + halfcol : y - halfcol;
    }

    // Handle flip
    if (isFlip) {
        targetx = cuda_row - x - 1;
    }

    // Get input float
    float val = ((float*)cudaData)[index];

    // Encode to RGB using interleaved top 24 bits
    col_rgb* pixel = &cache[targetx * cuda_column + targety];
    encode_float_to_rgb_interleaved(val, pixel);
})
void setThreshold(Real val){
  gpuErrchk(cudaMemcpyToSymbol(vars, &val, sizeof(Real), offsetof(cudaVars, threshold)));
}
cuFunc(ccdRecord, (uint16_t* data, Real* wave, int noiseLevel, void* state, Real exposure),
    (data,wave,noiseLevel,state,exposure),{
    cuda1Idx()
    int dataint = curand_poisson(&((curandStatePhilox4_32_10*)state)[index], noiseLevel + vars.rcolor*wave[index]*exposure);
    if(dataint >= vars.rcolor) dataint = vars.rcolor-1;
    data[index] = dataint-noiseLevel;
    });
cuFunc(ccdRecord,(uint16_t* data, complexFormat* wave, int noiseLevel, void* state, Real exposure),
    (data,wave,noiseLevel,state,exposure),{
    cuda1Idx()
    cuComplex tmp = wave[index];
    int dataint = curand_poisson(&((curandStatePhilox4_32_10*)state)[index], noiseLevel + vars.rcolor*(tmp.x*tmp.x+tmp.y*tmp.y)*exposure);
    if(dataint >= vars.rcolor) dataint = vars.rcolor-1;
    data[index] = dataint-noiseLevel;
    });
cuFunc(ccdRecord, (Real* data, Real* wave, int noiseLevel, void* state, Real exposure, int rcolor),
    (data,wave,noiseLevel,state,exposure, rcolor),{
    cuda1Idx()
    if(rcolor == 0) rcolor = vars.rcolor;
    int dataint = curand_poisson((curandStatePhilox4_32_10*)state + index, noiseLevel + rcolor*wave[index]*exposure);
    if(dataint >= rcolor) dataint = rcolor-1;
    data[index] = Real(dataint-noiseLevel)/rcolor;
    });
cuFunc(ccdRecord,(Real* data, complexFormat* wave, int noiseLevel, void* state, Real exposure),
    (data,wave,noiseLevel,state,exposure),{
    cuda1Idx()
    cuComplex tmp = wave[index];
    int dataint = curand_poisson(&((curandStatePhilox4_32_10*)state)[index], noiseLevel + vars.rcolor*(tmp.x*tmp.x+tmp.y*tmp.y)*exposure);
    if(dataint >= vars.rcolor) dataint = vars.rcolor-1;
    data[index] = Real(dataint-noiseLevel)/vars.rcolor;
    });
cuFunc(ccdRecord,(complexFormat* data, complexFormat* wave, int noiseLevel, void* state, Real exposure),
    (data,wave,noiseLevel,state,exposure),{
    cuda1Idx()
    cuComplex tmp = wave[index];
    int dataint = curand_poisson(&((curandStatePhilox4_32_10*)state)[index], noiseLevel + vars.rcolor*(tmp.x*tmp.x+tmp.y*tmp.y)*exposure);
    if(dataint >= vars.rcolor) dataint = vars.rcolor-1;
    data[index].x = Real(dataint-noiseLevel)/vars.rcolor;
    data[index].y = 0;
    });
cuFunc(applyPoissonNoise,(Real* wave, Real noiseLevel, void* state, Real scale),
    (wave,noiseLevel,state,scale),{
    cuda1Idx()
    if(scale==0) scale = vars.scale;
    wave[index]+=scale*(curand_poisson(&((curandStatePhilox4_32_10*)state)[index], noiseLevel)-noiseLevel)/vars.rcolor;
    })
cuFunc(applyPoissonNoise_WO,(Real* wave, Real noiseLevel, void* state, Real scale),
    (wave,noiseLevel,state,scale),{
    cuda1Idx()
    if(scale==0) scale = vars.scale;
    wave[index]=scale*(int(wave[index]*vars.rcolor/scale) + curand_poisson(&((curandStatePhilox4_32_10*)state)[index], noiseLevel)-noiseLevel)/vars.rcolor;
    })

cuFunc(bitMap,(Real* store, complexFormat* amp, Real threshold),(store,amp, threshold),{
    cuda1Idx()
    if(threshold == 0) threshold = vars.threshold;
    cuComplex tmp = amp[index];
    store[index] = tmp.x*tmp.x+tmp.y*tmp.y > threshold*threshold;
    })

cuFunc(bitMap,(Real* store, Real* amp, Real threshold),(store,amp, threshold),{
    cuda1Idx()
    if(threshold == 0) threshold = vars.threshold;
    store[index] = amp[index] > threshold;
    })

cuFunc(applyModAccurate,(complexFormat* source, Real* source_mod2, Real* target, Real *bs, Real bsnorm),
    (source, source_mod2, target, bs, bsnorm),
{
    cuda1Idx();

    // Load data early
    cuComplex sourcedata = source[index];
    Real mod2 = fmaxf(0.0f, target[index]);
    Real rx = sourcedata.x;
    Real ry = sourcedata.y;
    if (bsnorm != 1.0f) {
        rx *= bsnorm;
        ry *= bsnorm;
    }

    // Early return if blocked by bs flag (common case?)
    if (bs && bs[index] > 0.5f) {
        if (bsnorm != 1.0f) {
            source[index] = make_cuComplex(rx, ry);
        }
        return;
    }
    Real srcmod2 = source_mod2[index];
    if (srcmod2 == 0.0f) {
        source[index] = make_cuComplex(0, 0.0f);
        return;
    }
    Real maximum = vars.scale * 0.95f;
    if (mod2 >= maximum) {
        if(srcmod2 >= mod2){
          source[index] = make_cuComplex(rx, ry);
          return;
        }
    }
    Real scale = sqrtf(mod2 / srcmod2); // Clamp val to avoid NaN
    source[index] = make_cuComplex(scale * rx, scale * ry);
})

cuFunc(applyModAccurate,(complexFormat* source, Real* target, Real *bs, Real bsnorm),
    (source, target, bs, bsnorm),
{
    cuda1Idx();

    // Load data early
    cuComplex sourcedata = source[index];
    Real mod2 = fmaxf(0.0f, target[index]);
    Real rx = sourcedata.x;
    Real ry = sourcedata.y;
    if (bsnorm != 1.0f) {
        rx *= bsnorm;
        ry *= bsnorm;
    }

    // Early return if blocked by bs flag (common case?)
    if (bs && bs[index] > 0.5f) {
        if (bsnorm != 1.0f) {
            source[index] = make_cuComplex(rx, ry);
        }
        return;
    }
    Real srcmod2 = rx*rx + ry*ry;
    if (srcmod2 == 0.0f) {
        return;
    }
    Real maximum = vars.scale * 0.95f;
    if (mod2 >= maximum) {
        if(srcmod2 >= mod2){
          source[index] = make_cuComplex(rx, ry);
          return;
        }
    }
    Real scale = sqrtf(mod2 / srcmod2); // Clamp val to avoid NaN
    source[index] = make_cuComplex(scale * rx, scale * ry);
})

cuFunc(applyMod,(complexFormat* source, Real* source_mod2, Real* target, Real *bs, int noiseLevel, Real bsnorm),
    (source, source_mod2, target, bs, noiseLevel, bsnorm),
{
    cuda1Idx();

    // Load data early
    cuComplex sourcedata = source[index];
    Real mod2 = fmaxf(0.0f, target[index]);

    // Early return if blocked by bs flag (common case?)
    if (bs && bs[index] > 0.5f) {
        // Only write back scaled value if bsnorm was applied
        if (bsnorm != 1.0f) {
            sourcedata.x *= bsnorm;
            sourcedata.y *= bsnorm;
            source[index] = sourcedata;
        }
        return;
    }
    Real rx = sourcedata.x;
    Real ry = sourcedata.y;
    if (bsnorm != 1.0f) {
        rx *= bsnorm;
        ry *= bsnorm;
    }
    Real srcmod2 = source_mod2[index];
    Real maximum = vars.scale * 0.95f;
    if (mod2 >= maximum) {
        mod2 = fmaxf(mod2, srcmod2);
    }
    //Real tolerance = (1.0f + sqrtf((Real)noiseLevel)) * vars.scale / vars.rcolor;
    Real tolerance = sqrtf(noiseLevel+mod2*vars.rcolor/vars.scale) * vars.scale / vars.rcolor;
    Real diff = mod2 - srcmod2;
    Real val = mod2;
    if (diff > tolerance) {
        val -= tolerance;
    } else if (diff < -tolerance) {
        val += tolerance;
    }
    if (srcmod2 == 0.0f) {
        return;
    }
    Real scale = sqrtf(fmaxf(val, 0.0f) / srcmod2); // Clamp val to avoid NaN
    source[index] = make_cuComplex(scale * rx, scale * ry);
})

// fused residual: source = norm*(norm*source - correction); IFFT then yields esw_orig - norm*IFFT(C)
cuFunc(applyModSub,(complexFormat* source, Real* source_mod2, Real* target, Real *bs, int noiseLevel, Real norm),
    (source, source_mod2, target, bs, noiseLevel, norm),
{
    cuda1Idx();
    cuComplex orig = source[index];
    Real px = orig.x*norm, py = orig.y*norm; // prescale
    Real mod2 = fmaxf(0.0f, target[index]);
    cuComplex res;
    if (bs && bs[index] > 0.5f) {
        res = make_cuComplex(0.0f, 0.0f);
    } else {
        Real srcmod2 = source_mod2[index];
        Real maximum = vars.scale * 0.95f;
        if (mod2 >= maximum) { mod2 = fmaxf(mod2, srcmod2); }
        Real tolerance = sqrtf(noiseLevel+mod2*vars.rcolor/vars.scale) * vars.scale / vars.rcolor;
        Real diff = mod2 - srcmod2;
        Real val = mod2;
        if (diff > tolerance) { val -= tolerance; }
        else if (diff < -tolerance) { val += tolerance; }
        if (srcmod2 == 0.0f) {
            res = make_cuComplex(0.0f, 0.0f);
        } else {
            Real scale = sqrtf(fmaxf(val, 0.0f) / srcmod2);
            res = make_cuComplex(px - scale*px, py - scale*py);
        }
    }
    source[index] = make_cuComplex(res.x*norm, res.y*norm); // postscale folded pre-IFFT
})

// fused residual: source = norm*(prescale*source - C), C = applyModAccurate law on prescale*source;
// IFFT then yields esw_orig - norm*IFFT(C); prescale = norm for raw Fn, 1 for already-prescaled input
cuFunc(applyModAccurateSub,(complexFormat* source, Real* target, Real *bs, Real norm, Real prescale),
    (source, target, bs, norm, prescale),
{
    cuda1Idx();
    cuComplex orig = source[index];
    Real px = orig.x*prescale, py = orig.y*prescale;
    Real mod2 = fmaxf(0.0f, target[index]);
    Real srcmod2 = px*px + py*py;
    cuComplex res;
    if (bs && bs[index] > 0.5f) {
        res = make_cuComplex(0.0f, 0.0f); // C = px
    } else if (srcmod2 == 0.0f) {
        res = make_cuComplex(px, py);     // C = 0
    } else {
        Real maximum = vars.scale * 0.95f;
        if (mod2 >= maximum && srcmod2 >= mod2) {
            res = make_cuComplex(0.0f, 0.0f); // C = px
        } else {
            Real scale = sqrtf(mod2 / srcmod2);
            res = make_cuComplex(px - scale*px, py - scale*py);
        }
    }
    source[index] = make_cuComplex(res.x*norm, res.y*norm);
})

cuFunc(applyMod,(complexFormat* source, Real* target, Real *bs, int noiseLevel, Real bsnorm),
    (source, target, bs, noiseLevel, bsnorm),
{
    cuda1Idx();

    // Load data early
    cuComplex sourcedata = source[index];
    Real mod2 = fmaxf(0.0f, target[index]);

    // Early return if blocked by bs flag (common case?)
    if (bs && bs[index] > 0.5f) {
        // Only write back scaled value if bsnorm was applied
        if (bsnorm != 1.0f) {
            sourcedata.x *= bsnorm;
            sourcedata.y *= bsnorm;
            source[index] = sourcedata;
        }
        return;
    }
    Real rx = sourcedata.x;
    Real ry = sourcedata.y;
    if (bsnorm != 1.0f) {
        rx *= bsnorm;
        ry *= bsnorm;
    }
    Real srcmod2 = rx*rx + ry*ry;
    Real maximum = vars.scale * 0.95f;
    if (mod2 >= maximum) {
        mod2 = fmaxf(mod2, srcmod2);
    }
    //Real tolerance = (1.0f + sqrtf((Real)noiseLevel)) * vars.scale / vars.rcolor;
    Real tolerance = sqrtf(noiseLevel+mod2*vars.rcolor/vars.scale) * vars.scale / vars.rcolor;
    Real diff = mod2 - srcmod2;
    Real val = mod2;
    if (diff > tolerance) {
        val -= tolerance;
    } else if (diff < -tolerance) {
        val += tolerance;
    }
    if (srcmod2 == 0.0f) {
        source[index] = make_cuComplex(val, 0.0f);
        return;
    }
    Real scale = sqrtf(fmaxf(val, 0.0f) / srcmod2); // Clamp val to avoid NaN
    source[index] = make_cuComplex(scale * rx, scale * ry);
})
cuFunc(applyRandomPhase,(complexFormat* wave, Real* beamstop, void* state),
    (wave, beamstop, state),{
    cuda1Idx()
    cuComplex tmp = wave[index];
    if(beamstop && beamstop[index]>vars.threshold) {
    tmp.x = tmp.y = 0;
    }
    else{
    Real mod = cuCabsf(wave[index]);
    Real randphase = (curand_uniform((curandStatePhilox4_32_10*)state+index)>0.5)*M_PI;
    Real c,s;
    sincosf(randphase, &s, &c);
    tmp.x = mod*c;
    tmp.y = mod*s;
    }
    wave[index] = tmp;
    })
cuFunc(takeMod2Diff,(complexFormat* a, Real* b, Real *output, Real *bs),(a,b,output,bs),{
    cuda1Idx()
    Real mod2 = sq(a[index].x)+sq(a[index].y);
    Real tmp = b[index]-mod2;
    if(bs&&bs[index]>0.5) tmp=0;
    else if(b[index]>vars.scale) tmp = vars.scale-mod2;
    output[index] = tmp;
    })

cuFunc(takeMod2Sum,(complexFormat* a, Real* b),(a,b),{
    cuda1Idx()
    Real tmp = b[index]+sq(a[index].x)+sq(a[index].y);
    if(tmp<0) tmp=0;
    b[index] = tmp;
    })
cuFunc(ApplyHIOSupport,
    (cuComplex *gkp1, cuComplex *gkprime, Real *spt),
    (gkp1,gkprime,spt),
{
  cuda1Idx();
  cuComplex &rhonp1 = (gkp1)[index];
  cuComplex &rhoprime = (gkprime)[index];
  bool insideS = spt[index] > vars.threshold;
  if(insideS){
    rhonp1.x = rhoprime.x;
    rhonp1.y = rhoprime.y;
  }else{
    rhonp1.x -= vars.beta_HIO*rhoprime.x;
    rhonp1.y -= vars.beta_HIO*rhoprime.y;
  }
})
cuFunc(ApplyFHIOSupport,
    (cuComplex *gkp1, cuComplex *gkprime, Real *spt),
    (gkp1,gkprime,spt),
{
  cuda1Idx();
  cuComplex &rhonp1 = (gkp1)[index];
  cuComplex &rhoprime = (gkprime)[index];
  bool insideS = spt[index] > vars.threshold;
  if(insideS){
    rhonp1.x += 1.9*(rhoprime.x-rhonp1.x);
    rhonp1.y += 1.9*(rhoprime.y-rhonp1.y);
  }else{
    rhonp1.x -= 1.2*rhoprime.x;
    rhonp1.y -= 1.2*rhoprime.y;
  }
})
cuFunc(ApplyRAARSupport,
    (cuComplex *gkp1, cuComplex *gkprime, Real *spt),
    (gkp1,gkprime,spt),
{
  cuda1Idx();
  cuComplex &rhonp1 = (gkp1)[index];
  cuComplex &rhoprime = (gkprime)[index];
  bool insideS = spt[index] > vars.threshold;
  if(insideS){
    rhonp1.x = rhoprime.x;
    rhonp1.y = rhoprime.y;
  }else{

    rhonp1.x = vars.beta_HIO*rhonp1.x+(1-2*vars.beta_HIO)*rhoprime.x;
    rhonp1.y = vars.beta_HIO*rhonp1.y+(1-2*vars.beta_HIO)*rhoprime.y;
    //    rhonp1.x = vars.beta_HIO*(rhonp1.x-rhoprime.x);
    //    rhonp1.y = vars.beta_HIO*(rhonp1.y-rhoprime.y);
  }
})
cuFunc(ApplyPOSERSupport,
    (cuComplex *gkp1, cuComplex *gkprime, Real *spt),
    (gkp1,gkprime,spt),
{
  cuda1Idx();
  cuComplex &rhonp1 = (gkp1)[index];
  cuComplex &rhoprime = (gkprime)[index];
  bool insideS = spt[index] > vars.threshold;
  if(insideS && rhoprime.x > 0){
    rhonp1.x = rhoprime.x;
    rhonp1.y = rhoprime.y;
  }else{
    rhonp1.x = 0;
    rhonp1.y = 0;
  }
})
cuFunc(ApplyERSupport,
    (cuComplex *gkp1, cuComplex *gkprime, Real *spt),
    (gkp1,gkprime,spt),
{
  cuda1Idx();
  cuComplex &rhonp1 = (gkp1)[index];
  cuComplex &rhoprime = (gkprime)[index];
  bool insideS = spt[index] > vars.threshold;
  if(insideS){
    rhonp1.x += 1.9*(rhoprime.x-rhonp1.x);
    rhonp1.y += 1.9*(rhoprime.y-rhonp1.y);
  }else{
    rhonp1.x = 0;
    rhonp1.y = 0;
  }
})
cuFunc(ApplyPOSHIOSupport,
    (cuComplex *gkp1, cuComplex *gkprime, Real *spt),
    (gkp1,gkprime,spt),
{
  cuda1Idx();
  cuComplex &rhonp1 = (gkp1)[index];
  cuComplex &rhoprime = (gkprime)[index];
  bool insideS = spt[index] > vars.threshold;
  if(rhoprime.x > 0 && insideS){
    rhonp1.x += 1.9*(rhoprime.x-rhonp1.x);
    //rhonp1.y = rhoprime.y;
  }else{
    rhonp1.x -= vars.beta_HIO*rhoprime.x;
  }
  rhonp1.y -= vars.beta_HIO*rhoprime.y;
})
cuFunc(ApplyPOS0HIOSupport,
    (cuComplex *gkp1, cuComplex *gkprime, Real *spt),
    (gkp1,gkprime,spt),
{
  cuda1Idx();
  cuComplex &rhonp1 = (gkp1)[index];
  cuComplex &rhoprime = (gkprime)[index];
  bool insideS = spt[index] > vars.threshold;
  if(rhoprime.x > 0 && insideS){
    rhonp1.x = rhoprime.x;
    //rhonp1.y = rhoprime.y;
  }else{
    rhonp1.x -= vars.beta_HIO*rhoprime.x;
  }
  rhonp1.y -= vars.beta_HIO*rhoprime.y;
})
cuFunc(overExposureZeroGrad,(complexFormat* deltab, complexFormat* b),(deltab, b),{
    cuda1Idx();
    if(b[index].x >= vars.scale*0.99 && deltab[index].x < 0) deltab[index].x = 0;
    deltab[index].y = 0;
    })

cuFunc(applySupportBarHalf,(complexFormat* img, Real* spt),(img,spt),{
    cudaIdx();
    int hr = cuda_row>>1;
    int hc = cuda_column>>1;
    if(x > hr) x -= hr;
    else x += hr;
    if(y > hc) y -= hc;
    else y += hc;
    if(spt[index] > vars.threshold || x + y > cuda_row)
    img[index].x = img[index].y = 0;
    })


cuFunc(applySupportBar_Flip,(complexFormat* img, Real* spt),(img,spt),{
    cuda1Idx();
    if(spt[index] > vars.threshold){
    img[index].x *= -0.3;
    img[index].y *= -0.3;
    }
    })

cuFunc(applySupport,(Real* image, Real* support),(image,support),{
  cuda1Idx();
  if(support[index] > vars.threshold) image[index] = 0;
})
cuFunc(applySupport,(complexFormat* img, Real* spt),(img,spt),{
    cuda1Idx();
    if(spt[index] < vars.threshold)
    img[index].x = img[index].y = 0;
    })
cuFunc(applyESWSupport,(complexFormat* ESW, complexFormat* ISW, complexFormat* ESWP),(ESW,ISW,ESWP),{
  cuda1Idx()
    auto tmp = ISW[index];
  auto tmp2 = ESWP[index];
  //auto sum = cuCaddf(tmp,ESWP[index]);
  //these are for amplitude modulation only
  Real prod = tmp.x*tmp2.x+tmp.y*tmp2.y;
  if(prod>0) prod=0;
  if(prod<-2) prod = -2;
  auto rmod2 = 1./(tmp.x*tmp.x+tmp.y*tmp.y);
  ESW[index].x = prod*tmp.x*rmod2;
  ESW[index].y = prod*tmp.y*rmod2;
  /*
     if(cuCabsf(tmp) > cuCabsf(sum)) {
     ESW[index] = ESWP[index];
     length[index] = 0;
     return;
     }
     Real factor = cuCabsf(tmp)/cuCabsf(sum);
     if(x<vars.rows/3||x>vars.rows*2/3||y<cuda_column||y>2*cuda_column/3) factor = 0;
     ESW[index].x = factor*sum.x-tmp.x;
     ESW[index].y = factor*sum.y-tmp.y;

     ESW[index].x -= vars.beta_HIO*(1-factor)*sum.x;
     ESW[index].y -= vars.beta_HIO*(1-factor)*sum.y;
     length[index] = 1;
   */
})
cuFunc(initESW,(complexFormat* ESW, Real* mod, complexFormat* amp),(ESW,mod,amp),{
  cuda1Idx()
    auto tmp = amp[index];
  if(cuCabsf(tmp)<=1e-10) {
    ESW[index] = tmp;
    return;
  }
  if(mod[index]<=0) {
    ESW[index].x = -tmp.x;
    ESW[index].y = -tmp.y;
    return;
  }
  Real factor = sqrtf(mod[index])/cuCabsf(tmp)-1;
  ESW[index].x = factor*tmp.x;
  ESW[index].y = factor*tmp.y;
})
cuFunc(applyESWMod,(complexFormat* ESW, Real* mod, complexFormat* amp),(ESW,mod,amp),{
  cuda1Idx()
    Real tolerance = 0;//1./vars.rcolor*vars.scale+1.5*sqrtf(noiseLevel)/vars.rcolor; // fluctuation caused by bit depth and noise
  auto tmp = amp[index];
  auto sum = cuCaddf(ESW[index],tmp);
  Real mod2 = mod[index];
  if(mod2<=0){
    ESW[index].x = -tmp.x;
    ESW[index].y = -tmp.y;
    return;
  }
  Real factor = 0;
  if(cuCabsf(sum)>1e-10){
    //factor = mod[index]/cuCabsf(sum);
    Real mod2s = sum.x*sum.x+sum.y*sum.y;
    if(mod2+tolerance < mod2s) factor = sqrtf((mod2+tolerance)/mod2s);
    else if(mod2-tolerance > mod2s) factor = sqrtf((mod2-tolerance)/mod2s);
    else factor=1;
  }
  //if(mod[index] >= 0.99) factor = max(0.99/cuCabsf(sum), 1.);
  //printf("factor=%f, mod=%f, sum=%f\n", factor, mod[index], cuCabsf(sum));
  ESW[index].x = factor*sum.x-tmp.x;
  ESW[index].y = factor*sum.y-tmp.y;
})

cuFunc(calcESW,(complexFormat* sample, complexFormat* ISW),(sample,ISW),{
  cuda1Idx()
    cuComplex tmp = sample[index];
  tmp.x = -tmp.x;  // Here we reverse the image, use tmp.x = tmp.x - 1 otherwise;
                   //Real ttmp = tmp.y;
                   //tmp.y=tmp.x;   // We are ignoring the factor (-i) each time we do fresnel propagation, which causes this transform in the ISW. ISW=iA ->  ESW=(O-1)A=(i-iO)ISW
                   //tmp.x=ttmp;
  sample[index]=cuCmulf(tmp,ISW[index]);
})

cuFunc(calcO,(complexFormat* ESW, complexFormat* ISW),(ESW,ISW),{
  cuda1Idx()
    if(cuCabsf(ISW[index])<1e-4) {
      ESW[index].x = 0;
      ESW[index].y = 0;
      return;
    }
  cuComplex tmp = cuCdivf(ESW[index],ISW[index]);
  /*
     Real ttmp = tmp.y;
     tmp.y=tmp.x;
     tmp.x=1-ttmp;
   */
  ESW[index].x=1+tmp.x;
  ESW[index].y=tmp.y;
})

cuFunc(applyAutoCorrelationMod,(complexFormat* source,complexFormat* target, Real *bs = 0),(source,target,bs),{
  cuda1Idx()
  Real targetdata = target[index].x;
  Real retval = targetdata;
  source[index].y = 0;
  Real maximum = vars.scale*0.99;
  Real sourcedata = source[index].x;
  Real tolerance = 0.5/vars.rcolor*vars.scale;
  Real diff = sourcedata-targetdata;
  if(bs && bs[index]>0.5) {
    if(targetdata<0) target[index].x = 0;
    return;
  }
  if(diff>tolerance){
    retval = targetdata+tolerance;
  }else if(diff < -tolerance ){
    retval = targetdata-tolerance;
  }else{
    retval = targetdata;
  }
  if(targetdata>=maximum) {
    retval = max(sourcedata,maximum);
  }
  source[index].x = retval;
})

cuFunc(assignVal, (uint16_t* src, Real* dst),
    (src, dst), {
    cuda1Idx();
    dst[index] = (Real)src[index] / 65535.0f;
})


