#include "format.hpp"

// Runtime-tunable parameters for the object/probe update kernels and calcPartial.
// Absorbs the former #defines (ALPHA, BETA, SIGMA, DELTA) plus the per-call scalars,
// so kernel signatures stay short and new knobs need no signature changes.
struct UpdateParams {
  Real alpha = 0.3;        // object-update coefficient   (was ALPHA)
  Real beta  = 0.5;        // probe-update coefficient    (was BETA)
  Real sigma = 1e-5;       // intensity floor             (was SIGMA)
  Real delta = 1e-3;       // calcPartial regularizer     (was DELTA)
  Real mod2maxProbe = 1;
  Real mod2maxObj   = 1;
  Real objectStepsize = 1;
  Real probeStepsize  = 1;
  Real norm = 1;
};

// Scan-window geometry for multiplyProbe/getWindow/updateWindow/addWindow.
struct WindowParams {
  int shiftx = 0;
  int shifty = 0;
  int objrow = 0;
  int objcol = 0;
  Real norm = 1;
};

void applySupport(Real* image, Real* support);
void multiplyProbe(complexFormat* object, complexFormat* probe, complexFormat* U, WindowParams w, complexFormat *window = 0);
void getWindow(complexFormat* object, WindowParams w, complexFormat *window);
void windowMultiply(complexFormat* object, WindowParams w, complexFormat* pupil, complexFormat* esw, complexFormat* window);
// Fused getWindow+multiply+Fresnel phase for the non-shift path (see ptycho.cu).
void windowMultiplyFresnel(complexFormat* object, WindowParams w, complexFormat* pupil, complexFormat* esw, complexFormat* window, Real phaseFactor);
void updateWindow(complexFormat* object, WindowParams w, complexFormat *window, bool isFrequency = false);
void addWindow(complexFormat* object, WindowParams w, complexFormat *window);
void addWindow(Real* object, WindowParams w, Real *window);
void updateObject(complexFormat* object, complexFormat* probe, complexFormat* U, UpdateParams p);
void updateObjectStep(complexFormat* object, complexFormat* probe, complexFormat* U, UpdateParams p);
void updateObjectAndProbe(complexFormat* object, complexFormat* probe, complexFormat* U, UpdateParams p);
void updateObjectAndProbeStep(complexFormat* object, complexFormat* probe, complexFormat* probeStep, complexFormat* U, UpdateParams p);
void updateObjectStepAndProbeStep(complexFormat* object, complexFormat* probe, complexFormat* probeStep, complexFormat* U, UpdateParams p);
void random(complexFormat* object, void *state);
void randommul(complexFormat* object, void *state, Real phase);
void pupilFunc(complexFormat* object, Real pupilsize);
void pupilFuncSS(complexFormat* object, Real pupilsize, int period);
void multiplyx(complexFormat* object, complexFormat* out);
void multiplyy(complexFormat* object, complexFormat* out);
void calcPartial(Real* out, complexFormat* object, complexFormat* Fn, Real* pattern, Real* beamstop, UpdateParams p);
void applySupport(Real* image, Real* support);
