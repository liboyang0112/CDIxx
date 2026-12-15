#include "format.hpp"
#include <cstddef>
void FISTA(Real* b, Real* output, Real lambda, int niter, void (applyC)(Real*,Real*));
void FISTA(complexFormat* b, complexFormat* output, Real lambda, int niter, void (applyC)(complexFormat*,complexFormat*));
void FISTA_step(complexFormat* b, complexFormat* output, Real lambda, void (applyC)(complexFormat*, complexFormat*), size_t sz = 0);
void FISTA_1D_step(complexFormat* b, complexFormat* output, Real lambda, size_t sz = 0);
void FISTA_1D_step(Real* b, Real* output, Real lambda, size_t sz = 0);
void FISTA_1D_step_norm(complexFormat* b, Real lambda, int nmodes, int nlambda);
void L2_step(complexFormat* b, complexFormat* output, Real lambda, void (applyC)(complexFormat*, complexFormat*), size_t sz = 0);
void partialx (Real* b, Real* p);
void partialy (Real* b, Real* p);
void diffMax (Real* p, Real* q);
void calcLpq (Real* out, Real* p, Real* q);
void partialx (complexFormat* b, complexFormat* p);
void partialy (complexFormat* b, complexFormat* p);
void diffMax (complexFormat* p, complexFormat* q);
void diffMax1D (complexFormat* p);
void diffMax1D (Real* p);
void calcLpq (complexFormat* out, complexFormat* p, complexFormat* q);
void calcLpq1D (complexFormat* out, complexFormat* p);
void calcLpq1D (Real* out, Real* p);
