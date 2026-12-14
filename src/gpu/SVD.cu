#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "cudaConfig.hpp"
#include "fmt/core.h"
#include <cusolverDn.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

// Enum for SVD status codes
typedef enum {
    SVD_SUCCESS = 0,
    SVD_ERROR_INVALID_ARGUMENT,
    SVD_ERROR_MEMORY_ALLOCATION,
    SVD_ERROR_CUSOLVER,
    SVD_ERROR_INVALID_HANDLE,
    SVD_ERROR_UNKNOWN
} SVDStatus;

// Struct to store SVD-related data (real)
typedef struct {
    int M;
    int N;
    float *d_U;
    float *d_V;   // actually VT
    float *d_S;
    float *work;
    int lwork;
    cusolverDnHandle_t handle;
} SVDContext;

// Struct for complex SVD (using float2 = complexFormat)
typedef struct {
    int M;
    int N;
    float2 *d_U;
    float2 *d_VT;
    float *d_S;
    float2 *work;
    float *rwork;
    int lwork;
    cusolverDnHandle_t handle;
} SVDComplexContext;

// Internal storage for contexts
#define MAX_CONTEXTS 1024
static SVDContext *context_map[MAX_CONTEXTS] = {NULL};
static SVDComplexContext *cplx_context_map[MAX_CONTEXTS] = {NULL};
static int next_handle = 0;
static int next_cplx_handle = 0;

// Global error state (can be replaced with thread-local storage for multi-threading)
static char last_error_message[256] = "";

// Helper function to set and log errors
void svd_set_error(const char *message) {
    strncpy(last_error_message, message, sizeof(last_error_message) - 1);
    last_error_message[sizeof(last_error_message) - 1] = '\0'; // Ensure null termination
    fmt::println(stderr, "Error: {}", message);
}

// Function to retrieve the last error message
const char* svd_get_last_error() {
    return last_error_message;
}

// Helper function to validate a handle
SVDContext* validate_handle(int handle) {
    if (handle < 0 || handle >= next_handle || !context_map[handle]) {
        svd_set_error("Invalid SVD handle");
        return NULL;
    }
    return context_map[handle];
}

// Initialize the SVD context and return a handle
int svd_init(int M, int N) {
    // Validate dimensions directly here
    if (M <= 0 || N <= 0) {
        svd_set_error("Invalid matrix dimensions");
        return -1;
    }

    if (next_handle >= MAX_CONTEXTS) {
        svd_set_error("Maximum number of SVD contexts reached");
        return -1;
    }

    // Allocate a new context
    SVDContext *ctx = (SVDContext*)malloc(sizeof(SVDContext));
    if (!ctx) {
        svd_set_error("Failed to allocate SVDContext");
        return -1;
    }
    ctx->M = M;
    ctx->N = N;

    // Create cuSOLVER handle
    if (cusolverDnCreate(&ctx->handle) != CUSOLVER_STATUS_SUCCESS) {
        free(ctx);
        svd_set_error("Failed to create cuSOLVER handle");
        return -1;
    }

    // Allocate device memory for U, V, and S
    if (cudaMalloc((void**)&ctx->d_U, M * M * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&ctx->d_V, N * N * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&ctx->d_S, N * sizeof(float)) != cudaSuccess) {
        if (ctx->d_U) cudaFree(ctx->d_U);
        if (ctx->d_V) cudaFree(ctx->d_V);
        if (ctx->d_S) cudaFree(ctx->d_S);
        cusolverDnDestroy(ctx->handle);
        free(ctx);
        svd_set_error("Failed to allocate device memory");
        return -1;
    }

    // Query workspace size
    if (cusolverDnSgesvd_bufferSize(ctx->handle, M, N, &ctx->lwork) != CUSOLVER_STATUS_SUCCESS) {
        cusolverDnDestroy(ctx->handle);
        cudaFree(ctx->d_U);
        cudaFree(ctx->d_V);
        cudaFree(ctx->d_S);
        free(ctx);
        svd_set_error("Failed to query workspace size");
        return -1;
    }

    if (cudaMalloc((void**)&ctx->work, ctx->lwork * sizeof(float)) != cudaSuccess) {
        cusolverDnDestroy(ctx->handle);
        cudaFree(ctx->d_U);
        cudaFree(ctx->d_V);
        cudaFree(ctx->d_S);
        free(ctx);
        svd_set_error("Failed to allocate workspace memory");
        return -1;
    }

    // Store the context and return its handle
    int handle = next_handle++;
    context_map[handle] = ctx;
    return handle;
}

// Perform SVD on the input matrix A (already on device)
int svd_execute(int handle, const float *d_A_input) {
    SVDContext *ctx = validate_handle(handle);
    if (!ctx) {
        return SVD_ERROR_INVALID_HANDLE;
    }

    if (!d_A_input) {
        svd_set_error("Invalid input matrix");
        return SVD_ERROR_INVALID_ARGUMENT;
    }

    // Perform SVD
    int info = 0;
    cusolverStatus_t status = cusolverDnSgesvd(ctx->handle, 'A', 'A', ctx->M, ctx->N, 
                                               (float*)d_A_input, ctx->M, // Use the input d_A directly
                                               ctx->d_S, ctx->d_U, ctx->M, ctx->d_V, ctx->N,
                                               ctx->work, ctx->lwork, NULL, &info);

    if (status != CUSOLVER_STATUS_SUCCESS) {
        svd_set_error("cuSOLVER SVD computation failed");
        return SVD_ERROR_CUSOLVER;
    }

    if (info != 0) {
        char msg[128];
        snprintf(msg, sizeof(msg), "SVD failed with info = %d", info);
        svd_set_error(msg);
        return SVD_ERROR_CUSOLVER;
    }

    return SVD_SUCCESS;
}

// Free all allocated resources for the given handle
int svd_destroy(int handle) {
    SVDContext *ctx = validate_handle(handle);
    if (!ctx) {
        return SVD_ERROR_INVALID_HANDLE;
    }

    // Free device memory
    cudaFree(ctx->d_U);
    cudaFree(ctx->d_V);
    cudaFree(ctx->d_S);
    cudaFree(ctx->work);

    // Destroy cuSOLVER handle
    cusolverDnDestroy(ctx->handle);

    // Free the context itself
    free(ctx);

    // Remove the context from the map
    context_map[handle] = NULL;

    return SVD_SUCCESS;
}

// Get the device pointer for singular values (d_S)
float* svd_get_singular_values(int handle) {
    SVDContext *ctx = validate_handle(handle);
    if (!ctx) {
        return NULL;
    }
    return ctx->d_S;
}

// Get the device pointer for U matrix (d_U)
float* svd_get_U_matrix(int handle) {
    SVDContext *ctx = validate_handle(handle);
    if (!ctx) {
        return NULL;
    }
    return ctx->d_U;
}

// Get the device pointer for V matrix (d_V)
float* svd_get_V_matrix(int handle) {
    SVDContext *ctx = validate_handle(handle);
    if (!ctx) {
        return NULL;
    }
    return ctx->d_V;
}

// Complex SVD API
static SVDComplexContext* validate_cplx_handle(int handle) {
    if (handle < 0 || handle >= next_cplx_handle || !cplx_context_map[handle]) {
        svd_set_error("Invalid complex SVD handle");
        return NULL;
    }
    return cplx_context_map[handle];
}

int svdc_init(int M, int N) {
    if (M <= 0 || N <= 0) { svd_set_error("Invalid matrix dimensions"); return -1; }
    if (next_cplx_handle >= MAX_CONTEXTS) { svd_set_error("Max complex SVD contexts"); return -1; }

    SVDComplexContext *ctx = (SVDComplexContext*)malloc(sizeof(SVDComplexContext));
    if (!ctx) { svd_set_error("Failed to allocate SVDComplexContext"); return -1; }
    ctx->M = M; ctx->N = N;

    if (cusolverDnCreate(&ctx->handle) != CUSOLVER_STATUS_SUCCESS) { free(ctx); svd_set_error("Failed to create cuSOLVER handle"); return -1; }

    int minMN = (M < N) ? M : N;
    // Allocate S, VT, and economy U (min(M,N) columns only)
    if (cudaMalloc((void**)&ctx->d_U, M*minMN*sizeof(float2)) != cudaSuccess ||
        cudaMalloc((void**)&ctx->d_VT, N*N*sizeof(float2)) != cudaSuccess ||
        cudaMalloc((void**)&ctx->d_S, minMN*sizeof(float)) != cudaSuccess) {
        if(ctx->d_U) cudaFree(ctx->d_U); if(ctx->d_VT) cudaFree(ctx->d_VT); if(ctx->d_S) cudaFree(ctx->d_S);
        cusolverDnDestroy(ctx->handle); free(ctx); svd_set_error("Failed to allocate complex SVD memory"); return -1;
    }

    if (cusolverDnCgesvd_bufferSize(ctx->handle, M, N, &ctx->lwork) != CUSOLVER_STATUS_SUCCESS) {
        cusolverDnDestroy(ctx->handle); cudaFree(ctx->d_U); cudaFree(ctx->d_VT); cudaFree(ctx->d_S); free(ctx);
        svd_set_error("Failed to query complex workspace size"); return -1;
    }

    if (cudaMalloc((void**)&ctx->work, ctx->lwork*sizeof(float2)) != cudaSuccess ||
        cudaMalloc((void**)&ctx->rwork, (minMN-1)*sizeof(float)) != cudaSuccess) {
        cusolverDnDestroy(ctx->handle); cudaFree(ctx->d_U); cudaFree(ctx->d_VT); cudaFree(ctx->d_S); if(ctx->work) cudaFree(ctx->work); if(ctx->rwork) cudaFree(ctx->rwork); free(ctx);
        svd_set_error("Failed to allocate complex workspace"); return -1;
    }

    int handle = next_cplx_handle++;
    cplx_context_map[handle] = ctx;
    return handle;
}

int svdc_execute(int handle, const float2 *d_A_input) {
    SVDComplexContext *ctx = validate_cplx_handle(handle);
    if (!ctx) return SVD_ERROR_INVALID_HANDLE;
    if (!d_A_input) { svd_set_error("Invalid input matrix"); return SVD_ERROR_INVALID_ARGUMENT; }

    int info = 0;
    // jobu='S': only min(M,N) columns of U (economy), avoids M*M allocation
    cusolverStatus_t status = cusolverDnCgesvd(ctx->handle, 'S', 'A', ctx->M, ctx->N,
                                                (cuComplex*)d_A_input, ctx->M,
                                                ctx->d_S, (cuComplex*)ctx->d_U, ctx->M, (cuComplex*)ctx->d_VT, ctx->N,
                                                (cuComplex*)ctx->work, ctx->lwork, ctx->rwork, &info);
    if (status != CUSOLVER_STATUS_SUCCESS) { svd_set_error("cuSOLVER complex SVD failed"); return SVD_ERROR_CUSOLVER; }
    if (info != 0) { char msg[128]; snprintf(msg,sizeof(msg),"Complex SVD info=%d",info); svd_set_error(msg); return SVD_ERROR_CUSOLVER; }
    return SVD_SUCCESS;
}

int svdc_destroy(int handle) {
    SVDComplexContext *ctx = validate_cplx_handle(handle);
    if (!ctx) return SVD_ERROR_INVALID_HANDLE;
    cudaFree(ctx->d_U);
    cudaFree(ctx->d_VT); cudaFree(ctx->d_S); cudaFree(ctx->work); cudaFree(ctx->rwork);
    cusolverDnDestroy(ctx->handle); free(ctx); cplx_context_map[handle] = NULL;
    return SVD_SUCCESS;
}

float* svdc_get_singular_values(int handle) {
    SVDComplexContext *ctx = validate_cplx_handle(handle);
    return ctx ? ctx->d_S : NULL;
}

float2* svdc_get_U_matrix(int handle) {
    SVDComplexContext *ctx = validate_cplx_handle(handle);
    return ctx ? ctx->d_U : NULL;
}

float2* svdc_get_VT_matrix(int handle) {
    SVDComplexContext *ctx = validate_cplx_handle(handle);
    return ctx ? ctx->d_VT : NULL;
}

// Reconstruct: d_recon(M x N) = U_scaled(M x K) * VT(K x N), all column-major complex
// U_scaled columns are pre-multiplied by sigma. ncomp = number of components to use.
int svdc_reconstruct(int handle, float2 *d_U_scaled, float2 *d_VT, float2 *d_recon, int M, int N, int ncomp) {
    (void)handle;
    cublasHandle_t blas_handle;
    if (cublasCreate(&blas_handle) != CUBLAS_STATUS_SUCCESS) return -1;
    
    // C = alpha * A * B + beta * C
    float2 alpha = {1.0f, 0.0f}, beta = {0.0f, 0.0f};
    // cublasCgemm: C(M,N) = A(M,K) * B(K,N), column-major
    // A = U_scaled: M x ncomp, lda=M (column-major, contiguous columns)
    // B = VT: we need rows 0..ncomp-1 of an N x N col-major matrix
    //   VT[k,j] is at d_VT[j*N+k], so B(k,j) has leading dim N
    cublasStatus_t status = cublasCgemm(blas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                         M, N, ncomp,
                                         &alpha,
                                         d_U_scaled, M,   // A: M x ncomp, lda=M
                                         d_VT, N,        // B: ncomp x N extracted from N x N VT, ldb=N
                                         &beta,
                                         d_recon, M);    // C: M x N, ldc=M
    
    cublasDestroy(blas_handle);
    return status == CUBLAS_STATUS_SUCCESS ? 0 : -1;
}

// Example usage: A composed of column vectors (images as columns)
void example_usage() {
    // Define matrix A with images as column vectors (column-major)
    const int M = 5;   // pixels per image
    const int N = 3;   // number of images/wavelengths
    
    float A[M * N] = {
        1.0, 2.0, 3.0, 4.0, 5.0,     // col 0: image 1
        6.0, 7.0, 8.0, 9.0, 10.0,    // col 1: image 2
        11.0, 12.0, 13.0, 14.0, 15.0 // col 2: image 3
    };

    // Allocate device memory for A (already column-major)
    float *d_A;
    if (cudaMalloc((void**)&d_A, M * N * sizeof(float)) != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device memory for A\n");
        return;
    }
    if (cudaMemcpy(d_A, A, M * N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "Failed to copy A to device\n");
        cudaFree(d_A);
        return;
    }

    // Initialize SVD context and get handle
    int handle = svd_init(M, N);
    if (handle == -1) {
        fprintf(stderr, "Failed to initialize SVD context: %s\n", svd_get_last_error());
        cudaFree(d_A);
        return;
    }

    // Perform SVD
    int status = svd_execute(handle, d_A);
    if (status != SVD_SUCCESS) {
        fprintf(stderr, "SVD execution failed: %s\n", svd_get_last_error());
    } else {
        // Retrieve device pointers for d_S, d_U, d_V
        float *d_S = svd_get_singular_values(handle);
        float *d_U = svd_get_U_matrix(handle);
        float *d_V = svd_get_V_matrix(handle);

        if (!d_S || !d_U || !d_V) {
            fprintf(stderr, "Failed to retrieve SVD results: %s\n", svd_get_last_error());
        } else {
            // Copy singular values back to host
            float singular[N];
            if (cudaMemcpy(singular, d_S, N * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
                printf("Singular values:\n");
                for (int i = 0; i < N; i++) {
                    printf("%f\n", singular[i]);
                }
            } else {
                fprintf(stderr, "Failed to copy singular values to host\n");
            }

            // Copy U matrix (M×M) and print (column-major per LAPACK convention)
            float U_host[M * M];
            if (cudaMemcpy(U_host, d_U, M * M * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
                printf("\nU matrix (%dx%d, column-major):\n", M, M);
                for (int j = 0; j < M; j++) {
                    for (int i = 0; i < M; i++) {
                        printf("%8.4f ", U_host[j * M + i]);
                    }
                    printf("\n");
                }
            }

            // Copy VT matrix (N×N) and print (cuSOLVER returns V^T, column-major)
            float V_host[N * N];
            if (cudaMemcpy(V_host, d_V, N * N * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
                printf("\nVT matrix (%dx%d, column-major; this is V^T):\n", N, N);
                for (int j = 0; j < N; j++) {
                    for (int i = 0; i < N; i++) {
                        printf("%8.4f ", V_host[j * N + i]);
                    }
                    printf("\n");
                }
            }

            // Verify: A ≈ U * Σ * V^T  (cuSOLVER returns VT, not V)
            // Both U and VT are column-major per LAPACK convention
            printf("\nReconstruction check (U*S*VT vs A):\n");
            float recon[M][N];
            for (int i = 0; i < M; i++) {
                for (int j = 0; j < N; j++) {
                    float sum = 0;
                    for (int k = 0; k < N; k++) {
                        // U(i,k) col-major: U_host[k*M + i]
                        // VT(k,j) col-major: V_host[j*N + k]  (what we call "V" is actually VT)
                        sum += U_host[k * M + i] * singular[k] * V_host[j * N + k];
                    }
                    recon[i][j] = sum;
                }
            }
            for (int i = 0; i < M; i++) {
                for (int j = 0; j < N; j++) {
                    printf("%8.4f ", recon[i][j]);
                }
                printf("   | original: ");
                for (int j = 0; j < N; j++) {
                    printf("%8.4f ", A[j * M + i]);  // column-major: A(col*j + row*i)
                }
                printf("\n");
            }
        }
    }

    // Clean up
    cudaFree(d_A);
    svd_destroy(handle);
}

// Complex SVD validation example: images as column vectors, compare with numpy
void example_complex_usage() {
    const int M = 5;   // pixels per image
    const int N = 3;   // number of images/wavelengths
    
    // Complex matrix A (column-major): each column is one "image"
    // col0: [1+2i, 3+4i, 5+6i, 7+8i, 9+10i]
    // col1: [11+12i, 13+14i, 15+16i, 17+18i, 19+20i]  
    // col2: [21+22i, 23+24i, 25+26i, 27+28i, 29+30i]
    float2 h_A[M * N];
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < M; i++) {
            int idx = j * M + i;
            h_A[idx].x = (float)(1 + 2 * idx);       // real part
            h_A[idx].y = (float)(2 + 2 * idx);       // imag part
        }
    }
    
    printf("Input complex matrix A (%dx%d, column-major):\n", M, N);
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < M; i++) {
            printf("%8.2f%+8.2fi ", h_A[j*M+i].x, h_A[j*M+i].y);
        }
        printf("\n");
    }
    
    // Allocate device memory
    float2 *d_A;
    cudaMalloc((void**)&d_A, M * N * sizeof(float2));
    cudaMemcpy(d_A, h_A, M * N * sizeof(float2), cudaMemcpyHostToDevice);
    
    // Initialize complex SVD
    int handle = svdc_init(M, N);
    if (handle < 0) {
        fprintf(stderr, "Complex SVD init failed: %s\n", svd_get_last_error());
        cudaFree(d_A);
        return;
    }
    
    // Execute
    int status = svdc_execute(handle, d_A);
    if (status != SVD_SUCCESS) {
        fprintf(stderr, "Complex SVD execute failed: %s\n", svd_get_last_error());
        svdc_destroy(handle);
        cudaFree(d_A);
        return;
    }
    
    // Get results
    float *d_S = svdc_get_singular_values(handle);
    float2 *d_U = svdc_get_U_matrix(handle);  // economy: M x min(M,N)
    float2 *d_VT = svdc_get_VT_matrix(handle); // N x N
    
    int minMN = (M < N) ? M : N;
    
    // Copy singular values
    std::vector<float> h_S(minMN);
    cudaMemcpy(h_S.data(), d_S, minMN * sizeof(float), cudaMemcpyDeviceToHost);
    printf("\nSingular values:\n");
    for (int i = 0; i < minMN; i++) printf("  sigma[%d] = %.6f\n", i, h_S[i]);
    
    // Copy economy U (M x minMN, column-major)
    float2 *h_U = new float2[M * minMN];
    cudaMemcpy(h_U, d_U, M * minMN * sizeof(float2), cudaMemcpyDeviceToHost);
    printf("\nU matrix (%dx%d economy, column-major):\n", M, minMN);
    for (int j = 0; j < minMN; j++) {
        for (int i = 0; i < M; i++) {
            printf("%8.4f%+8.4fi ", h_U[j*M+i].x, h_U[j*M+i].y);
        }
        printf("\n");
    }
    
    // Copy VT (N x N, column-major)
    float2 *h_VT = new float2[N * N];
    cudaMemcpy(h_VT, d_VT, N * N * sizeof(float2), cudaMemcpyDeviceToHost);
    printf("\nVT matrix (%dx%d, column-major):\n", N, N);
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < N; i++) {
            printf("%8.4f%+8.4fi ", h_VT[j*N+i].x, h_VT[j*N+i].y);
        }
        printf("\n");
    }
    
    // Reconstruction check: A ≈ U * S * VT (economy)
    // U(i,k) col-major = h_U[k*M + i], S(k) = h_S[k], VT(k,j) col-major = h_VT[j*N + k]
    printf("\nReconstruction check (U*S*VT vs A):\n");
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float re = 0, im = 0;
            for (int k = 0; k < minMN; k++) {
                float ur = h_U[k*M+i].x, ui = h_U[k*M+i].y;
                float vr = h_VT[j*N+k].x, vi = h_VT[j*N+k].y;
                re += h_S[k] * (ur*vr - ui*vi);
                im += h_S[k] * (ur*vi + ui*vr);
            }
            printf("(%8.4f%+8.4fi)", re, im);
        }
        printf("   | orig: ");
        for (int j = 0; j < N; j++) {
            printf("(%8.4f%+8.4fi)", h_A[j*M+i].x, h_A[j*M+i].y);
        }
        printf("\n");
    }
    
    delete[] h_U;
    delete[] h_VT;
    svdc_destroy(handle);
    cudaFree(d_A);
}

// Tall matrix test: M >> N, like the multi_ptycho case (e.g. 100x3)
void example_complex_tall() {
    const int M = 100;  // pixels per image (tall)
    const int N = 3;    // number of wavelengths
    
    printf("=== Complex SVD Tall Matrix (%dx%d, M>>N) ===\n", M, N);
    
    // Build column-major complex matrix: each column is a "wavelength image"
    float2 *h_A = new float2[M * N];
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < M; i++) {
            int idx = j * M + i;
            h_A[idx].x = sin(0.1f * idx);
            h_A[idx].y = cos(0.1f * idx);
        }
    }
    
    float2 *d_A;
    cudaMalloc((void**)&d_A, M * N * sizeof(float2));
    cudaMemcpy(d_A, h_A, M * N * sizeof(float2), cudaMemcpyHostToDevice);
    
    int handle = svdc_init(M, N);
    if (handle < 0) {
        fprintf(stderr, "Init failed: %s\n", svd_get_last_error());
        delete[] h_A; cudaFree(d_A); return;
    }
    
    int status = svdc_execute(handle, d_A);
    if (status != SVD_SUCCESS) {
        fprintf(stderr, "Execute failed: %s\n", svd_get_last_error());
        svdc_destroy(handle); delete[] h_A; cudaFree(d_A); return;
    }
    
    float *d_S = svdc_get_singular_values(handle);
    float2 *d_U = svdc_get_U_matrix(handle);
    float2 *d_VT = svdc_get_VT_matrix(handle);
    
    int minMN = N; // M > N so minMN = N
    
    // Copy and print singular values
    float h_S[N];
    cudaMemcpy(h_S, d_S, N * sizeof(float), cudaMemcpyDeviceToHost);
    printf("Singular values:\n");
    for (int i = 0; i < N; i++) printf("  sigma[%d] = %.6f\n", i, h_S[i]);
    
    // Copy economy U (M x N) and check first few entries
    float2 *h_U = new float2[M * minMN];
    cudaMemcpy(h_U, d_U, M * minMN * sizeof(float2), cudaMemcpyDeviceToHost);
    printf("\nU first 5 rows of col 0:\n");
    for (int i = 0; i < 5; i++) printf("  [%d] %+.6f%+.6fi\n", i, h_U[i].x, h_U[i].y);
    
    // Copy VT and print
    float2 *h_VT = new float2[N * N];
    cudaMemcpy(h_VT, d_VT, N * N * sizeof(float2), cudaMemcpyDeviceToHost);
    printf("\nVT (%dx%d):\n", N, N);
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < N; i++) printf("%+.6f%+.6fi ", h_VT[j*N+i].x, h_VT[j*N+i].y);
        printf("\n");
    }
    
    // Reconstruction check on first 5 pixels
    printf("\nReconstruction (first 5 pixels):\n");
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < N; j++) {
            float re = 0, im = 0;
            for (int k = 0; k < minMN; k++) {
                float ur = h_U[k*M+i].x, ui = h_U[k*M+i].y;
                float vr = h_VT[j*N+k].x, vi = h_VT[j*N+k].y;
                re += h_S[k] * (ur*vr - ui*vi);
                im += h_S[k] * (ur*vi + ui*vr);
            }
            printf("(%+.4f%+.4fi)", re, im);
        }
        printf(" | orig:");
        for (int j = 0; j < N; j++) {
            int idx = j*M+i;
            printf("(%+.4f%+.4fi)", h_A[idx].x, h_A[idx].y);
        }
        printf("\n");
    }
    
    delete[] h_U; delete[] h_VT; delete[] h_A;
    svdc_destroy(handle); cudaFree(d_A);
}
