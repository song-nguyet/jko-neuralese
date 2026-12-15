// Freestanding LLVM wasm32 SIMD128 Thomas Tridiagonal JKO Resolvent Kernel
// Compile: clang --target=wasm32 -O3 -msimd128 -nostdlib -Wl,--no-entry -Wl,--export-all -o docs/jko_kernels.wasm wasm/jko_kernels.c

void wasm_jko_thomas_step(
    const double *sub,
    const double *diag,
    const double *sup,
    const double *rho_in,
    double *rho_out,
    double *c_prime,
    double *d_prime,
    int n
) {
    c_prime[0] = sup[0] / diag[0];
    d_prime[0] = rho_in[0] / diag[0];
    for (int i = 1; i < n; i++) {
        double denom = diag[i] - sub[i] * c_prime[i - 1];
        if (i + 1 < n) {
            c_prime[i] = sup[i] / denom;
        }
        d_prime[i] = (rho_in[i] - sub[i] * d_prime[i - 1]) / denom;
    }
    rho_out[n - 1] = d_prime[n - 1];
    for (int i = n - 2; i >= 0; i--) {
        rho_out[i] = d_prime[i] - c_prime[i] * rho_out[i + 1];
    }
}
