// Face mode packs x and z planes contiguously. Each thread writes only its
// own faces. The host transposes midpoint averaging before folding the halo.
#if FACE_DENSITY
#define Z_PLANE (Nx * Nz)
#else
#define Z_PLANE 0
#endif

/*
 * ==============================================================================================
 * ACOUSTIC WAVE EQUATION KERNELS
 * - Forward Modeling (Time-Domain Finite Difference)
 * - Adjoint-State Gradient Calculation (FWI)
 * - Second-Order Adjoint Kernels (Hessian/Newton)
 * ==============================================================================================
 */

// ======================================================================
//  1. INITIALIZATION & UTILITY KERNELS
// ======================================================================

__kernel void MakeAllZero(__global float *p, __global float *vx, __global float *vz) {
    const int i = get_global_id(0);
    const int j = get_global_id(1);

    if (i >= Nz || j >= Nx) return;

    p[center]  = 0.0f;
    vx[center] = 0.0f;
    vz[center] = 0.0f;
}

__kernel void MakeGradZero(__global float *Gm, __global float *Grho,
                           __global float *Gm_p, __global float *Grho_p) {
    const int i = get_global_id(0);
    const int j = get_global_id(1);

    if (i >= Nz || j >= Nx) return;

    Gm[center]     = 0.0f;
    Grho[center]   = 0.0f;
    Gm_p[center]   = 0.0f;
    Grho_p[center] = 0.0f;
#if FACE_DENSITY
    Grho[Z_PLANE + center] = 0.0f;
    Grho_p[Z_PLANE + center] = 0.0f;
#endif
}

__kernel void MakeGradZero_SO(__global float *G_SO, __global float *Grho_SO) {
    const int i = get_global_id(0);
    const int j = get_global_id(1);

    if (i >= Nz || j >= Nx) return;

    G_SO[center]    = 0.0f;
    Grho_SO[center] = 0.0f;
#if FACE_DENSITY
    Grho_SO[Z_PLANE + center] = 0.0f;
#endif
}

// ======================================================================
//  2. SOURCE INJECTION & RECORDING (COMBINED GEOMETRY)
// ======================================================================

// Source injection and sampling are separate launches: a receiver may
// coincide with a source without racing another work-item's read.
__kernel void injSrc(__global float *p, __global const float *kappa,
                     int source_index, float source_value) {
    p[source_index] += source_dt * kappa[source_index] * source_value;
}

__kernel void record_pressure(__global const float *p, __global float *data,
                              __global const int *indices, int sample) {
    int r = get_global_id(0);
    data[sample * Nr + r] = p[indices[r]];
}

// indices contains unique grid nodes; the host sums co-located traces.
__kernel void scatter_pressure(__global float *p, __global const float *res,
                               __global const int *indices) {
    int r = get_global_id(0);
    p[indices[r]] += res[r];
}

__kernel void Grad_Source(__global const float *ap, __global const float *kappa,
                          __global float *gradient, int index, float value) {
    gradient[index] -= source_dt * kappa[index] * kappa[index] * ap[index] * value;
}

__kernel void Inject_Mu_Source(__global float *mu, __global const float *g,
                               __global const float *kappa, int index, float value) {
    mu[index] -= source_dt * kappa[index] * kappa[index] * g[index] * value;
}

#if sdo == 2
#define GX(f) ((c1*((f)[center]-(f)[left])+c2*((f)[right]-(f)[left2]))/dx)
#define GZ(f) ((c1*((f)[center]-(f)[above])+c2*((f)[below]-(f)[above2]))/dz)
#define DX(f) ((c1*((f)[right]-(f)[center])+c2*((f)[right2]-(f)[left]))/dx)
#define DZ(f) ((c1*((f)[below]-(f)[center])+c2*((f)[below2]-(f)[above]))/dz)
#else
#define GX(f) ((c1*((f)[center]-(f)[left])+c2*((f)[right]-(f)[left2])+c3*((f)[right2]-(f)[left3])+c4*((f)[right3]-(f)[left4]))/dx)
#define GZ(f) ((c1*((f)[center]-(f)[above])+c2*((f)[below]-(f)[above2])+c3*((f)[below2]-(f)[above3])+c4*((f)[below3]-(f)[above4]))/dz)
#define DX(f) ((c1*((f)[right]-(f)[center])+c2*((f)[right2]-(f)[left])+c3*((f)[right3]-(f)[left2])+c4*((f)[right4]-(f)[left3]))/dx)
#define DZ(f) ((c1*((f)[below]-(f)[center])+c2*((f)[below2]-(f)[above])+c3*((f)[below3]-(f)[above2])+c4*((f)[below4]-(f)[above3]))/dz)
#endif

// Exact tangent of the two physical-parameter updates. No residual or
// gradient-norm conversion enters these Jacobian-vector products.
__kernel void tangent_velocity(
    __global float *dvx, __global float *dvz, __global const float *dp,
    __global const float *p, __global const float *invrho,
    __global const float *drho, __global const float *dxpml,
    __global const float *dzpml) {
    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;
    if (i >= Nz-sdo || j >= Nx-sdo) return;
    float density_term = dt * invrho[center] * invrho[center] * drho[center];
    float density_term_z = dt * invrho[Z_PLANE + center] * invrho[Z_PLANE + center]
                           * drho[Z_PLANE + center];
    dvx[center] = exp(-dt*dxpml[center])*dvx[center]
                  - dt*invrho[center]*GX(dp) + density_term*GX(p);
    dvz[center] = exp(-dt*dzpml[center])*dvz[center]
                  - dt*invrho[Z_PLANE + center]*GZ(dp) + density_term_z*GZ(p);
}

__kernel void tangent_pressure(
    __global float *dp, __global const float *dvx, __global const float *dvz,
    __global const float *vx, __global const float *vz,
    __global const float *kappa, __global const float *dkappa,
    __global const float *dxpml, __global const float *dzpml) {
    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;
    if (i >= Nz-sdo || j >= Nx-sdo) return;
    dp[center] = exp(-dt*(dxpml[center]+dzpml[center]))*dp[center]
        - dt*kappa[center]*(DX(dvx)+DZ(dvz))
        - dt*dkappa[center]*(DX(vx)+DZ(vz));
}

// ======================================================================
//  3. FORWARD WAVEFIELD UPDATES
// ======================================================================

__kernel void update_velx(int coeff, __global float *vx, __global float *p,
                          __global float *invrho_b,
                          __global float *dxpml, __global float *dzpml) {

    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;

    if (i >= Nz - sdo || j >= Nx - sdo) return;

    float dpdx;

    #if sdo == 2
        dpdx = (c1*(p[center]-p[left]) + c2*(p[right]-p[left2])) / dx;
    #else
        dpdx = (c1*(p[center]-p[left]) + c2*(p[right]-p[left2]) +
                c3*(p[right2]-p[left3]) + c4*(p[right3]-p[left4])) / dx;
    #endif

    // Update Vx with PML damping
    float damp = exp(-dt * dxpml[center]);
    vx[center] = damp * vx[center] - (float)coeff * dt * invrho_b[center] * dpdx;
}

__kernel void update_velz(int coeff, __global float *vz, __global float *p,
                          __global float *invrho_b,
                          __global float *dxpml, __global float *dzpml) {

    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;

    if (i >= Nz - sdo || j >= Nx - sdo) return;

    float dpdz;

    #if sdo == 2
        dpdz = (c1*(p[center]-p[above]) + c2*(p[below]-p[above2])) / dz;
    #else
        dpdz = (c1*(p[center]-p[above]) + c2*(p[below]-p[above2]) +
                c3*(p[below2]-p[above3]) + c4*(p[below3]-p[above4])) / dz;
    #endif

    // Update Vz with PML damping
    float damp = exp(-dt * dzpml[center]);
    vz[center] = damp * vz[center] - (float)coeff * dt * invrho_b[Z_PLANE + center] * dpdz;
}

__kernel void update_pressure(int coeff, __global float *p,
                              __global float *vx, __global float *vz,
                              __global float *kappa_b,
                              __global float *dxpml, __global float *dzpml) {

    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;

    if (i >= Nz - sdo || j >= Nx - sdo) return;

    float dvxdx, dvzdz;

    #if sdo == 2
        dvxdx = (c1*(vx[right]-vx[center]) + c2*(vx[right2]-vx[left])) / dx;
        dvzdz = (c1*(vz[below]-vz[center]) + c2*(vz[below2]-vz[above])) / dz;
    #else
        dvxdx = (c1*(vx[right]-vx[center]) + c2*(vx[right2]-vx[left]) +
                 c3*(vx[right3]-vx[left2]) + c4*(vx[right4]-vx[left3])) / dx;
        dvzdz = (c1*(vz[below]-vz[center]) + c2*(vz[below2]-vz[above]) +
                 c3*(vz[below3]-vz[above2]) + c4*(vz[below4]-vz[above3])) / dz;
    #endif

    // Update Pressure with PML damping
    // p_new = damp*p_old - dt * kappa * divergence(v)
    float damp = exp(-dt * (dxpml[center] + dzpml[center]));
    p[center] = damp * p[center] - (float)coeff * dt * kappa_b[center] * (dvxdx + dvzdz);
}

// ======================================================================
//  4A. EXACT DISCRETE ADJOINT OF PRESSURE SUBSTEP
//      Forward pressure substep:
//      p^{n+1} = S_p p^n - dt * K * (D_x v_x^{n+1} + D_z v_z^{n+1})
//
//      Reverse step:
//      qvx = lambda_vx^{n+1} - dt * D_x^T (K lambda_p^{n+1})
//      qvz = lambda_vz^{n+1} - dt * D_z^T (K lambda_p^{n+1})
//      ap_tmp = S_p * lambda_p^{n+1}
// ======================================================================
__kernel void Adjoint_from_pressure_step(
    __global float *Ap_next,
    __global float *Avx_next,
    __global float *Avz_next,
    __global float *Ap_tmp,
    __global float *Qvx,
    __global float *Qvz,
    __global float *kappa_b,
    __global float *dxpml,
    __global float *dzpml)
{
    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;

    if (i >= Nz - sdo || j >= Nx - sdo) return;

    float r_center = kappa_b[center] * Ap_next[center];

    float DxT_r, DzT_r;

    #if sdo == 2
        DxT_r = (c1 * (kappa_b[left]  * Ap_next[left]  - r_center) +
                 c2 * (kappa_b[left2] * Ap_next[left2] - kappa_b[right] * Ap_next[right])) / dx;

        DzT_r = (c1 * (kappa_b[above]  * Ap_next[above]  - r_center) +
                 c2 * (kappa_b[above2] * Ap_next[above2] - kappa_b[below] * Ap_next[below])) / dz;
    #else
        DxT_r = (c1 * (kappa_b[left]  * Ap_next[left]  - r_center) +
                 c2 * (kappa_b[left2] * Ap_next[left2] - kappa_b[right]  * Ap_next[right]) +
                 c3 * (kappa_b[left3] * Ap_next[left3] - kappa_b[right2] * Ap_next[right2]) +
                 c4 * (kappa_b[left4] * Ap_next[left4] - kappa_b[right3] * Ap_next[right3])) / dx;

        DzT_r = (c1 * (kappa_b[above]  * Ap_next[above]  - r_center) +
                 c2 * (kappa_b[above2] * Ap_next[above2] - kappa_b[below]  * Ap_next[below]) +
                 c3 * (kappa_b[above3] * Ap_next[above3] - kappa_b[below2] * Ap_next[below2]) +
                 c4 * (kappa_b[above4] * Ap_next[above4] - kappa_b[below3] * Ap_next[below3])) / dz;
    #endif

    float damp_p = exp(-dt * (dxpml[center] + dzpml[center]));

    Ap_tmp[center] = damp_p * Ap_next[center];
    Qvx[center] = Avx_next[center] - dt * DxT_r;
    Qvz[center] = Avz_next[center] - dt * DzT_r;
}


// ======================================================================
//  4B. EXACT DISCRETE ADJOINT OF VELOCITY SUBSTEP
//      Forward velocity substeps:
//      v_x^{n+1} = S_x v_x^n - dt * R * G_x p^n
//      v_z^{n+1} = S_z v_z^n - dt * R * G_z p^n
//
//      Reverse step:
//      ap_prev = ap_tmp - dt * G_x^T (R qvx) - dt * G_z^T (R qvz)
//      avx_prev = S_x * qvx
//      avz_prev = S_z * qvz
// ======================================================================
__kernel void Adjoint_from_velocity_step(
    __global float *Ap_prev,
    __global float *Avx_prev,
    __global float *Avz_prev,
    __global float *Ap_tmp,
    __global float *Qvx,
    __global float *Qvz,
    __global float *invrho_b,
    __global float *dxpml,
    __global float *dzpml)
{
    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;

    if (i >= Nz - sdo || j >= Nx - sdo) return;

    float qx_center = invrho_b[center] * Qvx[center];
    float qz_center = invrho_b[Z_PLANE + center] * Qvz[center];

    float GxT_qx, GzT_qz;

    #if sdo == 2
        GxT_qx = (c1 * (qx_center - invrho_b[right] * Qvx[right]) +
                  c2 * (invrho_b[left] * Qvx[left] - invrho_b[right2] * Qvx[right2])) / dx;

        GzT_qz = (c1 * (qz_center - invrho_b[Z_PLANE + below] * Qvz[below]) +
                  c2 * (invrho_b[Z_PLANE + above] * Qvz[above] - invrho_b[Z_PLANE + below2] * Qvz[below2])) / dz;
    #else
        GxT_qx = (c1 * (qx_center - invrho_b[right]  * Qvx[right]) +
                  c2 * (invrho_b[left]  * Qvx[left]  - invrho_b[right2] * Qvx[right2]) +
                  c3 * (invrho_b[left2] * Qvx[left2] - invrho_b[right3] * Qvx[right3]) +
                  c4 * (invrho_b[left3] * Qvx[left3] - invrho_b[right4] * Qvx[right4])) / dx;

        GzT_qz = (c1 * (qz_center - invrho_b[Z_PLANE + below]  * Qvz[below]) +
                  c2 * (invrho_b[Z_PLANE + above]  * Qvz[above]  - invrho_b[Z_PLANE + below2] * Qvz[below2]) +
                  c3 * (invrho_b[Z_PLANE + above2] * Qvz[above2] - invrho_b[Z_PLANE + below3] * Qvz[below3]) +
                  c4 * (invrho_b[Z_PLANE + above3] * Qvz[above3] - invrho_b[Z_PLANE + below4] * Qvz[below4])) / dz;
    #endif

    float damp_x = exp(-dt * dxpml[center]);
    float damp_z = exp(-dt * dzpml[center]);

    Ap_prev[center] = Ap_tmp[center] - dt * (GxT_qx + GzT_qz);
    Avx_prev[center] = damp_x * Qvx[center];
    Avz_prev[center] = damp_z * Qvz[center];
}


// --- Gradient Accumulation (Correlation), STATE-ADJOINT convention ---
//
// Both kernels are called AFTER the transpose step (see __kernel_gradient_replay):
//   Grad_M   : after the residual injection, pairs lambda_p^t with div(v^t)
//              (shift-equivalent to the exact sum over lambda_p^{t+1} div(v^{t+1})
//              because v^0 = 0).
//   Grad_Rho : pairs the undamped intermediate qv with grad(p + source kick).
//              qv includes the same-step pressure use of the updated velocity.
//              Using Sv*qv would incorrectly damp sensitivities in the padding.

__kernel void Grad_M(__global float *vx, __global float *vz,
                     __global float *Ap, __global float *p,
                     __global float *kappa_b,
                     __global float *Gm, __global float *Gm_p) {

    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;

    if (i >= Nz - sdo || j >= Nx - sdo) return;

    float dvxdx, dvzdz;

    #if sdo == 2
        dvxdx = (c1*(vx[right]-vx[center]) + c2*(vx[right2]-vx[left])) / dx;
        dvzdz = (c1*(vz[below]-vz[center]) + c2*(vz[below2]-vz[above])) / dz;
    #else
        dvxdx = (c1*(vx[right]-vx[center]) + c2*(vx[right2]-vx[left]) +
                 c3*(vx[right3]-vx[left2]) + c4*(vx[right4]-vx[left3])) / dx;
        dvzdz = (c1*(vz[below]-vz[center]) + c2*(vz[below2]-vz[above]) +
                 c3*(vz[below3]-vz[above2]) + c4*(vz[below4]-vz[above3])) / dz;
    #endif

    // Compressibility m = 1/kappa. Pressure update: p += -dt*kappa*div(v),
    // d/dm = +dt*kappa^2*div(v)   (since dkappa/dm = -kappa^2)
    Gm[center] += dt * (Ap[center] * (dvxdx + dvzdz)
                        * kappa_b[center] * kappa_b[center]);

    // Preconditioner (if energy_balancing=True)
    Gm_p[center] += dt * (p[center] * p[center]);
}

__kernel void Grad_Rho(__global float *p,
                       __global float *Avx, __global float *Avz,
                       __global float *invrho_b,
                       __global float *Grho, __global float *Grho_p) {

    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;

    if (i >= Nz - sdo || j >= Nx - sdo) return;

    float dpdx, dpdz;

    #if sdo == 2
        dpdx = (c1*(p[center]-p[left]) + c2*(p[right]-p[left2])) / dx;
        dpdz = (c1*(p[center]-p[above]) + c2*(p[below]-p[above2])) / dz;
    #else
        dpdx = (c1*(p[center]-p[left]) + c2*(p[right]-p[left2]) +
                c3*(p[right2]-p[left3]) + c4*(p[right3]-p[left4])) / dx;
        dpdz = (c1*(p[center]-p[above]) + c2*(p[below]-p[above2]) +
                c3*(p[below2]-p[above3]) + c4*(p[below3]-p[above4])) / dz;
    #endif

    // Density. Velocity update: v^{t+1} += -dt*(1/rho)*grad(p^t),
    // d/drho = +dt*(1/rho^2)*grad(p^t), paired with lambda_v^{t+1}
#if FACE_DENSITY
    float bx = invrho_b[center], bz = invrho_b[Z_PLANE + center];
    Grho[center] += dt * Avx[center] * dpdx * bx * bx;
    Grho[Z_PLANE + center] += dt * Avz[center] * dpdz * bz * bz;
    Grho_p[center] += dt * dpdx * dpdx;
    Grho_p[Z_PLANE + center] += dt * dpdz * dpdz;
#else
    Grho[center] += dt * ((Avx[center] * dpdx + Avz[center] * dpdz)
                          * invrho_b[center] * invrho_b[center]);

    // Preconditioner (if energy_balancing=True)
    Grho_p[center] += dt * (dpdx*dpdx + dpdz*dpdz);
#endif
}

// ======================================================================
//  5. SECOND ORDER KERNELS (META-ADJOINT / HESSIAN)
// ======================================================================

// 1. Inject Mu Source (adjoint of the lambda chain, STATE-ADJOINT convention)
//
//    Gm_i = sum_t dt*kappa_i^2 * lambda_p_i^t * (div v^t)_i   and  Phi = 0.5*||Gm||^2,
//    so  dPhi/dlambda_p^t = g * dt * kappa^2 * div(v^t).
//    mu is propagated FORWARD by the forward kernels ((A^T)^T = A) and receives
//    this source AFTER each A step:  mu^t = A mu^{t-1} + q_t.
__kernel void Inject_Meta_Sources_Mu(__global float *mu_p,
                                     __global float *vx, __global float *vz,
                                     __global float *g_m, __global float *kappa_b) {

    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;

    if (i >= Nz - sdo || j >= Nx - sdo) return;

    float div_v;
    #if sdo == 2
        div_v = (c1*(vx[right]-vx[center]) + c2*(vx[right2]-vx[left])) / dx +
                (c1*(vz[below]-vz[center]) + c2*(vz[below2]-vz[above])) / dz;
    #else
        div_v = (c1*(vx[right]-vx[center]) + c2*(vx[right2]-vx[left]) +
                 c3*(vx[right3]-vx[left2]) + c4*(vx[right4]-vx[left3])) / dx +
                (c1*(vz[below]-vz[center]) + c2*(vz[below2]-vz[above]) +
                 c3*(vz[below3]-vz[above2]) + c4*(vz[below4]-vz[above3])) / dz;
    #endif

    mu_p[center] += dt * kappa_b[center] * kappa_b[center] * g_m[center] * div_v;
}

// Receiver curvature is applied to complete mu traces on the host, then
// scattered by scatter_pressure (supports filters and duplicate receivers).

// 2b. Inject Eta velocity source (geometry-independent)
//
//     From Gm_i = sum_t dt*kappa_i^2*lambda_p_i^t*(div v^t)_i:
//     dPhi/dv^t = dt * D^T( kappa^2 * g * lambda_p^t )   (vector field).
//     D^T is the same transpose stencil as in Adjoint_from_pressure_step.
__kernel void Inject_Eta_Velocity(__global float *eta_vx, __global float *eta_vz,
                                  __global float *ap,
                                  __global float *g_m, __global float *kappa_b) {

    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;

    if (i >= Nz - sdo || j >= Nx - sdo) return;

    #define RQ(idx) (kappa_b[idx] * kappa_b[idx] * g_m[idx] * ap[idx])

    float r_center = RQ(center);
    float DxT_r, DzT_r;

    #if sdo == 2
        DxT_r = (c1 * (RQ(left)  - r_center) +
                 c2 * (RQ(left2) - RQ(right))) / dx;
        DzT_r = (c1 * (RQ(above)  - r_center) +
                 c2 * (RQ(above2) - RQ(below))) / dz;
    #else
        DxT_r = (c1 * (RQ(left)  - r_center) +
                 c2 * (RQ(left2) - RQ(right)) +
                 c3 * (RQ(left3) - RQ(right2)) +
                 c4 * (RQ(left4) - RQ(right3))) / dx;
        DzT_r = (c1 * (RQ(above)  - r_center) +
                 c2 * (RQ(above2) - RQ(below)) +
                 c3 * (RQ(above3) - RQ(below2)) +
                 c4 * (RQ(above4) - RQ(below3))) / dz;
    #endif

    #undef RQ

    eta_vx[center] += dt * DxT_r;
    eta_vz[center] += dt * DzT_r;
}


// 3a. Second-Order Gradient, lambda-chain terms (exact discrete)
//
//     m-term  : the transpose step contains K(m):
//               grad_m Phi += dt * kappa^2 * lambda_p^{t+1} * div(w^t),
//               w^t = Sv*mu_v^t - dt*R*G*mu_p^t  (forward velocity update
//               applied to mu; computed by the caller into w_vx/w_vz).
//     rho-term: the transpose step contains R(rho):
//               grad_rho Phi += dt * (1/rho^2) * ( qv^t . grad(mu_p^t) ),
//               qv^t = the intermediate of Adjoint_from_pressure_step.
__kernel void Grad_SecondOrder_A(
    __global float *ap_next,                       // lambda_p^{t+1}
    __global float *w_vx, __global float *w_vz,    // w^t (see above)
    __global float *qvx, __global float *qvz,      // qv^t from lambda's A^T step
    __global float *mu_p,                          // mu_p^t
    __global float *G_SO, __global float *Grho_SO,
    __global float *kappa_b, __global float *invrho_b)
{
    const int i = get_global_id(0) + sdo;
    const int j = get_global_id(1) + sdo;

    if (i >= Nz - sdo || j >= Nx - sdo) return;

    float div_w, dmupdx, dmupdz;

    #if sdo == 2
        div_w = (c1*(w_vx[right]-w_vx[center]) + c2*(w_vx[right2]-w_vx[left])) / dx +
                (c1*(w_vz[below]-w_vz[center]) + c2*(w_vz[below2]-w_vz[above])) / dz;
        dmupdx = (c1*(mu_p[center]-mu_p[left]) + c2*(mu_p[right]-mu_p[left2])) / dx;
        dmupdz = (c1*(mu_p[center]-mu_p[above]) + c2*(mu_p[below]-mu_p[above2])) / dz;
    #else
        div_w = (c1*(w_vx[right]-w_vx[center]) + c2*(w_vx[right2]-w_vx[left]) +
                 c3*(w_vx[right3]-w_vx[left2]) + c4*(w_vx[right4]-w_vx[left3])) / dx +
                (c1*(w_vz[below]-w_vz[center]) + c2*(w_vz[below2]-w_vz[above]) +
                 c3*(w_vz[below3]-w_vz[above2]) + c4*(w_vz[below4]-w_vz[above3])) / dz;
        dmupdx = (c1*(mu_p[center]-mu_p[left]) + c2*(mu_p[right]-mu_p[left2]) +
                  c3*(mu_p[right2]-mu_p[left3]) + c4*(mu_p[right3]-mu_p[left4])) / dx;
        dmupdz = (c1*(mu_p[center]-mu_p[above]) + c2*(mu_p[below]-mu_p[above2]) +
                  c3*(mu_p[below2]-mu_p[above3]) + c4*(mu_p[below3]-mu_p[above4])) / dz;
    #endif

    G_SO[center]    += dt * kappa_b[center] * kappa_b[center]
                          * ap_next[center] * div_w;
#if FACE_DENSITY
    float bx = invrho_b[center], bz = invrho_b[Z_PLANE + center];
    Grho_SO[center] += dt * bx * bx * qvx[center] * dmupdx;
    Grho_SO[Z_PLANE + center] += dt * bz * bz * qvz[center] * dmupdz;
#else
    Grho_SO[center] += dt * invrho_b[center] * invrho_b[center]
                          * (qvx[center] * dmupdx + qvz[center] * dmupdz);
#endif
}

// 3b. Second-Order Gradient, forward-chain terms:
//     handled by re-using Grad_M and Grad_Rho with the eta fields in place of
//     lambda and G_SO/Grho_SO as accumulators (see __backward_second_order):
//       grad_m Phi   += dt * kappa^2   * eta_p^t * div(v^t)
//       grad_rho Phi += dt * (1/rho^2) * eta_v^t . grad(p^t)
//     (eta_v is paired right after eta's transpose step, before the velocity
//      injection -- same reasoning as Grad_Rho for lambda.)
