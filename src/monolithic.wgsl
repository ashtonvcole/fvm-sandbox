/*
Parameters to import
fixed in g0
variable in g1
wphi
wdphi
dt
t
num_step
 */

/*
for a in 1:num_step
for b in 1:num_stage
*/

const alpha = 1.0;
const c = 1.0; // Speed of soumd
const invc2 = 1 / (c * c); // Inverse square

// For now, split flux
// Alternatively, F * n

fn flux_x(U: vec3f) -> vec3f {
    // (u, rho / c ^ 2, 0)
    return vec3f(U.y, invc2 * U.x, 0.0);
}

fn flux_y(U: vec3f) -> vec3f {
    // (v, 0, rho / c ^ 2)
    return vec3f(U.z, 0.0, invc2 * U.x);
}

/**
 * Rusanov or Local Lax-Friedrichs flux solver for cell a.
 * @param fna The normal flux using the state ua, normal na.
 * @param fnb The normal flux using the state ub, normal na.
 * @param ua The state in cell a.
 * @param ub The state in cell b.
 * @param alpha The maximum-magnitude characteristic speed.
 * @returns An approximate flux of the Riemann solution.
 */
fn llf(fna: vec3f, fnb: vec3f, ua: vec3f, ub:vec3f, alpha: f32) -> vec3f {
    return 0.5 * (fna + fnb) - 0.5 * alpha * (ub - ua);
}






// MAIN FILE

struct Basis {
    phi_gpv: mat4x4f, // 4 point columns by 4 mode rows
    w_dphi_dx_gpv: mat4x4f, // 4 mode columns by 4 point rows
    w_dphi_dy_gpv: mat4x4f,
    phi_gps_n: mat2x4f, // 2 face GP columns 4 mode rows
    phi_gps_s: mat2x4f,
    phi_gps_e: mat2x4f,
    phi_gps_w: mat2x4f,
    qw_gpv: vec4f,
    qw_gps: vec2f,
    minv: vec4f
};

struct State {
    q: array<mat4x3f>, // per element, 4 mode columns by 3 variable rows
    r: array<mat4x3f>, // per element, 4 mode columns by 3 variable rows
    u_gps_n: array<mat2x3f>, // per element, 2 point cols by 3 variable rows
    u_gps_s: array<mat2x3f>, // per element, 2 point cols by 3 variable rows
    u_gps_e: array<mat2x3f>, // per element, 2 point cols by 3 variable rows
    u_gps_w: array<mat2x3f>, // per element, 2 point cols by 3 variable rows
    fn_gps_n: array<mat2x3f>, // per element, 2 point cols by 3 variable rows
    fn_gps_s: array<mat2x3f>, // per element, 2 point cols by 3 variable rows
    fn_gps_e: array<mat2x3f>, // per element, 2 point cols by 3 variable rows
    fn_gps_w: array<mat2x3f>, // per element, 2 point cols by 3 variable rows
    trfn_gps_x: array<mat2x3f>, // per face, 2 point cols by 3 variable rows
    trfn_gps_y: array<mat2x3f> // per face, 2 point cols by 3 variable rows
};

struct Params {
    nx: u32,
    ny: u32 // Needed?
}

@group(0) @binding(0) var<uniform> basis: Basis;
@group(1) @binding(0) var<storage, read_write> state: State;
@group(2) @binding(0) var<uniform> params: Params;

fn idx(x: u32, y: u32) -> u32 {
    return y * params.nx + x;
}


@compute @workgroup_size(8, 8)
fn update_state(@builtin(global_invocation_id) gid: vec3u) {
    // Determine element index from gid
    let c: u32 = idx(gid.x, gid.y);

    // Evaluate state at surface Gauss points
    let u_gps_n: mat2x3f = state.q[c] * basis.phi_gps_n;
    let u_gps_s: mat2x3f = state.q[c] * basis.phi_gps_s;
    let u_gps_e: mat2x3f = state.q[c] * basis.phi_gps_e;
    let u_gps_w: mat2x3f = state.q[c] * basis.phi_gps_w;

    // Update state at surface Gauss points
    state.u_gps_n[c] = u_gps_n;
    state.u_gps_s[c] = u_gps_s;
    state.u_gps_e[c] = u_gps_e;
    state.u_gps_w[c] = u_gps_w;

    // Update fluxes at surface Gauss points
    state.fn_gps_n[c] = mat2x3f(
        flux_y(u_gps_n[0]),
        flux_y(u_gps_n[1])
    );
    state.fn_gps_s[c] = mat2x3f(
        -flux_y(u_gps_s[0]),
        -flux_y(u_gps_s[1])
    );
    state.fn_gps_e[c] = mat2x3f(
        flux_x(u_gps_e[0]),
        flux_x(u_gps_e[1])
    );
    state.fn_gps_w[c] = mat2x3f(
        -flux_x(u_gps_w[0]),
        -flux_x(u_gps_w[1])
    );
}

@compute @workgroup_size(8, 8)
fn update_fluxes_x(@builtin(global_invocation_id) gid: vec3u) {
    // Determine face index from grid
    // Face xy is W face of element xy?
    let f: u32 = idx(gid.x, gid.y);
    let fr: u32 = idx(gid.x + 1, gid.y);

    // Apply flux solver at each face
    // Special handling for boundaries
    state.trfn_gps_x[f] = mat2x3f(
        llf(
            state.fn_gps_e[f][0], -state.fn_gps_w[fr][0],
            state.u_gps_e[f][0], state.u_gps_w[fr][0],
            alpha
        ),
        llf(
            state.fn_gps_e[f][1], -state.fn_gps_w[fr][1],
            state.u_gps_e[f][1], state.u_gps_w[fr][1],
            alpha
        )
    );
}

@compute @workgroup_size(8, 8)
fn update_fluxes_y(@builtin(global_invocation_id) gid: vec3u) {
    // Determine face index from grid
    // Face xy is N face of element xy?
    let f: u32 = idx(gid.x, gid.y);
    let fd: u32 = idx(gid.x, gid.y + 1);

    // Apply flux solver at each face
    let ftrace_gps_n: mat2x3f = mat2x3f(
        llf(
            state.fn_gps_n[f][0], -state.fn_gps_s[fd][0],
            state.u_gps_n[f][0], state.u_gps_s[fd][0],
            alpha
        ),
        llf(
            state.fn_gps_n[f][1], -state.fn_gps_s[fd][1],
            state.u_gps_n[f][1], state.u_gps_s[fd][1],
            alpha
        )
    );
}

@compute @workgroup_size(8, 8)
fn update_stage(@builtin(global_invocation_id) gid: vec3u) {
    // Determine element index from gid
    let c: u32 = gid.y * params.nx + gid.x;
    let n: u32 = idx(gid.x, gid.y + 1); // Need to check this
    let s: u32 = idx(gid.x, gid.y - 1);
    let e: u32 = idx(gid.x - 1, gid.y);
    let w: u32 = idx(gid.x + 1, gid.y);

    // Evaluate state at volume Gauss points
    let u_gpv: mat4x3f = state.q[e] * basis.phi_gpv;

    // Evaluate flux at volume Gauss points
    let Fx_gpv: mat4x3f = mat4x3f( // 4 point columns by 3 variable rows
        flux_x(u_gpv[0]),
        flux_x(u_gpv[1]),
        flux_x(u_gpv[2]),
        flux_x(u_gpv[3])
    );
    let Fy_gpv: mat4x3f = mat4x3f( // 4 point columns by 3 variable rows
        flux_y(u_gpv[0]),
        flux_y(u_gpv[1]),
        flux_y(u_gpv[2]),
        flux_y(u_gpv[3])
    );

    // Add volume terms to stage residual
    var R: mat4x3f = mat4x3f( // 4 mode columns by 3 variable rows
        vec3f(0.0),
        vec3f(0.0),
        vec3f(0.0),
        vec3f(0.0)
    );
    R += Fx_gpv * basis.w_dphi_dx_gpv + Fy_gpv * basis.w_dphi_dy_gpv;
    // Optionally add source terms

    // Special boundary handling?
    // Add surface terms to residual
    // Slope limiting?
    // Update residual from stage residual
}
