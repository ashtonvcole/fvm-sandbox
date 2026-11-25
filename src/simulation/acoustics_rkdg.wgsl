// RKDG for 2D linear acoustics, Q1 modal Legendre basis on uniform quads.
//   rho_t + div(u)            = 0
//   u_t   + (1/c^2) grad(rho) = 0
//
// Storage: flat array<vec4f> of length 3*nx*ny, index = k*nx*ny + j*nx + i,
//          k = variable (0: rho, 1: u, 2: v), vec4 = modal coefficients for
//          basis {1, xi, eta, xi*eta}. Component .x is exactly the cell average.
//
// One dispatch = one SSP-RK stage:  qout = a*q0 + b*(qin + dt*L(qin))

struct Params {
  dx: f32, dy: f32, dt: f32, invc2: f32,
  a: f32, b: f32, nx: u32, ny: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read>       q0:   array<vec4f>;
@group(0) @binding(2) var<storage, read>       qin:  array<vec4f>;
@group(0) @binding(3) var<storage, read_write> qout: array<vec4f>;

fn idx(k: u32, c: vec2i) -> u32 {
  return k * P.nx * P.ny + u32(c.y) * P.nx + u32(c.x);
}

// 2-point Gauss-Legendre on [-1,1], weights = 1
const GP = array<f32, 2>(-0.5773502691896258, 0.5773502691896258);
// Inverse reference mass matrix diagonal: 1/∫φ_i² = 1/{4, 4/3, 4/3, 4/9}
const MINV = vec4f(0.25, 0.75, 0.75, 2.25);

fn phi(xi: f32, eta: f32) -> vec4f { return vec4f(1.0, xi, eta, xi * eta); }
fn dphi_dxi(eta: f32) -> vec4f { return vec4f(0.0, 1.0, 0.0, eta); }
fn dphi_deta(xi: f32) -> vec4f { return vec4f(0.0, 0.0, 1.0, xi); }

// Column k = modal coefficients of variable k.
fn loadCell(c: vec2i) -> mat3x4f {
  let n = vec2i(i32(P.nx), i32(P.ny));
  let w = (c + n) % n; // periodic BCs; replace with ghost cells later
  return mat3x4f(qin[idx(0u, w)], qin[idx(1u, w)], qin[idx(2u, w)]);
}

fn evalQ(C: mat3x4f, b: vec4f) -> vec3f {
  return vec3f(dot(C[0], b), dot(C[1], b), dot(C[2], b));
}

// Physical fluxes for q = (rho, u, v)
fn fluxX(q: vec3f) -> vec3f { return vec3f(q.y, P.invc2 * q.x, 0.0); }
fn fluxY(q: vec3f) -> vec3f { return vec3f(q.z, 0.0, P.invc2 * q.x); }

// Rusanov / local Lax-Friedrichs; qm on the negative side, qp on the positive side.
// Max wave speed of this system is 1/c = sqrt(invc2).
fn numFluxX(qm: vec3f, qp: vec3f) -> vec3f {
  return 0.5 * (fluxX(qm) + fluxX(qp)) - 0.5 * sqrt(P.invc2) * (qp - qm);
}
fn numFluxY(qm: vec3f, qp: vec3f) -> vec3f {
  return 0.5 * (fluxY(qm) + fluxY(qp)) - 0.5 * sqrt(P.invc2) * (qp - qm);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= P.nx || gid.y >= P.ny) { return; }
  let c = vec2i(gid.xy);

  let C  = loadCell(c);
  let CE = loadCell(c + vec2i( 1, 0));
  let CW = loadCell(c + vec2i(-1, 0));
  let CN = loadCell(c + vec2i( 0, 1));
  let CS = loadCell(c + vec2i( 0,-1));

  let sx = 2.0 / P.dx;
  let sy = 2.0 / P.dy;
  var R = mat3x4f(vec4f(0.0), vec4f(0.0), vec4f(0.0));

  // Volume term: ∫_K F · ∇φ_i   (2x2 Gauss, exact for Q1 linear flux)
  for (var i = 0; i < 2; i++) {
    for (var j = 0; j < 2; j++) {
      let xi = GP[i]; let eta = GP[j];
      let q = evalQ(C, phi(xi, eta));
      let F = fluxX(q); let G = fluxY(q);
      let gx = sx * dphi_dxi(eta);
      let gy = sy * dphi_deta(xi);
      for (var k = 0; k < 3; k++) { R[k] += F[k] * gx + G[k] * gy; }
    }
  }

  // Surface term: -∮ F̂·n φ_i   (2-point Gauss per face)
  for (var g = 0; g < 2; g++) {
    let s = GP[g];
    // East (xi=+1, n=+x)
    let fE = numFluxX(evalQ(C, phi(1.0, s)), evalQ(CE, phi(-1.0, s)));
    // West (xi=-1, n=-x): flux across the face is F̂(W, self), sign flips
    let fW = numFluxX(evalQ(CW, phi(1.0, s)), evalQ(C, phi(-1.0, s)));
    // North (eta=+1, n=+y)
    let fN = numFluxY(evalQ(C, phi(s, 1.0)), evalQ(CN, phi(s, -1.0)));
    // South (eta=-1, n=-y)
    let fS = numFluxY(evalQ(CS, phi(s, 1.0)), evalQ(C, phi(s, -1.0)));
    for (var k = 0; k < 3; k++) {
      R[k] += sx * (fW[k] * phi(-1.0, s) - fE[k] * phi(1.0, s))
            + sy * (fS[k] * phi(s, -1.0) - fN[k] * phi(s, 1.0));
    }
  }

  // dq/dt = M^{-1} R, then RK stage combination
  for (var k = 0; k < 3; k++) {
    let dq  = R[k] * MINV;
    let n = idx(u32(k), c);
    qout[n] = P.a * q0[n] + P.b * (C[k] + P.dt * dq);
  }
}
