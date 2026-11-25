/**
 * Prototype RKDG (Q1 modal, SSP-RK3, Rusanov flux, periodic) for 2D linear
 * acoustics. State buffers: flat f32, 3*nx*ny*4 entries, ordered
 * (variable, row, col, mode). Entry [((k*ny + j)*nx + i)*4 + 0] is the cell
 * average of variable k.
 */
export class AcousticsRKDG {
  static async create(device, opts) {
    const url = new URL("./acoustics_rkdg.wgsl", import.meta.url);
    const code = await (await fetch(url)).text();
    return new AcousticsRKDG(device, code, opts);
  }

  constructor(device, code, { nx, ny, Lx = 1, Ly = 1, c = 1, cfl = 0.15 }) {
    this.device = device;
    Object.assign(this, { nx, ny, Lx, Ly, c });
    this.dx = Lx / nx;
    this.dy = Ly / ny;
    const alpha = 1 / c; // max eigenvalue of the flux Jacobian for this form
    // 1D DG-P1 stability ~ 1/(2k+1) = 1/3; take a margin for 2D.
    this.dt = cfl * Math.min(this.dx, this.dy) / alpha;
    this.time = 0;

    this.nBytes = 3 * nx * ny * 16;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const mk = () => device.createBuffer({ size: this.nBytes, usage });
    this.Q = mk();   // state at t^n
    this.S1 = mk();  // stage registers
    this.S2 = mk();

    const C = GPUShaderStage.COMPUTE;
    const ro = { type: "read-only-storage" };
    const bgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: C, buffer: { type: "uniform" } },
      { binding: 1, visibility: C, buffer: ro },
      { binding: 2, visibility: C, buffer: ro },
      { binding: 3, visibility: C, buffer: { type: "storage" } },
    ]});
    this.pipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
    });

    // SSP-RK3 (Shu-Osher): q_out = a*q^n + b*(q_in + dt*L(q_in))
    const view = (b) => ({ buffer: b });
    const stages = [
      [0.0,   1.0,   this.Q,  this.S1],
      [0.75,  0.25,  this.S1, this.S2],
      [1 / 3, 2 / 3, this.S2, this.S1], // copied back into Q afterwards
    ];
    this.bindGroups = stages.map(([a, b, qin, qout]) => {
      const ab = new ArrayBuffer(32);
      new Float32Array(ab, 0, 6).set([this.dx, this.dy, this.dt, 1 / (c * c), a, b]);
      new Uint32Array(ab, 24, 2).set([nx, ny]);
      const buf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buf, 0, ab);
      return device.createBindGroup({ layout: bgl, entries: [
        { binding: 0, resource: { buffer: buf } },
        { binding: 1, resource: view(this.Q) },
        { binding: 2, resource: view(qin) },
        { binding: 3, resource: view(qout) },
      ]});
    });
  }

  /**
   * L2-project f(x, y) -> [rho, u, v] onto Q1 with 2x2 Gauss.
   * c_i = M_i^{-1} Σ_gp f(gp) φ_i(gp)  (reference weights = 1)
   */
  setInitial(f) {
    const { nx, ny, dx, dy } = this;
    const g = 1 / Math.sqrt(3);
    const minv = [0.25, 0.75, 0.75, 2.25];
    const data = new Float32Array(3 * ny * nx * 4); // layer, row, col, mode
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const coef = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
        for (const xi of [-g, g]) for (const eta of [-g, g]) {
          const q = f((i + 0.5) * dx + 0.5 * dx * xi, (j + 0.5) * dy + 0.5 * dy * eta);
          const phi = [1, xi, eta, xi * eta];
          for (let k = 0; k < 3; k++) for (let m = 0; m < 4; m++) coef[k][m] += q[k] * phi[m];
        }
        for (let k = 0; k < 3; k++) for (let m = 0; m < 4; m++)
          data[((k * ny + j) * nx + i) * 4 + m] = coef[k][m] * minv[m];
      }
    }
    this.device.queue.writeBuffer(this.Q, 0, data);
    this.time = 0;
  }

  /** Read the full modal state back to the CPU (debugging / error norms). */
  async readState() {
    const staging = this.device.createBuffer({ size: this.nBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.Q, 0, staging, 0, this.nBytes);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap(); staging.destroy();
    return out;
  }

  /** Encode nSteps full RK3 steps. */
  encodeSteps(encoder, nSteps = 1) {
    const wx = Math.ceil(this.nx / 8), wy = Math.ceil(this.ny / 8);
    for (let s = 0; s < nSteps; s++) {
      for (const bg of this.bindGroups) {
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wx, wy);
        pass.end();
      }
      encoder.copyBufferToBuffer(this.S1, 0, this.Q, 0, this.nBytes);
      this.time += this.dt;
    }
  }
}
