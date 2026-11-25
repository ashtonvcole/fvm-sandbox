/**
 * Draws one cell-averaged scalar field from a solver storage buffer onto the
 * canvas. The buffer layout is documented in fv_scalar_render.wgsl.
 */
export class FVScalarRender {
  constructor() {
    this.device = null;
    this.pipeline = null;
    this.paramsBuffer = null;
  }

  /**
   * Set up the rendering pipeline so that it can be called efficiently at every
   * time step.
   * @param {GPUDevice} device The GPU device.
   * @param {GPUTextureFormat} presentationFormat The pixel data format for
   * the canvas.
   */
  async init(device, presentationFormat) {
    this.device = device;

    const url = new URL("./fv_scalar_render.wgsl", import.meta.url);
    const shaderCode = await (await fetch(url)).text();
    const module = this.device.createShaderModule({ code: shaderCode });

    // Matches ScalarRenderParams: 32 bytes
    this.paramsBuffer = this.device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.pipeline = this.device.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "vs_main" },
      fragment: {
        module,
        entryPoint: "fs_main",
        targets: [{ format: presentationFormat }],
      },
      primitive: { topology: "triangle-list" },
    });
  }

  /**
   * Encode a draw of one state variable.
   * @param {GPUCommandEncoder} commandEncoder A list of instructions to
   * execute.
   * @param {GPUCanvasContext} context A reference to the canvas.
   * @param {GPUBuffer} stateBuffer Solver state (needs STORAGE usage).
   * @param {Object} opts
   * @param {number} opts.nx Cells in x.
   * @param {number} opts.ny Cells in y.
   * @param {number} [opts.variable=0] Which state variable to plot.
   * @param {number} [opts.minValue=-1] Value at the low end of the colormap.
   * @param {number} [opts.maxValue=1] Value at the high end of the colormap.
   */
  draw(commandEncoder, context, stateBuffer,
    { nx, ny, variable = 0, minValue = -1, maxValue = 1 }) {
    // See ScalarRenderParams
    const buffer = new ArrayBuffer(32);
    const view = new DataView(buffer);
    view.setUint32(0, nx, true);
    view.setUint32(4, ny, true);
    view.setUint32(8, variable, true);
    // 4 bytes padding
    view.setFloat32(16, minValue, true);
    view.setFloat32(20, maxValue, true);
    // 8 bytes padding
    this.device.queue.writeBuffer(this.paramsBuffer, 0, buffer);

    const bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: stateBuffer } },
        { binding: 1, resource: { buffer: this.paramsBuffer } },
      ],
    });

    const passEncoder = commandEncoder.beginRenderPass({
      colorAttachments: [{
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    passEncoder.setPipeline(this.pipeline);
    passEncoder.setBindGroup(0, bindGroup);
    passEncoder.draw(6);
    passEncoder.end();
  }
}
