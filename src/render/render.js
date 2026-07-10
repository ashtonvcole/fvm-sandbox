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
   * @param {GPUPresentationFormat} presentationFormat The pixel data format for
   * the particular device.
   */
  async init(device, presentationFormat) {
    this.device = device;

    // Retrieving the appropriate render shader and create a module from it
    const response = await fetch('/src/shaders/render.wgsl');
    const shaderCode = await response.text();
    const module = this.device.createShaderModule({ code: shaderCode });

    // Packing appropriate parameters into a buffer
    this.paramsBuffer = this.device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });

    // Create a pipeline that can be called efficiently
    this.pipeline = this.device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: module,
        entryPoint: 'vs_main'
      },
      fragment: {
        module: module,
        entryPoint: 'fs_main',
        targets: [{ format: presentationFormat }]
      },
      primitive: { topology: 'triangle-list' }
    });
  }

  /**
   *
   * @param {GPUCommandEncoder} commandEncoder A list of instructions to
   * execute.
   * @param {GPUCanvasContext} context A reference to the canvas.
   * @param {GPUTexture} stateTexture A texture with the PDE state.
   * @param {number} layerIndex Which layer to use from the stateTexture.
   * @param {number} channelIndex Which channel to use from the stateTexture.
   * @param {number} colormapId Which color map to use.
   * @param {number} minVal Minimum value for the plotting scale.
   * @param {number} maxVal Maximum value for the plotting scale.
   */
  draw(commandEncoder, context, stateTexture, layerIndex, channelIndex,
    colormapId, minVal, maxVal) {
    // Create a buffer to pass parameters to the WGSL code
    // See ScalarRenderParams
    const buffer = new ArrayBuffer(32);
    const view = new DataView(buffer);
    view.setUint32(0, layerIndex, true);
    view.setUint32(4, channelIndex, true);
    view.setUint32(8, colormapId, true);
    // Padding 4 bytes
    view.setUint32(16, minVal, true);
    view.setUint32(20, maxVal, true);
    // Padding 8 bytes
    this.device.queue.writeBuffer(this.paramsBuffer, 0, buffer);

    // Bind the state texture and the uniform buffer
    const bindGroup = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        {
          binding: 0,
          resource: textureToDraw.createView({ dimension: '2d-array' })
        },
        {
          binding: 1,
          resource: { buffrer: this.paramsBuffer }
        }
      ]
    });

    const textureView = context.getCurrentTexture().createView();
    const renderPassDescriptor = {
      colorAttachments: [{
        view: textureView,
        clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store'
      }]
    };

    const passEncoder = commandEncoder.beginRenderPass(renderPassDescriptor);
    passEncoder.setPipeline(this.pipeline);
    passEncoder.setBindGroup(0, bindGroup);
    passEncoder.draw(6);
    passEncoder.end();
  }
}
