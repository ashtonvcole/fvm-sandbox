/**
 * A class holding read-only and write only simulation states, and managing
 * alternations between them.
 */
export class PingPongState {
  /**
    * Constructor for PingPongState object.
    * @param {GPUDevice} device - The WebGPU logical device
    * @param {number} width - Grid width (e.g., 128)
    * @param {number} height - Grid height (e.g., 128)
    * @param {number} [depth=1] - Number of RGBA textures needed for the state
    * vector. Each level can hold up to four state variables (R, G, B, A)
    * Default is 1.
    * @param {number} [numRegisters=2] - Number of texture registers to create.
    * This is used for a read texture, write texture, and intermediate stages
    * like for Runge-Kutta.
    * @param {string} [format="rgba32float"] - Data format for texture. Default
    * is rgba32float.
    */
  constructor(device, width, height, depth = 1, numRegisters = 2,
    format = "rgba32float") {
    this.device = device;
    this.width = width;
    this.height = height;
    this.depth = depth;
    this.numRegisters = numRegisters
    this.format = format;

    // Arrays of textures holding the simulation state
    // One set is used for read, and the other for write
    // In an alternating fashion
    this.registers = [];
    for (let i = 0; i < numRegisters; i++) {
      this.registers.push(this.createTexture())
    }

    // Track which register is being used for what
    this.readIdx = 0;
    this.writeIdx = 1;
  }

  /**
    * Create a single texture of width * height * depth.
    */
  createTexture() {
    return this.device.createTexture({
      size: [this.width, this.height, this.depth],
      format: this.format,
      // TEXTURE_BINDING: allows shaders to read from it
      // STORAGE_BINDING: allows compute shaders to write to it
      // COPY_DST: allows us to upload initial data from JS
      // COPY_SRC: allows us to read data back to JS (for
      // debugging/testing)
      usage: GPUTextureUsage.TEXTURE_BINDING |
             GPUTextureUsage.STORAGE_BINDING |
             GPUTextureUsage.COPY_DST |
             GPUTextureUsage.COPY_SRC,
    });
  }

  /**
    * Get the texture used for reading.
    * @returns A texture.
    */
  get readTexture() {
      return this.registers[this.readIdx];
  }

  /**
    * Get the texture used for writing.
    * @returns A texture.
    */
  get writeTexture() {
      return this.registers[this.writeIdx];
  }
}
