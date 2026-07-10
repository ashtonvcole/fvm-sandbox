import { PingPongState } from "../utils/pingpongstate.js"

/**
 * A class holding a PingPongState and necessary metadata.
 */
export class ComputationalGrid {
  /**
    * Constructor for ComputationalGrid object.
    * @param {GPUDevice} device WebGPU logical device
    * @param {number} displayWidth Grid width excluding ghost cells
    * @param {number} displayHeight Grid height excluding ghost cells
    * @param {number} [numGhostCells=1] Number of non-display cells needed
    * next to a boundary in order to implement boundary conditions. Default is
    * 1.
    * @param {number} [depth=1] Number of RGBA textures needed for the state
    * vector. Each level can hold up to four state variables (R, G, B, A)
    * Default is 1.
    * @param {number} [numRegisters=2] Number of texture registers to create.
    * This is used for a read texture, write texture, and intermediate stages
    * like for Runge-Kutta.
    * @param {string} [format="rgba32float"] Data format for texture. Default
    * is rgba32float.
    */
  constructor(device, displayWidth, displayHeight, numGhostCells = 1,
    depth = 1, numRegisters = 2, format = "rgba32float") {
    this.displayWidth = displayWidth;
    this.displayHeight = displayHeight;
    this.numGhostCells = numGhostCells;
    this.totalWidth = this.displayWidth + 2 * this.numGhostCells;
    this.totalHeight = this.displayHeight + 2 * this.numGhostCells;
    this.depth = depth;
    this.numRegisters = numRegisters;
    this.state = new PingPongState(device, this.totalWidth, this.totalHeight, this.depth, format);
  }

/**
  * Set the initial data for a state variable. This overwrites both textures,
  * A and B, to the same value. Ghost cells outside of the domain are
  * included in this update function.
  * @param {GPUDevice} device - WebGPU logical device
  * @param {Float32Array} dataArray - Data to be written, of size 4 *
  * (displayWidth + 2 * numGhostCells) * (displayHeight + 2 *
  * numGhostCells) * depth. The ordering convention is layer, row, column.
  * This means starting at the first layer and row, and proceeding to the
  * pixel in the next column. After all of the columns in a row are
  * complete, move on to the next row in the layer. After all of the rows in
  * a layer are complete, move on to the next layer. Per pixel, there are
  * four entries: R, G, B, A.
  * Default is 0.
  */
  writeInitialData(device, dataArray) {
    const bytesPerRow = this.totalWidth * 4 * dataArray.BYTES_PER_ELEMENT;
    const layout = {
      offset: 0,
      bytesPerRow: bytesPerRow,
      rowsPerImage: this.totalHeight,
    };
    const extent = {
      width: this.totalWidth,
      height: this.totalHeight,
      depthOrArrayLayers: this.depth,
    };
    device.queue.writeTexture(
      {texture: this.state.textureA,},
      dataArray,
      layout,
      extent
    );
    device.queue.writeTexture(
      {texture: this.state.textureB,},
      dataArray,
      layout,
      extent
    );
  }
}
