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
     * @param {number} depth - Number of RGBA textures needed for the state
     * vector. Each level can hold up to four state variables (R, G, B, A)
     * Default is 1.
     * @param {string} format - Data format for texture. Default is rgba32float.
     */
    constructor(device, width, height, depth = 1, format = "rgba32float") {
        this.device = device;
        this.width = width;
        this.height = height;
        this.depth = depth;
        this.format = format;
        
        // Arrays of textures holding the simulation state
        // One set is used for read, and the other for write
        // In an alternating fashion
        this.textureA = this.createTexture();
        this.textureB = this.createTexture();
        
        // Track whether set A is being used as the "read" state
        this.useAAsRead = true;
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
    get readTextures() {
        return this.useAAsRead ? this.textureA : this.textureB;
    }
    
    /**
     * Get the texture used for writing.
     * @returns A texture.
     */
    get writeTextures() {
        return this.useAAsRead ? this.textureB : this.textureA;
    }
    
    /**
     * Switch which texture set is being used for reading or writing.
     */
    swap() {
        this.useAAsRead = !this.useAAsRead;
    }
}