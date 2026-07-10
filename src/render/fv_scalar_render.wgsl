/**
 * A struct to hold a single vertex for drawing a shape.
 */
struct VertexOutput {
    @builtin(position) position : vec4<f32>, // NDC coordinates
    @location(0) uv : vec2<f32>, // UV coordinates
}

/**
 * Hard-code local coordinates for a box.
 * One lower-left and one upper-right triangle, each drawn counter-clockwise.
 * NDC: (right, up) ranging from -1.0 to 1.0
 * UV: (right, down) ranging from 0.0 to 1.0
 */
const box_ndc = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(-1.0, 1.0), // Lower-left triangle, CCW
    vec2<f32>(-1.0, 1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0, 1.0) // Upper-right triangle, CCW
);
const box_uv = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 0.0), // Lower-left triangle, CCW
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(1.0, 0.0) // Lower-right triangle, CW
);

/**
 * The vertex shader.
 *
 * Determine the vertex locations to draw cells. A solid box is made from
 * drawing two triangles, so there are 6 possible outputs. Called once per
 * vertex, i.e. 6 times.
 * @param VertexIndex - Which drawing vertex to get.
 */
@vertex
fn vs_main(@builtin(vertex_index) VertexIndex : u32) -> VertexOutput {
    var output : VertexOutput;
    output.position = vec4<f32>(box_ndc[VertexIndex], 0.0, 1.0);
    output.uv = box_uv[VertexIndex];
    return output;
}

/**
 * A struct to hold rendering settings.
 */
struct ScalarRenderParams {
    layerIndex: u32, // Which Z-layer to read
    channelIndex: u32, // Which channel to read, 0=R, 1=G, 2=B, 3=A
    colormapId: u32, // Which color map to apply
    _pad0: u32, // Padding to fit up to 16 bytes
    minValue: f32, // Minimum value of plotting range
    maxValue: f32, // Maximum value of plotting range
    _pad1: vec2<f32>, // Padding to fit up to  32 bytes
}

// Variables loaded in from JavaScript
// These are shared across all GPU threads
// The current state texture array
@group(0) @binding(0) var stateTexture: texture_2d_array<f32>;
// The current parameters
@group(0) @binding(1) var<uniform> params: ScalarRenderParams;
// The color palette atlas
// x is shades of a palette
// y is the particular palette
@group(0) @binding(2) var colormapTexture: texture_2d<f32>;
// The color sampler for gradient blending
@group(0) @binding(3) var colormapSampler: sampler;

/**
 * The fragment shader.
 *
 * Determines the color for a givel cell, based on the state variable and a
 * specified color map. Called once per render location, i.e. thousands of
 * times.
 * @param uv - The location on the screen, in UV coordinates.
 */
@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    // Figure out the current location
    let dims = textureDimensions(stateTexture); // width and height of texture
    let x = min(u32(uv.x * f32(dims.x)), dims.x - 1u); // Pixel coordinate x
    let y = min(u32(uv.y * f32(dims.y)), dims.x - 1u); // Pixel coordinate y

    // Load in part of the full state at this location
    let stateVecChunk = textureLoad(
        stateTexture,
        vec2<u32>(x, y), // Which pixel (width, height) to get
        params.layerIndex, // Which layer (depth) to get
        0u // MIP level
    );

    // Select the particular variable to plot
    let scalarValue = stateVecChunk[params.channelIndex];

    // Remap the field value from 0.0 (minValue) to 1.0 (maxvalue)
    // Capping anything below 0.0 or above 1.0
    let normalizedValue = saturate(
        (scalarValue - params.minValue) / max(
            (params.maxValue - params.minValue),
            0.000001 // In case the user gave a bad range
        )
    );

    // Pick the right shade along the spectrum
    let numPalettes = f32(textureDimensions(colormapTexture).y);
    // Sample y + 0.5 units to get center of spectrum
    let paletteY = (f32(params.colormapId) + 0.5) / numPalettes;
    // Now we have our UV coordinates to sample the colormapTexture array
    let colormapUV = vec2<f32>(normalizedValue, paletteY);
    let color = textureSampleLevel(
        colormapTexture,
        colormapSampler,
        colormapUV,
        0.0
    );
    return color;
}
