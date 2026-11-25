// Draws one scalar field of a cell-averaged state as a full-canvas quad.
//
// The state is the solver's flat storage buffer: array<vec4f>, index
// k*nx*ny + j*nx + i, where k is the variable and .x of the vec4 is the cell
// average (see acoustics_rkdg.wgsl). Row j = 0 is the bottom of the domain.

struct VertexOutput {
    @builtin(position) position : vec4<f32>, // NDC coordinates
    @location(0) uv : vec2<f32>,             // (right, down), 0.0 to 1.0
}

// Two counter-clockwise triangles covering NDC [-1, 1]^2.
const box_ndc = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
    vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0)
);
const box_uv = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 0.0),
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(1.0, 0.0)
);

@vertex
fn vs_main(@builtin(vertex_index) VertexIndex : u32) -> VertexOutput {
    var output : VertexOutput;
    output.position = vec4<f32>(box_ndc[VertexIndex], 0.0, 1.0);
    output.uv = box_uv[VertexIndex];
    return output;
}

struct ScalarRenderParams {
    nx: u32,         // Cells in x
    ny: u32,         // Cells in y
    variable: u32,   // Which state variable k to plot
    _pad0: u32,
    minValue: f32,   // Value mapped to the low end of the colormap
    maxValue: f32,   // Value mapped to the high end of the colormap
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<storage, read> state: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> params: ScalarRenderParams;

// Diverging blue - white - red; t in [0, 1], midpoint white.
fn colormap(t: f32) -> vec3<f32> {
    let s = 2.0 * t - 1.0;
    let blue = vec3<f32>(0.10, 0.30, 0.80);
    let red = vec3<f32>(0.80, 0.10, 0.10);
    let white = vec3<f32>(1.0);
    return select(mix(white, red, s), mix(white, blue, -s), s < 0.0);
}

@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    let i = min(u32(uv.x * f32(params.nx)), params.nx - 1u);
    let row_from_top = min(u32(uv.y * f32(params.ny)), params.ny - 1u);
    let j = params.ny - 1u - row_from_top; // flip: j = 0 is the bottom

    let value = state[params.variable * params.nx * params.ny
                      + j * params.nx + i].x;

    let t = saturate((value - params.minValue)
                     / max(params.maxValue - params.minValue, 0.000001));
    return vec4<f32>(colormap(t), 1.0);
}
