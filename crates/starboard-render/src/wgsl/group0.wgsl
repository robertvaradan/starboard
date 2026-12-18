// Starboard's group 0: the view's frame. Bindings 0..16 are starboard's,
// 16.. are the view's game slots.
struct SbFrame {
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    view_projection: mat4x4<f32>,
    inverse_view_projection: mat4x4<f32>,
    eye_time: vec4<f32>,      // eye xyz, time in seconds
    viewport: vec4<f32>,      // width, height, 1/width, 1/height
    depth: vec4<f32>,         // near, far (0 for infinite), convention id, 0
    frame: vec4<u32>,         // frame number, samples, 0, 0
};
struct SbLighting {
    sun_direction: vec4<f32>, // towards the sun
    sun_color: vec4<f32>,
    ambient: vec4<f32>,
};
@group(0) @binding(0) var<uniform> sb_frame: SbFrame;
@group(0) @binding(1) var<uniform> sb_lighting: SbLighting;
