struct SbFog {
    color_start: vec4<f32>,         // linear rgb, start distance (m)
    end_density: vec4<f32>,         // end distance (m), density (1/m), curve, 0
    kinds: array<vec4<f32>, 8>,     // strength of kinds 0..32, four per vec4
};
@group(0) @binding(2) var<uniform> sb_fog_params: SbFog;
