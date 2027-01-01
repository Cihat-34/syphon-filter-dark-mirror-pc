#version 450

layout(push_constant) uniform PushConstants {
    mat4  mvp;           // 64 bytes
    ivec4 alpha_func;    // 16 bytes: x=packed alpha test, y=flags, z=color_ref, w=color_mask
    vec4  fog_vw_z;      // 16 bytes: view_z row * fog2, w=(vw_z.w + fog1) * fog2
    uvec4 packed_colors; // 16 bytes: x=tec_color, y=fix_a_color, z=fog_color, w=0
    vec4  uv_scales;     // 16 bytes: xy=uv_scale, zw=uv_offset
} pc; // 128 bytes total

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_uv;
layout(location = 3) in vec4 in_color;

layout(location = 0) out vec4 out_color;
layout(location = 1) out vec3 out_uv;
layout(location = 2) out vec4 out_spec_fog;

void main() {
    vec4 pos = vec4(in_pos, 1.0);
    gl_Position = pc.mvp * pos;
    out_color = in_color;
    out_uv = ((pc.alpha_func.y & 65536) != 0) ? in_uv : vec3(in_uv.xy, 1.0);
    float fog_f = ((pc.alpha_func.y & 32768) != 0)
        ? clamp(dot(pc.fog_vw_z, pos), 0.0, 1.0)
        : 1.0;
    out_spec_fog = vec4(max(in_normal, vec3(0.0)), fog_f);
}
