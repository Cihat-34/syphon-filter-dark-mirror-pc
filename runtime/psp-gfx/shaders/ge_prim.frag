#version 450

layout(push_constant) uniform PushConstants {
    mat4  mvp;           // 64 bytes
    ivec4 alpha_func;    // 16 bytes: x=packed alpha test, y=flags, z=color_ref, w=color_mask
    vec4  fog_vw_z;      // 16 bytes: view_z row * fog2, w=(vw_z.w + fog1) * fog2
    uvec4 packed_colors; // 16 bytes: x=tec_color, y=fix_a_color, z=fog_color, w=0
    vec4  uv_scales;     // 16 bytes: xy=uv_scale, zw=uv_offset
} pc; // 128 bytes total

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(location = 0) in vec4 in_color;
layout(location = 1) in vec3 in_uv;
layout(location = 2) in vec4 in_spec_fog;

layout(location = 0, index = 0) out vec4 out_color;
layout(location = 0, index = 1) out vec4 out_color1;

bool pass_alpha_test(float a, int packed_atest) {
    int func = packed_atest & 7;
    if (func == 0) return false; // NEVER
    if (func == 1) return true;  // ALWAYS
    int ref  = (packed_atest >> 8) & 255;
    int mask = (packed_atest >> 16) & 255;
    int ia   = int(clamp(a, 0.0, 1.0) * 255.0 + 0.5) & mask;
    int ir   = ref & mask;
    if (func == 2) return ia == ir; // EQUAL
    if (func == 3) return ia != ir; // NOTEQUAL
    if (func == 4) return ia < ir;  // LESS
    if (func == 5) return ia <= ir; // LEQUAL
    if (func == 6) return ia > ir;  // GREATER
    if (func == 7) return ia >= ir; // GEQUAL
    return true;
}

void main() {
    int  flags = pc.alpha_func.y;
    bool tex_en = (flags & 8) != 0;
    bool tcc    = (flags & 16) != 0;
    int  tfunc  = (flags >> 12) & 7;
    bool discard_zero_a = (flags & 128) != 0;
    if (discard_zero_a && in_color.a <= 0.00195 && !(tex_en && tcc && tfunc == 3)) {
        discard;
    }

    vec4 col = in_color;
    if (tex_en) {
        vec2 proj_uv = ((flags & 65536) != 0)
            ? ((in_uv.z > 1e-6) ? (in_uv.xy / in_uv.z) : vec2(0.0))
            : in_uv.xy;
        if ((flags & 1024) != 0) {
            if (pc.uv_scales.x < 0.999) {
                proj_uv.x = ((flags & 256) != 0) ? clamp(proj_uv.x, 0.0, 1.0) : fract(proj_uv.x);
            }
            if (pc.uv_scales.y < 0.999) {
                proj_uv.y = ((flags & 512) != 0) ? clamp(proj_uv.y, 0.0, 1.0) : fract(proj_uv.y);
            }
        }
        vec2 sample_uv = ((flags & 131072) != 0)
            ? (proj_uv * pc.uv_scales.xy + pc.uv_scales.zw)
            : proj_uv;
        vec4 tex_col = texture(u_tex, sample_uv);
        if (tfunc == 0) {
            col = vec4(tex_col.rgb * in_color.rgb, tcc ? (in_color.a * tex_col.a) : in_color.a); // MODULATE
        } else if (tfunc == 1) {
            col = vec4(tcc ? mix(in_color.rgb, tex_col.rgb, tex_col.a) : tex_col.rgb, in_color.a); // DECAL
        } else if (tfunc == 2) {
            vec3 tec_rgb = unpackUnorm4x8(pc.packed_colors.x).rgb;
            col = vec4(mix(in_color.rgb, tec_rgb, tex_col.rgb), tcc ? (in_color.a * tex_col.a) : in_color.a); // BLEND
        } else if (tfunc == 3) {
            col = vec4(tex_col.rgb, tcc ? tex_col.a : in_color.a); // REPLACE
        } else {
            col = vec4(min(vec3(1.0), in_color.rgb + tex_col.rgb), tcc ? (in_color.a * tex_col.a) : in_color.a); // ADD
        }
        if ((flags & 32) != 0) {
            col.rgb = min(col.rgb * 2.0, vec3(1.0));
        }
    }

    if (discard_zero_a && col.a <= 0.00195) {
        discard;
    }

    if ((flags & 2048) != 0) {
        if (!pass_alpha_test(col.a, pc.alpha_func.x)) {
            discard;
        }
    }

    col.rgb = min(vec3(1.0), col.rgb + in_spec_fog.rgb);

    if ((flags & 32768) != 0) {
        vec3 fog_col = unpackUnorm4x8(pc.packed_colors.z).rgb;
        col.rgb = mix(fog_col, col.rgb, clamp(in_spec_fog.w, 0.0, 1.0));
    }

    if ((flags & 1) != 0) {
        int cfunc = (flags >> 1) & 3;
        if (cfunc == 0) {
            discard;
        } else if (cfunc != 1) {
            ivec3 c_rgb = ivec3(clamp(col.rgb, 0.0, 1.0) * 255.0 + 0.5);
            int cref = pc.alpha_func.z;
            int cmsk = pc.alpha_func.w;
            ivec3 ref_rgb = ivec3(cref & 255, (cref >> 8) & 255, (cref >> 16) & 255);
            ivec3 msk_rgb = ivec3(cmsk & 255, (cmsk >> 8) & 255, (cmsk >> 16) & 255);
            bool eq = ((c_rgb.r & msk_rgb.r) == (ref_rgb.r & msk_rgb.r)) &&
                      ((c_rgb.g & msk_rgb.g) == (ref_rgb.g & msk_rgb.g)) &&
                      ((c_rgb.b & msk_rgb.b) == (ref_rgb.b & msk_rgb.b));
            if (cfunc == 2 && !eq) discard;
            if (cfunc == 3 && eq) discard;
        }
    }

    if ((flags & 64) != 0) {
        vec3 fix_rgb = unpackUnorm4x8(pc.packed_colors.y).rgb;
        col.rgb *= fix_rgb;
    }

    out_color = col;
    out_color1 = vec4(col.rgb, clamp(col.a * 2.0, 0.0, 1.0));
}
