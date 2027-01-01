#version 450

layout(push_constant) uniform PushConstants {
    vec4 dst_rect; // xy = offset in NDC, zw = scale in NDC
} pc;

layout(location = 0) out vec2 out_uv;

void main() {
    // Fullscreen quad via 6 vertices (2 triangles)
    vec2 positions[6] = vec2[](
        vec2(-1.0, -1.0),
        vec2( 1.0, -1.0),
        vec2( 1.0,  1.0),
        vec2(-1.0, -1.0),
        vec2( 1.0,  1.0),
        vec2(-1.0,  1.0)
    );
    vec2 uvs[6] = vec2[](
        vec2(0.0, 0.0),
        vec2(1.0, 0.0),
        vec2(1.0, 1.0),
        vec2(0.0, 0.0),
        vec2(1.0, 1.0),
        vec2(0.0, 1.0)
    );
    vec2 p = positions[gl_VertexIndex];
    gl_Position = vec4(pc.dst_rect.xy + p * pc.dst_rect.zw, 0.0, 1.0);
    out_uv = uvs[gl_VertexIndex];
}
