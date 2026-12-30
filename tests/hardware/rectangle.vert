#version 460
// A rectangle that reaches from the left edge of the image to `right`, where 0 is the middle and 1 the right edge.

layout(push_constant) uniform Rectangle {
    float right;
    float depth;
    uint  color;
};

void main() {
    const vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1); // of a triangle strip
    gl_Position       = vec4(mix(-1.0, right, corner.x), corner.y * 2.0 - 1.0, depth, 1.0);
}
