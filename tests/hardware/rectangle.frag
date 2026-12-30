#version 460
// Gives each pixel the color of the rectangle, after some work.

layout(push_constant) uniform Rectangle {
    float right;
    float depth;
    uint  color;
};
layout(location = 0) out uint result;

void main() {
    const uint start = uint(gl_FragCoord.x);
    uint       value = start;
    for (int i = 0; i < 20000; i++) value = value * 1664525u + 1013904223u;

    // Both numbers are odd, so each round turns an even value into an odd one, or the other way round. After an even
    // number of rounds, this adds 0. But the compiler does not know that, so it has to keep the loop.
    result = color + ((value + start) & 1u);
}
