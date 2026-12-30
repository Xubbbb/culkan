// A Vulkan device, and work for it whose results can be checked.
#pragma once

#include <memory>

namespace test {

class Vulkan {
public:
    enum class Queues { Graphics, GraphicsAndAsyncCompute };

    explicit Vulkan(Queues queues = Queues::GraphicsAndAsyncCompute);
    ~Vulkan(); // destroys the device

    // Draws two rectangles, one behind the other, and checks the image.
    void draw() { draw_layers(1); }

    // The same with many layers of each, which keeps the GPU busy for some milliseconds.
    void draw_much();

    // Runs compute shaders on each queue, and checks how many have run.
    void compute();

    void work() {
        draw();
        compute();
    }

private:
    void draw_layers(unsigned layers);

    struct Parts;
    std::unique_ptr<Parts> parts_;
};

} // namespace test
