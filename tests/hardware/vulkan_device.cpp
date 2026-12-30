#include "vulkan_device.h"

#include "gpu.h"
#include "test.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
#include <vulkan/vulkan_raii.hpp>

namespace test {
namespace {

constexpr uint32_t   kSize        = 512; // width and height of the image
constexpr vk::Format kColorFormat = vk::Format::eR32Uint;
constexpr vk::Format kDepthFormat = vk::Format::eD32Sfloat;

// What the shaders for the rectangles get.
struct Rectangle {
    float    right;
    float    depth;
    uint32_t color;
};

// What the GPU and the CPU can both read and write.
struct Shared {
    uint32_t count; // how many compute shaders have run
    uint32_t no;    // a condition for conditional rendering
    uint32_t yes;
    uint32_t pixels[kSize][kSize]; // a copy of the image
};

// ---- The device ----

// All devices share one. NVIDIA's driver only works for about ten in a row in the same process.
const vk::raii::Instance &instance() {
    static const vk::raii::Context  context;
    static const vk::raii::Instance instance = [] {
        vk::ApplicationInfo application;
        application.apiVersion = VK_API_VERSION_1_3;
        return vk::raii::Instance(context, vk::InstanceCreateInfo({}, &application));
    }();
    return instance;
}

vk::raii::PhysicalDevice find_gpu() {
    std::vector<vk::raii::PhysicalDevice> gpus = instance().enumeratePhysicalDevices();
    std::erase_if(gpus, [](const auto &gpu) { return gpu.getProperties().vendorID != 0x10de; });
    std::ranges::sort(gpus, {}, [](const auto &gpu) {
        using Pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT;
        const Pci pci = gpu.template getProperties2<vk::PhysicalDeviceProperties2, Pci>().template get<Pci>();
        return std::tuple(pci.pciDomain, pci.pciBus, pci.pciDevice);
    });
    if (gpu_number() >= gpus.size()) throw std::runtime_error("Vulkan does not find the GPU");
    return std::move(gpus[gpu_number()]);
}

// Returns the numbers of the queue families for graphics and, if wanted, for async compute.
std::vector<uint32_t> find_queue_families(const vk::raii::PhysicalDevice &gpu, Vulkan::Queues queues) {
    const auto families = gpu.getQueueFamilyProperties();
    const auto find     = [&](vk::QueueFlags wanted) {
        for (uint32_t i = 0; i < families.size(); i++)
            if ((families[i].queueFlags & (vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute)) == wanted)
                return i;
        throw std::runtime_error("the GPU does not have the right queues");
    };
    std::vector<uint32_t> found = {find(vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute)};
    if (queues == Vulkan::Queues::GraphicsAndAsyncCompute) found.push_back(find(vk::QueueFlagBits::eCompute));
    return found;
}

vk::raii::Device create_device(const vk::raii::PhysicalDevice &gpu, const std::vector<uint32_t> &families) {
    const float                            priority = 1;
    std::vector<vk::DeviceQueueCreateInfo> queues;
    for (const uint32_t family : families) queues.push_back({{}, family, 1, &priority});

    vk::PhysicalDeviceConditionalRenderingFeaturesEXT conditional_rendering(true);
    vk::PhysicalDeviceVulkan13Features                since_1_3;
    since_1_3.dynamicRendering = true;
    since_1_3.synchronization2 = true;
    since_1_3.pNext            = &conditional_rendering;
    vk::PhysicalDeviceVulkan12Features since_1_2;
    since_1_2.bufferDeviceAddress = true;
    since_1_2.pNext               = &since_1_3;

    const char *const    extension = VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME;
    vk::DeviceCreateInfo info({}, queues, {}, extension);
    info.pNext = &since_1_2;
    return {gpu, info};
}

// ---- Memory ----

vk::raii::DeviceMemory allocate(const vk::raii::PhysicalDevice &gpu, const vk::raii::Device &device,
                                const vk::MemoryRequirements &needs, vk::MemoryPropertyFlags wanted) {
    const vk::PhysicalDeviceMemoryProperties memory = gpu.getMemoryProperties();
    const vk::MemoryAllocateFlagsInfo        flags(vk::MemoryAllocateFlagBits::eDeviceAddress);
    for (uint32_t type = 0; type < memory.memoryTypeCount; type++)
        if ((needs.memoryTypeBits >> type & 1) && (memory.memoryTypes[type].propertyFlags & wanted) == wanted) {
            vk::MemoryAllocateInfo info(needs.size, type);
            info.pNext = &flags;
            return {device, info};
        }
    throw std::runtime_error("the GPU does not have the right memory");
}

struct Image {
    Image(const vk::raii::PhysicalDevice &gpu, const vk::raii::Device &device, vk::Format format,
          vk::ImageUsageFlags usage, vk::ImageAspectFlags aspect)
        : range(aspect, 0, 1, 0, 1),
          image(device, vk::ImageCreateInfo({}, vk::ImageType::e2D, format, {kSize, kSize, 1}, 1, 1,
                                            vk::SampleCountFlagBits::e1, vk::ImageTiling::eOptimal, usage)),
          memory(allocate(gpu, device, image.getMemoryRequirements(), vk::MemoryPropertyFlagBits::eDeviceLocal)),
          view(nullptr) {
        image.bindMemory(*memory, 0);
        view = {device, vk::ImageViewCreateInfo({}, *image, vk::ImageViewType::e2D, format, {}, range)};
    }

    vk::ImageSubresourceRange range;
    vk::raii::Image           image;
    vk::raii::DeviceMemory    memory;
    vk::raii::ImageView       view;
};

struct Buffer {
    Buffer(const vk::raii::PhysicalDevice &gpu, const vk::raii::Device &device)
        : buffer(device, vk::BufferCreateInfo({}, sizeof(Shared),
                                              vk::BufferUsageFlagBits::eShaderDeviceAddress |
                                                  vk::BufferUsageFlagBits::eConditionalRenderingEXT |
                                                  vk::BufferUsageFlagBits::eTransferDst)),
          memory(allocate(gpu, device, buffer.getMemoryRequirements(),
                          vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent |
                              vk::MemoryPropertyFlagBits::eHostCached)) {
        buffer.bindMemory(*memory, 0);
        contents  = static_cast<Shared *>(memory.mapMemory(0, VK_WHOLE_SIZE));
        *contents = {.count = 0, .no = 0, .yes = 1, .pixels = {}};
        address   = device.getBufferAddress(vk::BufferDeviceAddressInfo(*buffer));
    }

    vk::raii::Buffer       buffer;
    vk::raii::DeviceMemory memory;
    Shared                *contents;
    vk::DeviceAddress      address;
};

// ---- Shaders ----

vk::raii::ShaderModule load_shader(const vk::raii::Device &device, const std::string &name) {
    std::ifstream     file(SHADERS "/" + name + ".spv", std::ios::binary);
    const std::string code{std::istreambuf_iterator<char>(file), {}};
    if (code.empty()) throw std::runtime_error("there is no shader " + name);
    return {device, vk::ShaderModuleCreateInfo({}, code.size(), reinterpret_cast<const uint32_t *>(code.data()))};
}

vk::raii::PipelineLayout create_layout(const vk::raii::Device &device, vk::ShaderStageFlags stages, size_t size) {
    const vk::PushConstantRange arguments(stages, 0, static_cast<uint32_t>(size));
    return {device, vk::PipelineLayoutCreateInfo({}, {}, arguments)};
}

vk::raii::Pipeline create_compute_pipeline(const vk::raii::Device &device, const vk::raii::PipelineLayout &layout) {
    const vk::raii::ShaderModule            shader = load_shader(device, "count.comp");
    const vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, *shader, "main");
    return {device, nullptr, vk::ComputePipelineCreateInfo({}, stage, *layout)};
}

vk::raii::Pipeline create_graphics_pipeline(const vk::raii::Device &device, const vk::raii::PipelineLayout &layout) {
    const vk::raii::ShaderModule vertex   = load_shader(device, "rectangle.vert");
    const vk::raii::ShaderModule fragment = load_shader(device, "rectangle.frag");
    const std::array stages = {
        vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eVertex, *vertex, "main"),
        vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eFragment, *fragment, "main"),
    };

    const vk::PipelineVertexInputStateCreateInfo   no_vertices;
    const vk::PipelineInputAssemblyStateCreateInfo strips({}, vk::PrimitiveTopology::eTriangleStrip);
    const vk::Viewport                             viewport(0, 0, kSize, kSize, 0, 1);
    const vk::Rect2D                               everything({0, 0}, {kSize, kSize});
    const vk::PipelineViewportStateCreateInfo      view({}, viewport, everything);
    vk::PipelineRasterizationStateCreateInfo       rasterization;
    rasterization.lineWidth = 1;
    const vk::PipelineMultisampleStateCreateInfo  one_sample;
    const vk::PipelineDepthStencilStateCreateInfo depth_test({}, true, true, vk::CompareOp::eLessOrEqual);
    vk::PipelineColorBlendAttachmentState         color;
    color.colorWriteMask = vk::ColorComponentFlagBits::eR;
    const vk::PipelineColorBlendStateCreateInfo no_blending({}, false, {}, color);
    const vk::PipelineRenderingCreateInfo       formats(0, kColorFormat, kDepthFormat);

    vk::GraphicsPipelineCreateInfo info({}, stages, &no_vertices, &strips, nullptr, &view, &rasterization,
                                        &one_sample, &depth_test, &no_blending, nullptr, *layout);
    info.pNext = &formats;
    return {device, nullptr, info};
}

} // namespace

// ---- Everything together ----

struct Vulkan::Parts {
    explicit Parts(Queues queues) : families(find_queue_families(gpu, queues)) {}

    void run(uint32_t family, const std::function<void(const vk::raii::CommandBuffer &)> &record) const;
    void render(const vk::raii::CommandBuffer &commands, vk::AttachmentLoadOp load, const Rectangle &rectangle,
                unsigned layers) const;

    const vk::raii::PhysicalDevice gpu = find_gpu();
    const std::vector<uint32_t>    families; // the first one is for graphics
    const vk::raii::Device         device = create_device(gpu, families);

    const Image  color{gpu, device, kColorFormat,
                      vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferSrc,
                      vk::ImageAspectFlagBits::eColor};
    const Image  depth{gpu, device, kDepthFormat, vk::ImageUsageFlagBits::eDepthStencilAttachment,
                      vk::ImageAspectFlagBits::eDepth};
    const Buffer shared{gpu, device};

    const vk::ShaderStageFlags rectangle_stages =
        vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;
    const vk::raii::PipelineLayout rectangle_layout = create_layout(device, rectangle_stages, sizeof(Rectangle));
    const vk::raii::Pipeline       draw_rectangle   = create_graphics_pipeline(device, rectangle_layout);
    const vk::raii::PipelineLayout count_layout =
        create_layout(device, vk::ShaderStageFlagBits::eCompute, sizeof(vk::DeviceAddress));
    const vk::raii::Pipeline count = create_compute_pipeline(device, count_layout);

    uint32_t last_color = 0;
};

// Lets the GPU run some commands, and waits until it has.
void Vulkan::Parts::run(uint32_t family, const std::function<void(const vk::raii::CommandBuffer &)> &record) const {
    const vk::raii::CommandPool    pool(device, vk::CommandPoolCreateInfo({}, family));
    const vk::raii::CommandBuffers buffers(device, {*pool, vk::CommandBufferLevel::ePrimary, 1});
    const vk::raii::CommandBuffer &commands = buffers.front();

    commands.begin({});
    record(commands);
    // Later commands and the CPU see what these have written.
    const vk::MemoryBarrier2 written(vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eMemoryWrite,
                                     vk::PipelineStageFlagBits2::eAllCommands | vk::PipelineStageFlagBits2::eHost,
                                     vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
    commands.pipelineBarrier2(vk::DependencyInfo({}, written));
    commands.end();

    const vk::raii::Queue queue(device, family, 0);
    queue.submit(vk::SubmitInfo({}, {}, *commands));
    queue.waitIdle();
}

void Vulkan::Parts::render(const vk::raii::CommandBuffer &commands, vk::AttachmentLoadOp load,
                           const Rectangle &rectangle, unsigned layers) const {
    vk::RenderingAttachmentInfo to_color(*color.view, vk::ImageLayout::eGeneral);
    vk::RenderingAttachmentInfo to_depth(*depth.view, vk::ImageLayout::eGeneral);
    to_color.loadOp = to_depth.loadOp = load;
    to_depth.clearValue.depthStencil.depth = 1;
    commands.beginRendering(vk::RenderingInfo({}, {{0, 0}, {kSize, kSize}}, 1, 0, to_color, &to_depth));
    commands.bindPipeline(vk::PipelineBindPoint::eGraphics, *draw_rectangle);
    commands.pushConstants<Rectangle>(*rectangle_layout, rectangle_stages, 0, rectangle);
    // One draw for each layer, because the GPU cannot change to another program in the middle of one.
    for (unsigned i = 0; i < layers; i++) commands.draw(4, 1, 0, 0);
    commands.endRendering();
}

Vulkan::Vulkan(Queues queues) : parts_(std::make_unique<Parts>(queues)) {}
Vulkan::~Vulkan() = default;

void Vulkan::draw_much() {
    using Sms      = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV;
    const auto all = parts_->gpu.getProperties2<vk::PhysicalDeviceProperties2, Sms>();
    draw_layers(all.get<Sms>().shaderSMCount * 2 / 5);
}

void Vulkan::draw_layers(unsigned layers) {
    Parts         &p     = *parts_;
    const uint32_t front = ++p.last_color, back = ++p.last_color;

    p.run(p.families.front(), [&](const vk::raii::CommandBuffer &commands) {
        std::vector<vk::ImageMemoryBarrier2> usable;
        for (const Image *image : {&p.color, &p.depth})
            usable.push_back({{},
                              {},
                              vk::PipelineStageFlagBits2::eAllCommands,
                              vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
                              vk::ImageLayout::eUndefined,
                              vk::ImageLayout::eGeneral,
                              0,
                              0,
                              *image->image,
                              image->range});
        commands.pipelineBarrier2(vk::DependencyInfo({}, {}, {}, usable));
        p.render(commands, vk::AttachmentLoadOp::eClear, {.right = 0, .depth = 0.25, .color = front}, layers);
    });
    // The GPU can run something else in between. After that, it still has to know the depth of the first rectangle.
    p.run(p.families.front(), [&](const vk::raii::CommandBuffer &commands) {
        p.render(commands, vk::AttachmentLoadOp::eLoad, {.right = 1, .depth = 0.5, .color = back}, layers);
        const vk::MemoryBarrier2 drawn(vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eMemoryWrite,
                                       vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferRead);
        commands.pipelineBarrier2(vk::DependencyInfo({}, drawn));
        const vk::BufferImageCopy all(offsetof(Shared, pixels), 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, 1}, {},
                                      {kSize, kSize, 1});
        commands.copyImageToBuffer(*p.color.image, vk::ImageLayout::eGeneral, *p.shared.buffer, all);
    });

    unsigned wrong = 0;
    for (uint32_t y = 0; y < kSize; y++)
        for (uint32_t x = 0; x < kSize; x++)
            wrong += p.shared.contents->pixels[y][x] != (x < kSize / 2 ? front : back);
    CHECK_EQ(wrong, 0u);
}

void Vulkan::compute() {
    const Parts &p = *parts_;
    for (const uint32_t family : p.families) {
        const uint32_t before = p.shared.contents->count;
        p.run(family, [&](const vk::raii::CommandBuffer &commands) {
            commands.bindPipeline(vk::PipelineBindPoint::eCompute, *p.count);
            commands.pushConstants<vk::DeviceAddress>(*p.count_layout, vk::ShaderStageFlagBits::eCompute, 0,
                                                      p.shared.address);
            commands.dispatch(1, 1, 1);
            for (const size_t condition : {offsetof(Shared, no), offsetof(Shared, yes)}) {
                commands.beginConditionalRenderingEXT({*p.shared.buffer, condition});
                commands.dispatch(1, 1, 1);
                commands.endConditionalRenderingEXT();
            }
        });
        CHECK_EQ(p.shared.contents->count, before + 2);
    }
}

} // namespace test
