// NativeActivity + wgpu-native (Vulkan): ekranni rang bilan tozalab turadi.
#include <android/log.h>
#include <android/native_window.h>
#include <android_native_app_glue.h>
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "wgpuapp", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "wgpuapp", __VA_ARGS__)

struct Gpu {
    WGPUInstance instance = nullptr;
    WGPUSurface surface = nullptr;
    WGPUAdapter adapter = nullptr;
    WGPUDevice device = nullptr;
    WGPUQueue queue = nullptr;
    WGPUSurfaceConfiguration config = {};
    bool ready = false;
};

static void onAdapter(WGPURequestAdapterStatus status, WGPUAdapter adapter,
                      WGPUStringView msg, void* out, void*) {
    if (status == WGPURequestAdapterStatus_Success)
        *static_cast<WGPUAdapter*>(out) = adapter;
    else
        LOGE("Adapter xatosi: %.*s", (int)msg.length, msg.data);
}

static void onDevice(WGPURequestDeviceStatus status, WGPUDevice device,
                     WGPUStringView msg, void* out, void*) {
    if (status == WGPURequestDeviceStatus_Success)
        *static_cast<WGPUDevice*>(out) = device;
    else
        LOGE("Device xatosi: %.*s", (int)msg.length, msg.data);
}

static void onError(WGPUDevice const*, WGPUErrorType type, WGPUStringView msg,
                    void*, void*) {
    LOGE("WebGPU xatosi %d: %.*s", (int)type, (int)msg.length, msg.data);
}

static void destroyGpu(Gpu& g) {
    if (g.ready) wgpuSurfaceUnconfigure(g.surface);
    if (g.queue) wgpuQueueRelease(g.queue);
    if (g.device) wgpuDeviceRelease(g.device);
    if (g.adapter) wgpuAdapterRelease(g.adapter);
    if (g.surface) wgpuSurfaceRelease(g.surface);
    if (g.instance) wgpuInstanceRelease(g.instance);
    g = Gpu{};
}

static bool initGpu(Gpu& g, ANativeWindow* window) {
    // 1. Faqat Vulkan backend
    WGPUInstanceExtras extras = {};
    extras.chain.sType = (WGPUSType)WGPUSType_InstanceExtras;
    extras.backends = WGPUInstanceBackend_Vulkan;
    WGPUInstanceDescriptor instanceDesc = {};
    instanceDesc.nextInChain = &extras.chain;
    g.instance = wgpuCreateInstance(&instanceDesc);
    if (!g.instance) return false;

    // 2. ANativeWindow -> WGPUSurface
    WGPUSurfaceSourceAndroidNativeWindow source = {};
    source.chain.sType = WGPUSType_SurfaceSourceAndroidNativeWindow;
    source.window = window;
    WGPUSurfaceDescriptor surfaceDesc = {};
    surfaceDesc.nextInChain = &source.chain;
    g.surface = wgpuInstanceCreateSurface(g.instance, &surfaceDesc);
    if (!g.surface) return false;

    // 3. Adapter (wgpu-native callbackni darhol chaqiradi)
    WGPURequestAdapterOptions options = {};
    options.compatibleSurface = g.surface;
    options.backendType = WGPUBackendType_Vulkan;
    WGPURequestAdapterCallbackInfo adapterCb = {};
    adapterCb.mode = WGPUCallbackMode_AllowProcessEvents;
    adapterCb.callback = onAdapter;
    adapterCb.userdata1 = &g.adapter;
    wgpuInstanceRequestAdapter(g.instance, &options, adapterCb);
    wgpuInstanceProcessEvents(g.instance);
    if (!g.adapter) return false;

    // 4. Device va queue
    WGPUDeviceDescriptor deviceDesc = {};
    deviceDesc.uncapturedErrorCallbackInfo.callback = onError;
    WGPURequestDeviceCallbackInfo deviceCb = {};
    deviceCb.mode = WGPUCallbackMode_AllowProcessEvents;
    deviceCb.callback = onDevice;
    deviceCb.userdata1 = &g.device;
    wgpuAdapterRequestDevice(g.adapter, &deviceDesc, deviceCb);
    wgpuInstanceProcessEvents(g.instance);
    if (!g.device) return false;
    g.queue = wgpuDeviceGetQueue(g.device);

    // 5. Surface sozlamasi
    WGPUSurfaceCapabilities caps = {};
    if (wgpuSurfaceGetCapabilities(g.surface, g.adapter, &caps) != WGPUStatus_Success ||
        caps.formatCount == 0 || caps.alphaModeCount == 0)
        return false;
    g.config.device = g.device;
    g.config.format = caps.formats[0];
    g.config.alphaMode = caps.alphaModes[0];
    g.config.usage = WGPUTextureUsage_RenderAttachment;
    g.config.presentMode = WGPUPresentMode_Fifo;
    g.config.width = (uint32_t)ANativeWindow_getWidth(window);
    g.config.height = (uint32_t)ANativeWindow_getHeight(window);
    wgpuSurfaceCapabilitiesFreeMembers(caps);
    wgpuSurfaceConfigure(g.surface, &g.config);
    g.ready = true;
    LOGI("Vulkan tayyor: %ux%u", g.config.width, g.config.height);
    return true;
}

static void render(Gpu& g, ANativeWindow* window) {
    uint32_t w = (uint32_t)ANativeWindow_getWidth(window);
    uint32_t h = (uint32_t)ANativeWindow_getHeight(window);
    if (w == 0 || h == 0) return;
    if (w != g.config.width || h != g.config.height) {
        g.config.width = w;
        g.config.height = h;
        wgpuSurfaceConfigure(g.surface, &g.config);
    }

    WGPUSurfaceTexture frame = {};
    wgpuSurfaceGetCurrentTexture(g.surface, &frame);
    if (frame.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
        frame.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
        if (frame.texture) wgpuTextureRelease(frame.texture);
        wgpuSurfaceConfigure(g.surface, &g.config);
        return;
    }

    WGPUTextureView view = wgpuTextureCreateView(frame.texture, nullptr);
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(g.device, nullptr);

    WGPURenderPassColorAttachment color = {};
    color.view = view;
    color.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
    color.loadOp = WGPULoadOp_Clear;
    color.storeOp = WGPUStoreOp_Store;
    color.clearValue = {0.05, 0.25, 0.60, 1.0};
    WGPURenderPassDescriptor passDesc = {};
    passDesc.colorAttachmentCount = 1;
    passDesc.colorAttachments = &color;

    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &passDesc);
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(g.queue, 1, &commands);
    wgpuSurfacePresent(g.surface);

    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);
    wgpuTextureViewRelease(view);
    wgpuTextureRelease(frame.texture);
}

static void onAppCmd(android_app* app, int32_t cmd) {
    Gpu& g = *static_cast<Gpu*>(app->userData);
    if (cmd == APP_CMD_INIT_WINDOW && app->window) {
        if (!initGpu(g, app->window)) {
            LOGE("Vulkan ishga tushmadi");
            destroyGpu(g);
        }
    } else if (cmd == APP_CMD_TERM_WINDOW) {
        destroyGpu(g);
    }
}

void android_main(android_app* app) {
    Gpu gpu;
    app->userData = &gpu;
    app->onAppCmd = onAppCmd;

    while (!app->destroyRequested) {
        int events = 0;
        android_poll_source* source = nullptr;
        while (ALooper_pollOnce(gpu.ready ? 0 : -1, nullptr, &events,
                                reinterpret_cast<void**>(&source)) >= 0) {
            if (source) source->process(app, source);
            if (app->destroyRequested) break;
        }
        if (gpu.ready && !app->destroyRequested) render(gpu, app->window);
    }
    destroyGpu(gpu);
}
