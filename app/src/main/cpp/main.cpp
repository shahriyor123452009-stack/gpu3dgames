#include <android/input.h>
#include <android/native_window.h>
#include <android_native_app_glue.h>
#include <webgpu/webgpu.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kMaxSpheres = 250000;
constexpr uint32_t kMaxHudBoxes = 160;
constexpr int kStacks = 10;
constexpr int kSlices = 14;
constexpr float kPi = 3.14159265359f;

struct Vec3 {
    float x, y, z;
};

struct Mat4 {
    float m[16];
};

struct SphereVertex {
    float pos[3];
    float normal[3];
};

struct SphereInstance {
    float posRadius[4];
    float color[4];
};

struct HudBox {
    float rect[4];   // x0, y0, x1, y1 in NDC (-1..1)
    float color[4];
};

struct SceneUniforms {
    Mat4 viewProj;
    float headPos[4];
};

static Vec3 normalize3(Vec3 v) {
    float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len < 1e-6f) return {0.0f, 1.0f, 0.0f};
    return {v.x / len, v.y / len, v.z / len};
}

static Vec3 cross3(Vec3 a, Vec3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

static float dot3(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static Mat4 mulMat4(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            r.m[c * 4 + row] =
                a.m[0 * 4 + row] * b.m[c * 4 + 0] +
                a.m[1 * 4 + row] * b.m[c * 4 + 1] +
                a.m[2 * 4 + row] * b.m[c * 4 + 2] +
                a.m[3 * 4 + row] * b.m[c * 4 + 3];
        }
    }
    return r;
}

static Mat4 perspectiveZO(float fovyRad, float aspect, float zNear, float zFar) {
    float f = 1.0f / std::tan(fovyRad * 0.5f);
    Mat4 r{};
    r.m[0] = f / aspect;
    r.m[5] = f;
    r.m[10] = zFar / (zNear - zFar);
    r.m[11] = -1.0f;
    r.m[14] = (zFar * zNear) / (zNear - zFar);
    return r;
}

static Mat4 lookAtRH(Vec3 eye, Vec3 center, Vec3 up) {
    Vec3 f = normalize3({center.x - eye.x, center.y - eye.y, center.z - eye.z});
    Vec3 s = normalize3(cross3(f, up));
    Vec3 u = cross3(s, f);
    Mat4 r{};
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -dot3(s, eye);
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -dot3(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] = dot3(f, eye);
    r.m[15] = 1.0f;
    return r;
}

// 5x7 bitmap font for digits 0-9
static const uint8_t kDigitFont[10][7] = {
    {0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110}, // 0
    {0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110}, // 1
    {0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111}, // 2
    {0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110}, // 3
    {0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010}, // 4
    {0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110}, // 5
    {0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110}, // 6
    {0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000}, // 7
    {0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110}, // 8
    {0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100}, // 9
};

static const char* kSphereShaderWGSL = R"(
struct Uniforms {
    viewProj : mat4x4<f32>,
    headPos  : vec4<f32>,
};
@group(0) @binding(0) var<uniform> u : Uniforms;

struct VSIn {
    @location(0) pos       : vec3<f32>,
    @location(1) normal    : vec3<f32>,
    @location(2) posRadius : vec4<f32>,
    @location(3) color     : vec4<f32>,
};

struct VSOut {
    @builtin(position) clipPos : vec4<f32>,
    @location(0) normal        : vec3<f32>,
    @location(1) color         : vec3<f32>,
};

@vertex
fn vs_main(in : VSIn) -> VSOut {
    var out : VSOut;
    let worldPos = in.posRadius.xyz + in.pos * in.posRadius.w;
    out.clipPos = u.viewProj * vec4<f32>(worldPos, 1.0);
    out.normal = normalize(in.normal);
    out.color = in.color.rgb;
    return out;
}

@fragment
fn fs_main(in : VSOut) -> @location(0) vec4<f32> {
    let lightDir = normalize(vec3<f32>(0.45, 0.85, 0.35));
    let diff = max(dot(normalize(in.normal), lightDir), 0.18);
    let rim = pow(1.0 - max(in.normal.y, 0.0), 2.0) * 0.18;
    let col = in.color * diff + vec3<f32>(rim);
    return vec4<f32>(col, 1.0);
}
)";

static const char* kHudShaderWGSL = R"(
struct VSOut {
    @builtin(position) pos : vec4<f32>,
    @location(0) color     : vec4<f32>,
};

@vertex
fn vs_hud(
    @builtin(vertex_index) vid : u32,
    @location(0) rect  : vec4<f32>,
    @location(1) color : vec4<f32>,
) -> VSOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(rect.x, rect.y),
        vec2<f32>(rect.z, rect.y),
        vec2<f32>(rect.z, rect.w),
        vec2<f32>(rect.x, rect.y),
        vec2<f32>(rect.z, rect.w),
        vec2<f32>(rect.x, rect.w),
    );
    var out : VSOut;
    out.pos = vec4<f32>(corners[vid], 0.0, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_hud(in : VSOut) -> @location(0) vec4<f32> {
    return in.color;
}
)";

static void buildSphereMesh(std::vector<SphereVertex>& verts, std::vector<uint32_t>& idx) {
    verts.clear();
    idx.clear();
    for (int i = 0; i <= kStacks; ++i) {
        float v = static_cast<float>(i) / static_cast<float>(kStacks);
        float phi = v * kPi;
        for (int j = 0; j <= kSlices; ++j) {
            float u = static_cast<float>(j) / static_cast<float>(kSlices);
            float theta = u * 2.0f * kPi;
            float x = std::sin(phi) * std::cos(theta);
            float y = std::cos(phi);
            float z = std::sin(phi) * std::sin(theta);
            verts.push_back({{x, y, z}, {x, y, z}});
        }
    }
    const int stride = kSlices + 1;
    for (int i = 0; i < kStacks; ++i) {
        for (int j = 0; j < kSlices; ++j) {
            uint32_t a = i * stride + j;
            uint32_t b = (i + 1) * stride + j;
            uint32_t c = (i + 1) * stride + (j + 1);
            uint32_t d = i * stride + (j + 1);
            idx.push_back(a); idx.push_back(b); idx.push_back(d);
            idx.push_back(b); idx.push_back(c); idx.push_back(d);
        }
    }
}

struct AppState {
    android_app* app = nullptr;
    WGPUInstance instance = nullptr;
    WGPUSurface surface = nullptr;
    WGPUAdapter adapter = nullptr;
    WGPUDevice device = nullptr;
    WGPUQueue queue = nullptr;
    WGPUTextureFormat surfaceFormat = WGPUTextureFormat_RGBA8Unorm;
    WGPUTexture depthTex = nullptr;
    WGPUTextureView depthView = nullptr;

    WGPURenderPipeline spherePipeline = nullptr;
    WGPURenderPipeline hudPipeline = nullptr;
    WGPUBindGroup bindGroup = nullptr;
    WGPUBuffer uniformBuf = nullptr;
    WGPUBuffer vertexBuf = nullptr;
    WGPUBuffer indexBuf = nullptr;
    WGPUBuffer instanceBuf = nullptr;
    WGPUBuffer hudBuf = nullptr;
    uint32_t indexCount = 0;

    uint32_t width = 0;
    uint32_t height = 0;
    bool ready = false;

    // Virtual joystick (bottom-left)
    int32_t joyPointerId = -1;
    float joyBaseX = 0.0f;
    float joyBaseY = 0.0f;
    float joyX = 0.0f; // -1..1
    float joyY = 0.0f; // -1..1

    // Snake head and trail spheres
    Vec3 headPos{0.0f, 0.55f, 0.0f};
    Vec3 lastSpawnPos{0.0f, 0.55f, 0.0f};
    std::vector<SphereInstance> spheres;
    std::vector<HudBox> hudBoxes;
};

static void onAdapter(WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView, void* ud1, void*) {
    if (status == WGPURequestAdapterStatus_Success) {
        static_cast<AppState*>(ud1)->adapter = adapter;
    }
}

static void onDevice(WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView, void* ud1, void*) {
    if (status == WGPURequestDeviceStatus_Success) {
        static_cast<AppState*>(ud1)->device = device;
    }
}

static void createDepthTarget(AppState& s) {
    if (s.depthView) { wgpuTextureViewRelease(s.depthView); s.depthView = nullptr; }
    if (s.depthTex) { wgpuTextureRelease(s.depthTex); s.depthTex = nullptr; }
    WGPUTextureDescriptor td{};
    td.usage = WGPUTextureUsage_RenderAttachment;
    td.dimension = WGPUTextureDimension_2D;
    td.size = {std::max(1u, s.width), std::max(1u, s.height), 1};
    td.format = WGPUTextureFormat_Depth24Plus;
    td.mipLevelCount = 1;
    td.sampleCount = 1;
    s.depthTex = wgpuDeviceCreateTexture(s.device, &td);
    s.depthView = wgpuTextureCreateView(s.depthTex, nullptr);
}

static WGPUShaderModule makeShader(WGPUDevice dev, const char* code) {
    WGPUShaderSourceWGSL wgsl{};
    wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    wgsl.code = {code, std::strlen(code)};
    WGPUShaderModuleDescriptor md{};
    md.nextInChain = &wgsl.chain;
    return wgpuDeviceCreateShaderModule(dev, &md);
}

static void pushColor(uint32_t idx, float out[4]) {
    float h = std::fmod(static_cast<float>(idx) * 0.015f, 6.0f);
    float x = 1.0f - std::fabs(std::fmod(h, 2.0f) - 1.0f);
    float r = 0.0f, g = 0.0f, b = 0.0f;
    if (h < 1.0f) { r = 1.0f; g = x; }
    else if (h < 2.0f) { r = x; g = 1.0f; }
    else if (h < 3.0f) { g = 1.0f; b = x; }
    else if (h < 4.0f) { g = x; b = 1.0f; }
    else if (h < 5.0f) { r = x; b = 1.0f; }
    else { r = 1.0f; b = x; }
    out[0] = r; out[1] = g; out[2] = b; out[3] = 1.0f;
}

static void resetTrail(AppState& s) {
    s.headPos = {0.0f, 0.55f, 0.0f};
    s.lastSpawnPos = s.headPos;
    s.spheres.clear();
    SphereInstance head{};
    head.posRadius[0] = s.headPos.x;
    head.posRadius[1] = s.headPos.y;
    head.posRadius[2] = s.headPos.z;
    head.posRadius[3] = 0.65f;
    head.color[0] = 1.0f; head.color[1] = 0.92f; head.color[2] = 0.25f; head.color[3] = 1.0f;
    s.spheres.push_back(head);
    wgpuQueueWriteBuffer(s.queue, s.instanceBuf, 0, &head, sizeof(SphereInstance));
}

static bool initGraphics(AppState& s, ANativeWindow* window) {
    s.width = static_cast<uint32_t>(ANativeWindow_getWidth(window));
    s.height = static_cast<uint32_t>(ANativeWindow_getHeight(window));
    s.joyBaseX = s.width * 0.20f;
    s.joyBaseY = s.height * 0.78f;

    WGPUInstanceDescriptor instDesc{};
    s.instance = wgpuCreateInstance(&instDesc);
    if (!s.instance) return false;

    WGPUSurfaceSourceAndroidNativeWindow src{};
    src.chain.sType = WGPUSType_SurfaceSourceAndroidNativeWindow;
    src.window = window;
    WGPUSurfaceDescriptor surfDesc{};
    surfDesc.nextInChain = &src.chain;
    s.surface = wgpuInstanceCreateSurface(s.instance, &surfDesc);
    if (!s.surface) return false;

    WGPURequestAdapterOptions aOpts{};
    aOpts.compatibleSurface = s.surface;
    aOpts.powerPreference = WGPUPowerPreference_HighPerformance;
    WGPURequestAdapterCallbackInfo aCb{};
    aCb.mode = WGPUCallbackMode_AllowSpontaneous;
    aCb.callback = onAdapter;
    aCb.userdata1 = &s;
    wgpuInstanceRequestAdapter(s.instance, &aOpts, aCb);
    if (!s.adapter) return false;

    WGPUDeviceDescriptor dDesc{};
    WGPURequestDeviceCallbackInfo dCb{};
    dCb.mode = WGPUCallbackMode_AllowSpontaneous;
    dCb.callback = onDevice;
    dCb.userdata1 = &s;
    wgpuAdapterRequestDevice(s.adapter, &dDesc, dCb);
    if (!s.device) return false;

    s.queue = wgpuDeviceGetQueue(s.device);

    WGPUSurfaceCapabilities caps{};
    wgpuSurfaceGetCapabilities(s.surface, s.adapter, &caps);
    if (caps.formatCount > 0) {
        s.surfaceFormat = caps.formats[0];
    }

    WGPUSurfaceConfiguration cfg{};
    cfg.device = s.device;
    cfg.format = s.surfaceFormat;
    cfg.usage = WGPUTextureUsage_RenderAttachment;
    cfg.width = std::max(1u, s.width);
    cfg.height = std::max(1u, s.height);
    cfg.presentMode = WGPUPresentMode_Fifo;
    cfg.alphaMode = WGPUCompositeAlphaMode_Auto;
    wgpuSurfaceConfigure(s.surface, &cfg);
    createDepthTarget(s);

    // Sphere mesh buffers
    std::vector<SphereVertex> verts;
    std::vector<uint32_t> indices;
    buildSphereMesh(verts, indices);
    s.indexCount = static_cast<uint32_t>(indices.size());

    WGPUBufferDescriptor vbDesc{};
    vbDesc.size = verts.size() * sizeof(SphereVertex);
    vbDesc.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst;
    s.vertexBuf = wgpuDeviceCreateBuffer(s.device, &vbDesc);
    wgpuQueueWriteBuffer(s.queue, s.vertexBuf, 0, verts.data(), vbDesc.size);

    WGPUBufferDescriptor ibDesc{};
    ibDesc.size = indices.size() * sizeof(uint32_t);
    ibDesc.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
    s.indexBuf = wgpuDeviceCreateBuffer(s.device, &ibDesc);
    wgpuQueueWriteBuffer(s.queue, s.indexBuf, 0, indices.data(), ibDesc.size);

    WGPUBufferDescriptor instBufDesc{};
    instBufDesc.size = static_cast<uint64_t>(kMaxSpheres) * sizeof(SphereInstance);
    instBufDesc.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst;
    s.instanceBuf = wgpuDeviceCreateBuffer(s.device, &instBufDesc);

    WGPUBufferDescriptor hudBufDesc{};
    hudBufDesc.size = static_cast<uint64_t>(kMaxHudBoxes) * sizeof(HudBox);
    hudBufDesc.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst;
    s.hudBuf = wgpuDeviceCreateBuffer(s.device, &hudBufDesc);

    WGPUBufferDescriptor uDesc{};
    uDesc.size = sizeof(SceneUniforms);
    uDesc.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    s.uniformBuf = wgpuDeviceCreateBuffer(s.device, &uDesc);

    WGPUBindGroupLayoutEntry bglEntry{};
    bglEntry.binding = 0;
    bglEntry.visibility = WGPUShaderStage_Vertex;
    bglEntry.buffer.type = WGPUBufferBindingType_Uniform;
    bglEntry.buffer.minBindingSize = sizeof(SceneUniforms);
    WGPUBindGroupLayoutDescriptor bglDesc{};
    bglDesc.entryCount = 1;
    bglDesc.entries = &bglEntry;
    WGPUBindGroupLayout bgl = wgpuDeviceCreateBindGroupLayout(s.device, &bglDesc);

    WGPUBindGroupEntry bgEntry{};
    bgEntry.binding = 0;
    bgEntry.buffer = s.uniformBuf;
    bgEntry.size = sizeof(SceneUniforms);
    WGPUBindGroupDescriptor bgDesc{};
    bgDesc.layout = bgl;
    bgDesc.entryCount = 1;
    bgDesc.entries = &bgEntry;
    s.bindGroup = wgpuDeviceCreateBindGroup(s.device, &bgDesc);

    WGPUPipelineLayoutDescriptor plDesc{};
    plDesc.bindGroupLayoutCount = 1;
    plDesc.bindGroupLayouts = &bgl;
    WGPUPipelineLayout sphereLayout = wgpuDeviceCreatePipelineLayout(s.device, &plDesc);

    // Sphere pipeline
    WGPUShaderModule sphereMod = makeShader(s.device, kSphereShaderWGSL);
    WGPUVertexAttribute vAttrs[2]{};
    vAttrs[0] = {WGPUVertexFormat_Float32x3, 0, 0};
    vAttrs[1] = {WGPUVertexFormat_Float32x3, 12, 1};
    WGPUVertexAttribute iAttrs[2]{};
    iAttrs[0] = {WGPUVertexFormat_Float32x4, 0, 2};
    iAttrs[1] = {WGPUVertexFormat_Float32x4, 16, 3};

    WGPUVertexBufferLayout vbLayouts[2]{};
    vbLayouts[0] = {sizeof(SphereVertex), WGPUVertexStepMode_Vertex, 2, vAttrs};
    vbLayouts[1] = {sizeof(SphereInstance), WGPUVertexStepMode_Instance, 2, iAttrs};

    WGPUColorTargetState colorTarget{};
    colorTarget.format = s.surfaceFormat;
    colorTarget.writeMask = WGPUColorWriteMask_All;

    WGPUFragmentState fragState{};
    fragState.module = sphereMod;
    fragState.entryPoint = {"fs_main", 7};
    fragState.targetCount = 1;
    fragState.targets = &colorTarget;

    WGPUDepthStencilState depthState{};
    depthState.format = WGPUTextureFormat_Depth24Plus;
    depthState.depthWriteEnabled = WGPUOptionalBool_True;
    depthState.depthCompare = WGPUCompareFunction_Less;

    WGPURenderPipelineDescriptor spDesc{};
    spDesc.layout = sphereLayout;
    spDesc.vertex.module = sphereMod;
    spDesc.vertex.entryPoint = {"vs_main", 7};
    spDesc.vertex.bufferCount = 2;
    spDesc.vertex.buffers = vbLayouts;
    spDesc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    spDesc.primitive.cullMode = WGPUCullMode_Back;
    spDesc.depthStencil = &depthState;
    spDesc.multisample.count = 1;
    spDesc.multisample.mask = 0xFFFFFFFFu;
    spDesc.fragment = &fragState;
    s.spherePipeline = wgpuDeviceCreateRenderPipeline(s.device, &spDesc);

    // HUD pipeline (counter + joystick)
    WGPUPipelineLayoutDescriptor hudPlDesc{};
    WGPUPipelineLayout hudLayout = wgpuDeviceCreatePipelineLayout(s.device, &hudPlDesc);
    WGPUShaderModule hudMod = makeShader(s.device, kHudShaderWGSL);
    WGPUVertexAttribute hudAttrs[2]{};
    hudAttrs[0] = {WGPUVertexFormat_Float32x4, 0, 0};
    hudAttrs[1] = {WGPUVertexFormat_Float32x4, 16, 1};
    WGPUVertexBufferLayout hudVbLayout{sizeof(HudBox), WGPUVertexStepMode_Instance, 2, hudAttrs};

    WGPUBlendState blend{};
    blend.color = {WGPUBlendOperation_Add, WGPUBlendFactor_SrcAlpha, WGPUBlendFactor_OneMinusSrcAlpha};
    blend.alpha = {WGPUBlendOperation_Add, WGPUBlendFactor_One, WGPUBlendFactor_OneMinusSrcAlpha};
    WGPUColorTargetState hudTarget{};
    hudTarget.format = s.surfaceFormat;
    hudTarget.blend = &blend;
    hudTarget.writeMask = WGPUColorWriteMask_All;

    WGPUFragmentState hudFrag{};
    hudFrag.module = hudMod;
    hudFrag.entryPoint = {"fs_hud", 6};
    hudFrag.targetCount = 1;
    hudFrag.targets = &hudTarget;

    WGPURenderPipelineDescriptor hpDesc{};
    hpDesc.layout = hudLayout;
    hpDesc.vertex.module = hudMod;
    hpDesc.vertex.entryPoint = {"vs_hud", 6};
    hpDesc.vertex.bufferCount = 1;
    hpDesc.vertex.buffers = &hudVbLayout;
    hpDesc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    hpDesc.multisample.count = 1;
    hpDesc.multisample.mask = 0xFFFFFFFFu;
    hpDesc.fragment = &hudFrag;
    s.hudPipeline = wgpuDeviceCreateRenderPipeline(s.device, &hpDesc);

    s.spheres.reserve(kMaxSpheres);
    resetTrail(s);
    s.ready = true;
    return true;
}

static void addPixelBox(AppState& s, float px, float py, float pw, float ph,
                        float r, float g, float b, float a) {
    if (s.hudBoxes.size() >= kMaxHudBoxes) return;
    float w = static_cast<float>(std::max(1u, s.width));
    float h = static_cast<float>(std::max(1u, s.height));
    float x0 = (px / w) * 2.0f - 1.0f;
    float x1 = ((px + pw) / w) * 2.0f - 1.0f;
    float y0 = 1.0f - ((py + ph) / h) * 2.0f;
    float y1 = 1.0f - (py / h) * 2.0f;
    s.hudBoxes.push_back({{x0, y0, x1, y1}, {r, g, b, a}});
}

static void buildHud(AppState& s) {
    s.hudBoxes.clear();
    float unit = std::max(4.0f, std::min(s.width, s.height) * 0.0085f);
    std::string countStr = std::to_string(s.spheres.size());

    // Top-left dark badge + bright white bitmap digits
    float padX = unit * 3.0f;
    float padY = unit * 5.0f;
    float digitW = unit * 5.0f;
    float gap = unit * 1.5f;
    float bgW = countStr.size() * (digitW + gap) + unit * 3.0f;
    float bgH = unit * 9.5f;
    addPixelBox(s, padX, padY, bgW, bgH, 0.04f, 0.07f, 0.14f, 0.80f);

    float curX = padX + unit * 2.0f;
    float curY = padY + unit * 1.3f;
    for (char ch : countStr) {
        int d = ch - '0';
        if (d < 0 || d > 9) continue;
        for (int row = 0; row < 7; ++row) {
            for (int col = 0; col < 5; ++col) {
                if ((kDigitFont[d][row] >> (4 - col)) & 1) {
                    addPixelBox(s, curX + col * unit, curY + row * unit,
                                unit * 0.95f, unit * 0.95f, 0.35f, 0.98f, 0.72f, 1.0f);
                }
            }
        }
        curX += digitW + gap;
    }

    // Bottom-left virtual joystick pad and knob
    float padR = std::min(s.width, s.height) * 0.14f;
    addPixelBox(s, s.joyBaseX - padR, s.joyBaseY - padR, padR * 2.0f, padR * 2.0f,
                1.0f, 1.0f, 1.0f, 0.16f);
    float knobR = padR * 0.36f;
    float kx = s.joyBaseX + s.joyX * padR * 0.72f;
    float ky = s.joyBaseY + s.joyY * padR * 0.72f;
    addPixelBox(s, kx - knobR, ky - knobR, knobR * 2.0f, knobR * 2.0f,
                0.25f, 0.85f, 1.0f, 0.85f);

    if (!s.hudBoxes.empty()) {
        wgpuQueueWriteBuffer(s.queue, s.hudBuf, 0, s.hudBoxes.data(),
                             s.hudBoxes.size() * sizeof(HudBox));
    }
}

static void stepAndRender(AppState& s) {
    if (!s.ready || !s.surface) return;
    // Move snake head continuously while joystick is pushed
    float mag = std::sqrt(s.joyX * s.joyX + s.joyY * s.joyY);
    if (mag > 0.05f) {
        const float speed = 0.28f;
        s.headPos.x += s.joyX * speed;
        s.headPos.z += s.joyY * speed;

        // Update head sphere (index 0)
        s.spheres[0].posRadius[0] = s.headPos.x;
        s.spheres[0].posRadius[1] = s.headPos.y;
        s.spheres[0].posRadius[2] = s.headPos.z;
        wgpuQueueWriteBuffer(s.queue, s.instanceBuf, 0, &s.spheres[0], sizeof(SphereInstance));

        // Leave trail copies continuously along path
        float dx = s.headPos.x - s.lastSpawnPos.x;
        float dz = s.headPos.z - s.lastSpawnPos.z;
        float dist = std::sqrt(dx * dx + dz * dz);
        const float spacing = 0.38f;
        while (dist >= spacing && s.spheres.size() < kMaxSpheres) {
            float t = spacing / dist;
            s.lastSpawnPos.x += dx * t;
            s.lastSpawnPos.z += dz * t;

            SphereInstance inst{};
            inst.posRadius[0] = s.lastSpawnPos.x;
            inst.posRadius[1] = 0.45f;
            inst.posRadius[2] = s.lastSpawnPos.z;
            inst.posRadius[3] = 0.45f;
            uint32_t newIdx = static_cast<uint32_t>(s.spheres.size());
            pushColor(newIdx, inst.color);
            s.spheres.push_back(inst);

            uint64_t offset = static_cast<uint64_t>(newIdx) * sizeof(SphereInstance);
            wgpuQueueWriteBuffer(s.queue, s.instanceBuf, offset, &inst, sizeof(SphereInstance));

            dx = s.headPos.x - s.lastSpawnPos.x;
            dz = s.headPos.z - s.lastSpawnPos.z;
            dist = std::sqrt(dx * dx + dz * dz);
        }
    }

    float aspect = static_cast<float>(std::max(1u, s.width)) /
                   static_cast<float>(std::max(1u, s.height));
    Vec3 eye{s.headPos.x, 19.0f, s.headPos.z + 17.0f};
    Mat4 proj = perspectiveZO(50.0f * kPi / 180.0f, aspect, 0.2f, 400.0f);
    Mat4 view = lookAtRH(eye, s.headPos, {0.0f, 1.0f, 0.0f});
    SceneUniforms u{};
    u.viewProj = mulMat4(proj, view);
    u.headPos[0] = s.headPos.x;
    u.headPos[1] = s.headPos.y;
    u.headPos[2] = s.headPos.z;
    wgpuQueueWriteBuffer(s.queue, s.uniformBuf, 0, &u, sizeof(u));

    buildHud(s);

    WGPUSurfaceTexture st{};
    wgpuSurfaceGetCurrentTexture(s.surface, &st);
    if (st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
        st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
        if (st.texture) wgpuTextureRelease(st.texture);
        return;
    }

    WGPUTextureView viewTarget = wgpuTextureCreateView(st.texture, nullptr);
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(s.device, nullptr);

    WGPURenderPassColorAttachment ca{};
    ca.view = viewTarget;
    ca.loadOp = WGPULoadOp_Clear;
    ca.storeOp = WGPUStoreOp_Store;
    ca.clearValue = {0.04, 0.08, 0.16, 1.0};

    WGPURenderPassDepthStencilAttachment da{};
    da.view = s.depthView;
    da.depthLoadOp = WGPULoadOp_Clear;
    da.depthStoreOp = WGPUStoreOp_Store;
    da.depthClearValue = 1.0f;

    WGPURenderPassDescriptor rpDesc{};
    rpDesc.colorAttachmentCount = 1;
    rpDesc.colorAttachments = &ca;
    rpDesc.depthStencilAttachment = &da;

    WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpDesc);
    wgpuRenderPassEncoderSetPipeline(rp, s.spherePipeline);
    wgpuRenderPassEncoderSetBindGroup(rp, 0, s.bindGroup, 0, nullptr);
    wgpuRenderPassEncoderSetVertexBuffer(rp, 0, s.vertexBuf, 0, WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderSetVertexBuffer(rp, 1, s.instanceBuf, 0,
                                         s.spheres.size() * sizeof(SphereInstance));
    wgpuRenderPassEncoderSetIndexBuffer(rp, s.indexBuf, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderDrawIndexed(rp, s.indexCount, static_cast<uint32_t>(s.spheres.size()), 0, 0, 0);
    wgpuRenderPassEncoderEnd(rp);
    wgpuRenderPassEncoderRelease(rp);

    // Draw top-left counter and joystick overlay
    WGPURenderPassColorAttachment hudCa{};
    hudCa.view = viewTarget;
    hudCa.loadOp = WGPULoadOp_Load;
    hudCa.storeOp = WGPUStoreOp_Store;
    WGPURenderPassDescriptor hudRpDesc{};
    hudRpDesc.colorAttachmentCount = 1;
    hudRpDesc.colorAttachments = &hudCa;

    WGPURenderPassEncoder hudRp = wgpuCommandEncoderBeginRenderPass(enc, &hudRpDesc);
    if (!s.hudBoxes.empty()) {
        wgpuRenderPassEncoderSetPipeline(hudRp, s.hudPipeline);
        wgpuRenderPassEncoderSetVertexBuffer(hudRp, 0, s.hudBuf, 0,
                                             s.hudBoxes.size() * sizeof(HudBox));
        wgpuRenderPassEncoderDraw(hudRp, 6, static_cast<uint32_t>(s.hudBoxes.size()), 0, 0);
    }
    wgpuRenderPassEncoderEnd(hudRp);
    wgpuRenderPassEncoderRelease(hudRp);

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
    wgpuQueueSubmit(s.queue, 1, &cmd);
    wgpuSurfacePresent(s.surface);

    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
    wgpuTextureViewRelease(viewTarget);
    wgpuTextureRelease(st.texture);
}

static int32_t handleInput(android_app* app, AInputEvent* event) {
    auto* s = static_cast<AppState*>(app->userData);
    if (!s || AInputEvent_getType(event) != AINPUT_EVENT_TYPE_MOTION) return 0;

    int32_t action = AMotionEvent_getAction(event);
    int32_t masked = action & AMOTION_EVENT_ACTION_MASK;
    int32_t pIdx = (action & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >>
                   AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    float maxR = std::max(40.0f, std::min(s->width, s->height) * 0.14f);

    if (masked == AMOTION_EVENT_ACTION_DOWN || masked == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        float x = AMotionEvent_getX(event, pIdx);
        float y = AMotionEvent_getY(event, pIdx);
        // Tap top-right corner to reset counter back to 1
        if (x > s->width * 0.80f && y < s->height * 0.16f && s->ready) {
            resetTrail(*s);
            return 1;
        }
        if (s->joyPointerId == -1) {
            s->joyPointerId = AMotionEvent_getPointerId(event, pIdx);
            s->joyBaseX = x;
            s->joyBaseY = y;
            s->joyX = 0.0f;
            s->joyY = 0.0f;
        }
        return 1;
    }

    if (masked == AMOTION_EVENT_ACTION_MOVE) {
        size_t count = AMotionEvent_getPointerCount(event);
        for (size_t i = 0; i < count; ++i) {
            if (AMotionEvent_getPointerId(event, i) == s->joyPointerId) {
                float dx = (AMotionEvent_getX(event, i) - s->joyBaseX) / maxR;
                float dy = (AMotionEvent_getY(event, i) - s->joyBaseY) / maxR;
                float len = std::sqrt(dx * dx + dy * dy);
                if (len > 1.0f) { dx /= len; dy /= len; }
                s->joyX = dx;
                s->joyY = dy;
                break;
            }
        }
        return 1;
    }

    if (masked == AMOTION_EVENT_ACTION_UP ||
        masked == AMOTION_EVENT_ACTION_POINTER_UP ||
        masked == AMOTION_EVENT_ACTION_CANCEL) {
        int32_t pid = AMotionEvent_getPointerId(event, pIdx);
        if (pid == s->joyPointerId || masked == AMOTION_EVENT_ACTION_CANCEL) {
            s->joyPointerId = -1;
            s->joyX = 0.0f;
            s->joyY = 0.0f;
            s->joyBaseX = s->width * 0.20f;
            s->joyBaseY = s->height * 0.78f;
        }
        return 1;
    }
    return 0;
}

static void handleCmd(android_app* app, int32_t cmd) {
    auto* s = static_cast<AppState*>(app->userData);
    if (!s) return;
    if (cmd == APP_CMD_INIT_WINDOW && app->window && !s->ready) {
        initGraphics(*s, app->window);
    } else if (cmd == APP_CMD_TERM_WINDOW) {
        s->ready = false;
    }
}

} // namespace

void android_main(android_app* app) {
    AppState state{};
    state.app = app;
    app->userData = &state;
    app->onAppCmd = handleCmd;
    app->onInputEvent = handleInput;

    while (true) {
        int events = 0;
        android_poll_source* source = nullptr;
        while (ALooper_pollOnce(state.ready ? 0 : -1, nullptr, &events,
                              reinterpret_cast<void**>(&source)) >= 0) {
            if (source) source->process(app, source);
            if (app->destroyRequested) return;
        }
        if (state.ready) {
            stepAndRender(state);
        }
    }
}
