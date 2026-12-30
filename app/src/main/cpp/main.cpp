#include <android/input.h>
#include <android/native_window.h>
#include <android_native_app_glue.h>
#include <webgpu/webgpu.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kMaxSpheres = 65536, kMaxHud = 160;
constexpr int kStacks = 8, kSlices = 12;
constexpr float kPi = 3.14159265f;

struct Vec3 { float x, y, z; };
struct Mat4 { float m[16]; };
struct Vertex { float pos[3], nrm[3]; };
struct Inst { float pr[4], col[4]; };
struct HudBox { float rect[4], col[4]; };
struct Uniforms { Mat4 vp; float pad[4]; };

static const uint8_t kDigits[10][7] = {
    {14,17,19,21,25,17,14},{4,12,4,4,4,4,14},{14,17,1,6,8,16,31},{30,1,1,14,1,1,30},{2,6,10,18,31,2,2},
    {31,16,30,1,1,17,14},{6,8,16,30,17,17,14},{31,1,2,4,8,8,8},{14,17,17,14,17,17,14},{14,17,17,15,1,2,12}
};

static const char* kSphereWGSL = R"(
struct U { vp : mat4x4<f32>, pad : vec4<f32>, };
@group(0) @binding(0) var<uniform> u : U;
struct VO { @builtin(position) p : vec4<f32>, @location(0) n : vec3<f32>, @location(1) c : vec3<f32>, };
@vertex fn vs_main(@location(0) pos:vec3<f32>, @location(1) nrm:vec3<f32>,
                   @location(2) pr:vec4<f32>, @location(3) col:vec4<f32>) -> VO {
    var o : VO;
    o.p = u.vp * vec4<f32>(pr.xyz + pos * pr.w, 1.0);
    o.n = nrm; o.c = col.rgb; return o;
}
@fragment fn fs_main(i : VO) -> @location(0) vec4<f32> {
    let d = max(dot(normalize(i.n), normalize(vec3<f32>(0.45, 0.85, 0.35))), 0.22);
    return vec4<f32>(i.c * d, 1.0);
})";

static const char* kHudWGSL = R"(
struct VO { @builtin(position) p : vec4<f32>, @location(0) c : vec4<f32>, };
@vertex fn vs_hud(@builtin(vertex_index) vid:u32, @location(0) r:vec4<f32>, @location(1) c:vec4<f32>) -> VO {
    var q = vec2<f32>(r.x, r.y);
    switch (vid) {
        case 0u: { q = vec2<f32>(r.x, r.y); }
        case 1u: { q = vec2<f32>(r.z, r.y); }
        case 2u: { q = vec2<f32>(r.z, r.w); }
        case 3u: { q = vec2<f32>(r.x, r.y); }
        case 4u: { q = vec2<f32>(r.z, r.w); }
        default: { q = vec2<f32>(r.x, r.w); }
    }
    var o : VO; o.p = vec4<f32>(q, 0.0, 1.0); o.c = c; return o;
}
@fragment fn fs_hud(i : VO) -> @location(0) vec4<f32> { return i.c; })";

static Vec3 norm(Vec3 v) {
    float l = std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
    return l < 1e-6f ? Vec3{0,1,0} : Vec3{v.x/l, v.y/l, v.z/l};
}
static Vec3 cross3(Vec3 a, Vec3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
static float dot3(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }

static Mat4 makeViewProj(Vec3 eye, Vec3 center, float aspect) {
    float f = 1.0f / std::tan(25.0f * kPi / 180.0f), zn = 0.2f, zf = 400.0f;
    Mat4 p{}; p.m[0]=f/aspect; p.m[5]=f; p.m[10]=zf/(zn-zf); p.m[11]=-1.0f; p.m[14]=(zf*zn)/(zn-zf);
    Vec3 fwd = norm({center.x-eye.x, center.y-eye.y, center.z-eye.z});
    Vec3 s = norm(cross3(fwd, {0,1,0})), u = cross3(s, fwd);
    Mat4 v{};
    v.m[0]=s.x; v.m[4]=s.y; v.m[8]=s.z; v.m[12]=-dot3(s,eye);
    v.m[1]=u.x; v.m[5]=u.y; v.m[9]=u.z; v.m[13]=-dot3(u,eye);
    v.m[2]=-fwd.x; v.m[6]=-fwd.y; v.m[10]=-fwd.z; v.m[14]=dot3(fwd,eye); v.m[15]=1.0f;
    Mat4 r{};
    for (int c=0;c<4;++c) for (int row=0;row<4;++row) for (int k=0;k<4;++k)
        r.m[c*4+row] += p.m[k*4+row] * v.m[c*4+k];
    return r;
}

struct App {
    WGPUInstance inst = nullptr; WGPUSurface surf = nullptr;
    WGPUAdapter adapter = nullptr; WGPUDevice dev = nullptr; WGPUQueue q = nullptr;
    WGPUTextureFormat fmt = WGPUTextureFormat_RGBA8Unorm;
    WGPUTexture depthTex = nullptr; WGPUTextureView depthView = nullptr;
    WGPURenderPipeline spPipe = nullptr, hudPipe = nullptr;
    WGPUBindGroup bg = nullptr;
    WGPUBuffer uBuf = nullptr, vBuf = nullptr, iBuf = nullptr, instBuf = nullptr, hudBuf = nullptr;
    uint32_t idxCount = 0, w = 1, h = 1;
    bool ready = false;
    int32_t ptrId = -1;
    float baseX = 0, baseY = 0, jx = 0, jy = 0;
    Vec3 head{0, 0.55f, 0}, last{0, 0.55f, 0};
    std::vector<Inst> spheres;
    std::vector<HudBox> hud;
};

static WGPUShaderModule shader(WGPUDevice d, const char* code) {
    WGPUShaderSourceWGSL w{}; w.chain.sType = WGPUSType_ShaderSourceWGSL; w.code = {code, WGPU_STRLEN};
    WGPUShaderModuleDescriptor m{}; m.nextInChain = &w.chain;
    return wgpuDeviceCreateShaderModule(d, &m);
}

static void rainbow(uint32_t i, float o[4]) {
    float h = std::fmod(i * 0.02f, 6.0f), x = 1.0f - std::fabs(std::fmod(h, 2.0f) - 1.0f);
    float r=0, g=0, b=0;
    if (h<1){r=1;g=x;} else if (h<2){r=x;g=1;} else if (h<3){g=1;b=x;}
    else if (h<4){g=x;b=1;} else if (h<5){r=x;b=1;} else {r=1;b=x;}
    o[0]=r; o[1]=g; o[2]=b; o[3]=1.0f;
}

static void resetAll(App& a) {
    a.head = a.last = {0, 0.55f, 0};
    a.spheres.assign(1, {{0, 0.55f, 0, 0.65f}, {1.0f, 0.92f, 0.25f, 1.0f}});
    if (a.q && a.instBuf) wgpuQueueWriteBuffer(a.q, a.instBuf, 0, a.spheres.data(), sizeof(Inst));
}

static void initGfx(App& a, ANativeWindow* win) {
    a.w = std::max(1, ANativeWindow_getWidth(win));
    a.h = std::max(1, ANativeWindow_getHeight(win));
    a.baseX = a.w * 0.22f; a.baseY = a.h * 0.80f;
    if (!a.inst) { WGPUInstanceDescriptor id{}; a.inst = wgpuCreateInstance(&id); }
    WGPUSurfaceSourceAndroidNativeWindow src{}; src.chain.sType = WGPUSType_SurfaceSourceAndroidNativeWindow; src.window = win;
    WGPUSurfaceDescriptor sd{}; sd.nextInChain = &src.chain;
    a.surf = wgpuInstanceCreateSurface(a.inst, &sd);
    if (!a.surf) return;
    if (!a.adapter) {
        WGPURequestAdapterOptions ao{}; ao.compatibleSurface = a.surf; ao.powerPreference = WGPUPowerPreference_HighPerformance;
        WGPURequestAdapterCallbackInfo ac{}; ac.mode = WGPUCallbackMode_AllowSpontaneous; ac.userdata1 = &a;
        ac.callback = [](WGPURequestAdapterStatus st, WGPUAdapter ad, WGPUStringView, void* u, void*) {
            if (st == WGPURequestAdapterStatus_Success) static_cast<App*>(u)->adapter = ad;
        };
        wgpuInstanceRequestAdapter(a.inst, &ao, ac);
        if (!a.adapter) return;
    }
    if (!a.dev) {
        WGPUDeviceDescriptor dd{};
        dd.uncapturedErrorCallbackInfo.callback = [](WGPUDevice const*, WGPUErrorType, WGPUStringView, void*, void*) {};
        dd.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
        dd.deviceLostCallbackInfo.callback = [](WGPUDevice const*, WGPUDeviceLostReason, WGPUStringView, void*, void*) {};
        WGPURequestDeviceCallbackInfo dc{}; dc.mode = WGPUCallbackMode_AllowSpontaneous; dc.userdata1 = &a;
        dc.callback = [](WGPURequestDeviceStatus st, WGPUDevice dv, WGPUStringView, void* u, void*) {
            if (st == WGPURequestDeviceStatus_Success) static_cast<App*>(u)->dev = dv;
        };
        wgpuAdapterRequestDevice(a.adapter, &dd, dc);
        if (!a.dev) return;
        a.q = wgpuDeviceGetQueue(a.dev);
    }
    WGPUSurfaceCapabilities caps{}; wgpuSurfaceGetCapabilities(a.surf, a.adapter, &caps);
    if (caps.formatCount > 0 && caps.formats) a.fmt = caps.formats[0];
    WGPUSurfaceConfiguration cfg{};
    cfg.device = a.dev; cfg.format = a.fmt; cfg.usage = WGPUTextureUsage_RenderAttachment;
    cfg.width = a.w; cfg.height = a.h; cfg.presentMode = WGPUPresentMode_Fifo; cfg.alphaMode = WGPUCompositeAlphaMode_Auto;
    wgpuSurfaceConfigure(a.surf, &cfg);
    if (a.depthView) wgpuTextureViewRelease(a.depthView);
    if (a.depthTex) wgpuTextureRelease(a.depthTex);
    WGPUTextureDescriptor td{}; td.usage = WGPUTextureUsage_RenderAttachment; td.dimension = WGPUTextureDimension_2D;
    td.size = {a.w, a.h, 1}; td.format = WGPUTextureFormat_Depth32Float; td.mipLevelCount = 1; td.sampleCount = 1;
    a.depthTex = wgpuDeviceCreateTexture(a.dev, &td);
    a.depthView = wgpuTextureCreateView(a.depthTex, nullptr);

    if (!a.spPipe) {
        std::vector<Vertex> vs; std::vector<uint32_t> ix;
        for (int i=0;i<=kStacks;++i) {
            float phi = i * kPi / kStacks;
            for (int j=0;j<=kSlices;++j) {
                float th = j * 2.0f * kPi / kSlices;
                float x = std::sin(phi)*std::cos(th), y = std::cos(phi), z = std::sin(phi)*std::sin(th);
                vs.push_back({{x,y,z},{x,y,z}});
            }
        }
        for (int i=0;i<kStacks;++i) for (int j=0;j<kSlices;++j) {
            uint32_t p0 = i*(kSlices+1)+j, p1 = p0+kSlices+1;
            ix.insert(ix.end(), {p0, p1, p0+1, p1, p1+1, p0+1});
        }
        a.idxCount = static_cast<uint32_t>(ix.size());
        auto mkBuf = [&](uint64_t sz, WGPUBufferUsage u, const void* d) {
            WGPUBufferDescriptor bd{}; bd.size = sz; bd.usage = u;
            WGPUBuffer b = wgpuDeviceCreateBuffer(a.dev, &bd);
            if (d) wgpuQueueWriteBuffer(a.q, b, 0, d, sz);
            return b;
        };
        a.vBuf = mkBuf(vs.size()*sizeof(Vertex), WGPUBufferUsage_Vertex|WGPUBufferUsage_CopyDst, vs.data());
        a.iBuf = mkBuf(ix.size()*sizeof(uint32_t), WGPUBufferUsage_Index|WGPUBufferUsage_CopyDst, ix.data());
        a.instBuf = mkBuf(uint64_t(kMaxSpheres)*sizeof(Inst), WGPUBufferUsage_Vertex|WGPUBufferUsage_CopyDst, nullptr);
        a.hudBuf = mkBuf(uint64_t(kMaxHud)*sizeof(HudBox), WGPUBufferUsage_Vertex|WGPUBufferUsage_CopyDst, nullptr);
        a.uBuf = mkBuf(sizeof(Uniforms), WGPUBufferUsage_Uniform|WGPUBufferUsage_CopyDst, nullptr);

        WGPUBindGroupLayoutEntry le{}; le.binding = 0; le.visibility = WGPUShaderStage_Vertex;
        le.buffer.type = WGPUBufferBindingType_Uniform; le.buffer.minBindingSize = sizeof(Uniforms);
        WGPUBindGroupLayoutDescriptor ld{}; ld.entryCount = 1; ld.entries = &le;
        WGPUBindGroupLayout bgl = wgpuDeviceCreateBindGroupLayout(a.dev, &ld);
        WGPUBindGroupEntry be{}; be.binding = 0; be.buffer = a.uBuf; be.size = sizeof(Uniforms);
        WGPUBindGroupDescriptor bgd{}; bgd.layout = bgl; bgd.entryCount = 1; bgd.entries = &be;
        a.bg = wgpuDeviceCreateBindGroup(a.dev, &bgd);
        WGPUPipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = 1; pld.bindGroupLayouts = &bgl;
        WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(a.dev, &pld);

        WGPUShaderModule sm = shader(a.dev, kSphereWGSL);
        WGPUVertexAttribute va[2]{}, ia[2]{};
        va[0].format = WGPUVertexFormat_Float32x3; va[0].shaderLocation = 0;
        va[1].format = WGPUVertexFormat_Float32x3; va[1].offset = 12; va[1].shaderLocation = 1;
        ia[0].format = WGPUVertexFormat_Float32x4; ia[0].shaderLocation = 2;
        ia[1].format = WGPUVertexFormat_Float32x4; ia[1].offset = 16; ia[1].shaderLocation = 3;
        WGPUVertexBufferLayout vbl[2]{};
        vbl[0].stepMode = WGPUVertexStepMode_Vertex; vbl[0].arrayStride = sizeof(Vertex); vbl[0].attributeCount = 2; vbl[0].attributes = va;
        vbl[1].stepMode = WGPUVertexStepMode_Instance; vbl[1].arrayStride = sizeof(Inst); vbl[1].attributeCount = 2; vbl[1].attributes = ia;
        WGPUColorTargetState ct{}; ct.format = a.fmt; ct.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState fs{}; fs.module = sm; fs.entryPoint = {"fs_main", WGPU_STRLEN}; fs.targetCount = 1; fs.targets = &ct;
        WGPUDepthStencilState ds{}; ds.format = WGPUTextureFormat_Depth32Float;
        ds.depthWriteEnabled = WGPUOptionalBool_True; ds.depthCompare = WGPUCompareFunction_Less;
        ds.stencilFront = {WGPUCompareFunction_Always, WGPUStencilOperation_Keep, WGPUStencilOperation_Keep, WGPUStencilOperation_Keep};
        ds.stencilBack = ds.stencilFront; ds.stencilReadMask = ds.stencilWriteMask = 0xFFFFFFFFu;
        WGPURenderPipelineDescriptor sp{}; sp.layout = pl;
        sp.vertex = {nullptr, sm, {"vs_main", WGPU_STRLEN}, 0, nullptr, 2, vbl};
        sp.primitive.topology = WGPUPrimitiveTopology_TriangleList; sp.primitive.frontFace = WGPUFrontFace_CCW;
        sp.depthStencil = &ds; sp.multisample = {nullptr, 1, 0xFFFFFFFFu, false}; sp.fragment = &fs;
        a.spPipe = wgpuDeviceCreateRenderPipeline(a.dev, &sp);

        WGPUPipelineLayoutDescriptor hpld{};
        WGPUShaderModule hm = shader(a.dev, kHudWGSL);
        WGPUVertexAttribute ha[2]{};
        ha[0].format = WGPUVertexFormat_Float32x4; ha[0].shaderLocation = 0;
        ha[1].format = WGPUVertexFormat_Float32x4; ha[1].offset = 16; ha[1].shaderLocation = 1;
        WGPUVertexBufferLayout hbl{}; hbl.stepMode = WGPUVertexStepMode_Instance; hbl.arrayStride = sizeof(HudBox); hbl.attributeCount = 2; hbl.attributes = ha;
        WGPUBlendState bl{{WGPUBlendOperation_Add, WGPUBlendFactor_SrcAlpha, WGPUBlendFactor_OneMinusSrcAlpha},
                          {WGPUBlendOperation_Add, WGPUBlendFactor_One, WGPUBlendFactor_OneMinusSrcAlpha}};
        WGPUColorTargetState hct{}; hct.format = a.fmt; hct.blend = &bl; hct.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState hfs{}; hfs.module = hm; hfs.entryPoint = {"fs_hud", WGPU_STRLEN}; hfs.targetCount = 1; hfs.targets = &hct;
        WGPURenderPipelineDescriptor hp{}; hp.layout = wgpuDeviceCreatePipelineLayout(a.dev, &hpld);
        hp.vertex = {nullptr, hm, {"vs_hud", WGPU_STRLEN}, 0, nullptr, 1, &hbl};
        hp.primitive.topology = WGPUPrimitiveTopology_TriangleList; hp.primitive.frontFace = WGPUFrontFace_CCW;
        hp.multisample = {nullptr, 1, 0xFFFFFFFFu, false}; hp.fragment = &hfs;
        a.hudPipe = wgpuDeviceCreateRenderPipeline(a.dev, &hp);

        a.spheres.reserve(kMaxSpheres);
        resetAll(a);
    }
    a.ready = true;
}

static void box(App& a, float x, float y, float bw, float bh, float r, float g, float b, float al) {
    if (a.hud.size() >= kMaxHud) return;
    a.hud.push_back({{(x/a.w)*2-1, 1-((y+bh)/a.h)*2, ((x+bw)/a.w)*2-1, 1-(y/a.h)*2}, {r,g,b,al}});
}

static void frame(App& a) {
    if (!a.ready || !a.surf || a.spheres.empty()) return;
    if (a.jx*a.jx + a.jy*a.jy > 0.0025f) {
        a.head.x += a.jx * 0.28f; a.head.z += a.jy * 0.28f;
        a.spheres[0].pr[0] = a.head.x; a.spheres[0].pr[2] = a.head.z;
        wgpuQueueWriteBuffer(a.q, a.instBuf, 0, &a.spheres[0], sizeof(Inst));
        float dx = a.head.x - a.last.x, dz = a.head.z - a.last.z, d = std::sqrt(dx*dx + dz*dz);
        while (d >= 0.38f && a.spheres.size() < kMaxSpheres) {
            a.last.x += dx * (0.38f / d); a.last.z += dz * (0.38f / d);
            Inst in{{a.last.x, 0.45f, a.last.z, 0.45f}, {}};
            uint32_t id = static_cast<uint32_t>(a.spheres.size());
            rainbow(id, in.col); a.spheres.push_back(in);
            wgpuQueueWriteBuffer(a.q, a.instBuf, uint64_t(id)*sizeof(Inst), &in, sizeof(Inst));
            dx = a.head.x - a.last.x; dz = a.head.z - a.last.z; d = std::sqrt(dx*dx + dz*dz);
        }
    }
    Uniforms u{makeViewProj({a.head.x, 19.0f, a.head.z + 17.0f}, a.head, float(a.w)/float(a.h)), {}};
    wgpuQueueWriteBuffer(a.q, a.uBuf, 0, &u, sizeof(u));

    a.hud.clear();
    float s = std::max(5.0f, std::min(a.w, a.h) * 0.009f);
    std::string txt = std::to_string(a.spheres.size());
    box(a, s*3, s*8, txt.size()*s*6.5f + s*3, s*9.5f, 0.04f, 0.07f, 0.14f, 0.85f);
    for (size_t k=0; k<txt.size(); ++k) for (int r=0;r<7;++r) for (int c=0;c<5;++c)
        if ((kDigits[txt[k]-'0'][r] >> (4-c)) & 1)
            box(a, s*5 + k*s*6.5f + c*s, s*9.3f + r*s, s*0.95f, s*0.95f, 0.35f, 0.98f, 0.72f, 1.0f);
    float pr = std::min(a.w, a.h) * 0.14f, kr = pr * 0.36f;
    box(a, a.baseX-pr, a.baseY-pr, pr*2, pr*2, 1, 1, 1, 0.18f);
    box(a, a.baseX+a.jx*pr*0.72f-kr, a.baseY+a.jy*pr*0.72f-kr, kr*2, kr*2, 0.25f, 0.85f, 1.0f, 0.88f);
    wgpuQueueWriteBuffer(a.q, a.hudBuf, 0, a.hud.data(), a.hud.size()*sizeof(HudBox));

    WGPUSurfaceTexture st{}; wgpuSurfaceGetCurrentTexture(a.surf, &st);
    if (st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
        st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
        if (st.texture) wgpuTextureRelease(st.texture); return;
    }
    WGPUTextureView tv = wgpuTextureCreateView(st.texture, nullptr);
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(a.dev, nullptr);
    WGPURenderPassColorAttachment ca{}; ca.view = tv; ca.loadOp = WGPULoadOp_Clear; ca.storeOp = WGPUStoreOp_Store; ca.clearValue = {0.04, 0.09, 0.18, 1.0};
    WGPURenderPassDepthStencilAttachment da{}; da.view = a.depthView; da.depthLoadOp = WGPULoadOp_Clear; da.depthStoreOp = WGPUStoreOp_Store; da.depthClearValue = 1.0f;
    WGPURenderPassDescriptor rpd{}; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca; rpd.depthStencilAttachment = a.depthView ? &da : nullptr;
    WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
    if (a.spPipe && a.depthView) {
        wgpuRenderPassEncoderSetPipeline(rp, a.spPipe);
        wgpuRenderPassEncoderSetBindGroup(rp, 0, a.bg, 0, nullptr);
        wgpuRenderPassEncoderSetVertexBuffer(rp, 0, a.vBuf, 0, WGPU_WHOLE_SIZE);
        wgpuRenderPassEncoderSetVertexBuffer(rp, 1, a.instBuf, 0, a.spheres.size()*sizeof(Inst));
        wgpuRenderPassEncoderSetIndexBuffer(rp, a.iBuf, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
        wgpuRenderPassEncoderDrawIndexed(rp, a.idxCount, static_cast<uint32_t>(a.spheres.size()), 0, 0, 0);
    }
    wgpuRenderPassEncoderEnd(rp); wgpuRenderPassEncoderRelease(rp);
    if (a.hudPipe && !a.hud.empty()) {
        WGPURenderPassColorAttachment hca{}; hca.view = tv; hca.loadOp = WGPULoadOp_Load; hca.storeOp = WGPUStoreOp_Store;
        WGPURenderPassDescriptor hrpd{}; hrpd.colorAttachmentCount = 1; hrpd.colorAttachments = &hca;
        WGPURenderPassEncoder hrp = wgpuCommandEncoderBeginRenderPass(enc, &hrpd);
        wgpuRenderPassEncoderSetPipeline(hrp, a.hudPipe);
        wgpuRenderPassEncoderSetVertexBuffer(hrp, 0, a.hudBuf, 0, a.hud.size()*sizeof(HudBox));
        wgpuRenderPassEncoderDraw(hrp, 6, static_cast<uint32_t>(a.hud.size()), 0, 0);
        wgpuRenderPassEncoderEnd(hrp); wgpuRenderPassEncoderRelease(hrp);
    }
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
    wgpuQueueSubmit(a.q, 1, &cmd); wgpuSurfacePresent(a.surf);
    wgpuCommandBufferRelease(cmd); wgpuCommandEncoderRelease(enc); wgpuTextureViewRelease(tv); wgpuTextureRelease(st.texture);
}

static int32_t onInput(android_app* app, AInputEvent* ev) {
    auto* a = static_cast<App*>(app->userData);
    if (!a || AInputEvent_getType(ev) != AINPUT_EVENT_TYPE_MOTION) return 0;
    int32_t act = AMotionEvent_getAction(ev), m = act & AMOTION_EVENT_ACTION_MASK;
    int32_t pi = (act & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    float mr = std::max(40.0f, std::min(a->w, a->h) * 0.14f);
    if (m == AMOTION_EVENT_ACTION_DOWN || m == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        float x = AMotionEvent_getX(ev, pi), y = AMotionEvent_getY(ev, pi);
        if (x > a->w*0.78f && y < a->h*0.16f && a->ready) { resetAll(*a); return 1; }
        if (a->ptrId == -1) { a->ptrId = AMotionEvent_getPointerId(ev, pi); a->baseX = x; a->baseY = y; a->jx = a->jy = 0; }
        return 1;
    }
    if (m == AMOTION_EVENT_ACTION_MOVE) {
        for (size_t i=0; i<AMotionEvent_getPointerCount(ev); ++i)
            if (AMotionEvent_getPointerId(ev, i) == a->ptrId) {
                float dx = (AMotionEvent_getX(ev, i) - a->baseX)/mr, dy = (AMotionEvent_getY(ev, i) - a->baseY)/mr;
                float l = std::sqrt(dx*dx + dy*dy); if (l > 1.0f) { dx /= l; dy /= l; }
                a->jx = dx; a->jy = dy; break;
            }
        return 1;
    }
    if (m == AMOTION_EVENT_ACTION_UP || m == AMOTION_EVENT_ACTION_POINTER_UP || m == AMOTION_EVENT_ACTION_CANCEL) {
        if (AMotionEvent_getPointerId(ev, pi) == a->ptrId || m == AMOTION_EVENT_ACTION_CANCEL) {
            a->ptrId = -1; a->jx = a->jy = 0; a->baseX = a->w*0.22f; a->baseY = a->h*0.80f;
        }
        return 1;
    }
    return 0;
}

static void onCmd(android_app* app, int32_t cmd) {
    auto* a = static_cast<App*>(app->userData);
    if (cmd == APP_CMD_INIT_WINDOW && app->window) initGfx(*a, app->window);
    else if (cmd == APP_CMD_TERM_WINDOW) {
        a->ready = false;
                if (a->surf) { wgpuSurfaceRelease(a->surf); a->surf = nullptr; }
    }
}
} // namespace

void android_main(android_app* app) {
    App a{}; app->userData = &a; app->onAppCmd = onCmd; app->onInputEvent = onInput;
    while (true) {
        int ev = 0; android_poll_source* src = nullptr;
        while (ALooper_pollOnce(a.ready ? 0 : -1, nullptr, &ev, reinterpret_cast<void**>(&src)) >= 0) {
            if (src) src->process(app, src);
            if (app->destroyRequested) return;
        }
        if (a.ready) frame(a);
    }
}
