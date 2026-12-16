#include "VolumeRenderer.h"

#include "core/ShaderProgram.h"

#include <glad/glad.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <array>

namespace {

// Jedinice tekstura van opsega koje renderer koristi (materijali 0-6, sjene 7, IBL 8-11).
constexpr GLuint kFieldUnit = 12;
constexpr GLuint kSolidUnit = 13;
constexpr GLuint kLutUnit = 14;
constexpr GLuint kDepthUnit = 15;

// GL stanje koje Draw mijenja; renderer kesira svoje stanje (SubmissionContext), pa se sve vraca.
struct SavedGlState {
    GLboolean depthTest, depthMask, blend, cull;
    GLint cullMode, blendSrcRgb, blendDstRgb, blendSrcA, blendDstA, blendEqRgb, blendEqA;
    GLint program, vao, activeTex, depthFunc;
    GLint tex3d[2], tex2dLut, tex2dDepth;
    GLfloat lineWidth;

    void Save() {
        depthTest = glIsEnabled(GL_DEPTH_TEST);
        blend = glIsEnabled(GL_BLEND);
        cull = glIsEnabled(GL_CULL_FACE);
        glGetBooleanv(GL_DEPTH_WRITEMASK, &depthMask);
        glGetIntegerv(GL_DEPTH_FUNC, &depthFunc);
        glGetIntegerv(GL_CULL_FACE_MODE, &cullMode);
        glGetIntegerv(GL_BLEND_SRC_RGB, &blendSrcRgb);
        glGetIntegerv(GL_BLEND_DST_RGB, &blendDstRgb);
        glGetIntegerv(GL_BLEND_SRC_ALPHA, &blendSrcA);
        glGetIntegerv(GL_BLEND_DST_ALPHA, &blendDstA);
        glGetIntegerv(GL_BLEND_EQUATION_RGB, &blendEqRgb);
        glGetIntegerv(GL_BLEND_EQUATION_ALPHA, &blendEqA);
        glGetIntegerv(GL_CURRENT_PROGRAM, &program);
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao);
        glGetIntegerv(GL_ACTIVE_TEXTURE, &activeTex);
        glGetFloatv(GL_LINE_WIDTH, &lineWidth);
        glActiveTexture(GL_TEXTURE0 + kFieldUnit);
        glGetIntegerv(GL_TEXTURE_BINDING_3D, &tex3d[0]);
        glActiveTexture(GL_TEXTURE0 + kSolidUnit);
        glGetIntegerv(GL_TEXTURE_BINDING_3D, &tex3d[1]);
        glActiveTexture(GL_TEXTURE0 + kLutUnit);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &tex2dLut);
        glActiveTexture(GL_TEXTURE0 + kDepthUnit);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &tex2dDepth);
    }

    void Restore() const {
        auto set = [](GLenum cap, GLboolean on) { on ? glEnable(cap) : glDisable(cap); };
        set(GL_DEPTH_TEST, depthTest);
        set(GL_BLEND, blend);
        set(GL_CULL_FACE, cull);
        glDepthMask(depthMask);
        glDepthFunc(static_cast<GLenum>(depthFunc));
        glCullFace(static_cast<GLenum>(cullMode));
        glBlendFuncSeparate(blendSrcRgb, blendDstRgb, blendSrcA, blendDstA);
        glBlendEquationSeparate(blendEqRgb, blendEqA);
        glActiveTexture(GL_TEXTURE0 + kFieldUnit);
        glBindTexture(GL_TEXTURE_3D, static_cast<GLuint>(tex3d[0]));
        glActiveTexture(GL_TEXTURE0 + kSolidUnit);
        glBindTexture(GL_TEXTURE_3D, static_cast<GLuint>(tex3d[1]));
        glActiveTexture(GL_TEXTURE0 + kLutUnit);
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(tex2dLut));
        glActiveTexture(GL_TEXTURE0 + kDepthUnit);
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(tex2dDepth));
        glActiveTexture(static_cast<GLenum>(activeTex));
        glUseProgram(static_cast<GLuint>(program));
        glBindVertexArray(static_cast<GLuint>(vao));
        glLineWidth(lineWidth);
    }
};

GLuint MakePositionVao(const float* data, std::size_t floatCount, GLuint& vbo)
{
    GLuint vao = 0;
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(floatCount * sizeof(float)), data, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    return vao;
}

GLuint Make3DTexture()
{
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_3D, tex);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_3D, 0);
    return tex;
}

} // namespace

VolumeRenderer::VolumeRenderer() = default;

VolumeRenderer::~VolumeRenderer()
{
    if (m_fieldTex) glDeleteTextures(1, &m_fieldTex);
    if (m_solidTex) glDeleteTextures(1, &m_solidTex);
    if (m_cubeVbo) glDeleteBuffers(1, &m_cubeVbo);
    if (m_cubeVao) glDeleteVertexArrays(1, &m_cubeVao);
    if (m_edgeVbo) glDeleteBuffers(1, &m_edgeVbo);
    if (m_edgeVao) glDeleteVertexArrays(1, &m_edgeVao);
    if (m_lutTex) glDeleteTextures(1, &m_lutTex);
    if (m_waterLineVbo) glDeleteBuffers(1, &m_waterLineVbo);
    if (m_waterLineVao) glDeleteVertexArrays(1, &m_waterLineVao);
    if (m_depthTex) glDeleteTextures(1, &m_depthTex);
    if (m_depthFbo) glDeleteFramebuffers(1, &m_depthFbo);
}

bool VolumeRenderer::CopySceneDepth(int w, int h)
{
    GLint src = 0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &src);
    if (src == 0 || w <= 0 || h <= 0) return false;

    GLint prevActive = 0, prevTex = 0;
    glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActive);
    glActiveTexture(GL_TEXTURE0 + kDepthUnit);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex);
    if (!m_depthTex) {
        glGenTextures(1, &m_depthTex);
        glGenFramebuffers(1, &m_depthFbo);
    }
    if (w != m_depthW || h != m_depthH) {
        // Isti format kao depth renderbuffer HDR framebuffera (GL_DEPTH24_STENCIL8), da blit bude dozvoljen.
        glBindTexture(GL_TEXTURE_2D, m_depthTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, w, h, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_NONE);
        glBindFramebuffer(GL_FRAMEBUFFER, m_depthFbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, m_depthTex, 0);
        glDrawBuffer(GL_NONE);
        glReadBuffer(GL_NONE);
        m_depthW = w;
        m_depthH = h;
    }
    glBindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(src));
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, m_depthFbo);
    glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, static_cast<GLuint>(src));
    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex));
    glActiveTexture(static_cast<GLenum>(prevActive));
    return glGetError() == GL_NO_ERROR;
}

bool VolumeRenderer::Initialize()
{
    m_volumeShader = std::make_unique<ShaderProgram>("fluid-app/shaders/volume.vert", "fluid-app/shaders/volume.frag");
    m_lineShader = std::make_unique<ShaderProgram>("fluid-app/shaders/volume.vert", "fluid-app/shaders/line.frag");
    if (!m_volumeShader->IsValid() || !m_lineShader->IsValid()) {
        spdlog::error("[VolumeRenderer] Shaderi fluid-app/shaders/ nisu prevedeni (program se pokrece iz foldera renderer/?)");
        return false;
    }

    // Kocka [0,1]^3, 12 trouglova, vanjske strane CCW.
    const float p[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
    const int tri[36] = {
        0, 2, 1, 0, 3, 2,   // z = 0
        4, 5, 6, 4, 6, 7,   // z = 1
        0, 1, 5, 0, 5, 4,   // y = 0
        3, 7, 6, 3, 6, 2,   // y = 1
        0, 4, 7, 0, 7, 3,   // x = 0
        1, 2, 6, 1, 6, 5,   // x = 1
    };
    std::array<float, 36 * 3> cube{};
    for (int i = 0; i < 36; ++i)
        for (int a = 0; a < 3; ++a) cube[i * 3 + a] = p[tri[i]][a];
    m_cubeVao = MakePositionVao(cube.data(), cube.size(), m_cubeVbo);

    const int edges[24] = {0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7};
    std::array<float, 24 * 3> lines{};
    for (int i = 0; i < 24; ++i)
        for (int a = 0; a < 3; ++a) lines[i * 3 + a] = p[edges[i]][a];
    m_edgeVao = MakePositionVao(lines.data(), lines.size(), m_edgeVbo);

    m_fieldTex = Make3DTexture();
    m_solidTex = Make3DTexture();

    glGenTextures(1, &m_lutTex);
    glBindTexture(GL_TEXTURE_2D, m_lutTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    return true;
}

void VolumeRenderer::Upload(int n, const std::vector<float>& c, const std::vector<float>& theta,
                            const std::vector<std::uint8_t>& solid)
{
    const std::size_t cells = static_cast<std::size_t>(n) * n * n;
    if (c.size() != cells) return;

    m_rg.resize(cells * 2);
    const bool hasTheta = theta.size() == cells;
    for (std::size_t i = 0; i < cells; ++i) {
        m_rg[2 * i] = c[i];
        m_rg[2 * i + 1] = hasTheta ? theta[i] : 0.0f;
    }
    m_solid8.resize(cells);
    for (std::size_t i = 0; i < cells; ++i) m_solid8[i] = (i < solid.size() && solid[i]) ? 255 : 0;

    GLint prevActive = 0;
    glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActive);
    glActiveTexture(GL_TEXTURE0 + kFieldUnit);
    GLint prevBinding = 0;
    glGetIntegerv(GL_TEXTURE_BINDING_3D, &prevBinding);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    glBindTexture(GL_TEXTURE_3D, m_fieldTex);
    if (n != m_n)
        glTexImage3D(GL_TEXTURE_3D, 0, GL_RG16F, n, n, n, 0, GL_RG, GL_FLOAT, m_rg.data());
    else
        glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, n, n, n, GL_RG, GL_FLOAT, m_rg.data());

    glBindTexture(GL_TEXTURE_3D, m_solidTex);
    if (n != m_n)
        glTexImage3D(GL_TEXTURE_3D, 0, GL_R8, n, n, n, 0, GL_RED, GL_UNSIGNED_BYTE, m_solid8.data());
    else
        glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, n, n, n, GL_RED, GL_UNSIGNED_BYTE, m_solid8.data());

    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glBindTexture(GL_TEXTURE_3D, static_cast<GLuint>(prevBinding));
    glActiveTexture(static_cast<GLenum>(prevActive));
    m_n = n;
}

namespace {

constexpr int kLutSize = 256;

template <class Key, class Get>
auto Piecewise(const std::vector<Key>& keys, float x, Get get) -> decltype(get(keys.front()))
{
    if (keys.empty()) return decltype(get(keys.front())){};
    if (x <= keys.front().x) return get(keys.front());
    for (std::size_t i = 1; i < keys.size(); ++i) {
        if (x <= keys[i].x) {
            const float span = keys[i].x - keys[i - 1].x;
            const float w = span > 0.0f ? (x - keys[i - 1].x) / span : 1.0f;
            return get(keys[i - 1]) + (get(keys[i]) - get(keys[i - 1])) * w;
        }
    }
    return get(keys.back());
}

void FillLutRow(const TransferLayer& layer, float densityMul, float* row)
{
    for (int i = 0; i < kLutSize; ++i) {
        const float x = static_cast<float>(i) / (kLutSize - 1);
        const glm::vec3 rgb = Piecewise(layer.colors, x, [](const TransferLayer::ColorKey& k) { return k.rgb; });
        const float a = Piecewise(layer.opacity, x, [](const TransferLayer::AlphaKey& k) { return k.a; });
        row[4 * i + 0] = rgb.r;
        row[4 * i + 1] = rgb.g;
        row[4 * i + 2] = rgb.b;
        row[4 * i + 3] = std::clamp(a * densityMul, 0.0f, 0.999f);
    }
}

} // namespace

void VolumeRenderer::BuildLut(const VolumeStyle& style)
{
    std::vector<float> data(static_cast<std::size_t>(kLutSize) * 2 * 4);
    FillLutRow(style.smoke, style.densityMul, data.data());
    FillLutRow(style.fireLayer, style.densityMul, data.data() + kLutSize * 4);
    GLint prevActive = 0, prevBinding = 0;
    glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActive);
    glActiveTexture(GL_TEXTURE0 + kLutUnit);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevBinding);
    glBindTexture(GL_TEXTURE_2D, m_lutTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, kLutSize, 2, 0, GL_RGBA, GL_FLOAT, data.data());
    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevBinding));
    glActiveTexture(static_cast<GLenum>(prevActive));
    m_lutVersion = style.version;
}

void VolumeRenderer::Draw(const glm::mat4& view, const glm::mat4& proj, const glm::vec3& cameraWorld,
                          const glm::mat4& modelMatrix, const glm::vec3& lightDirWorld,
                          const glm::vec3& lightColor, const VolumeStyle& style)
{
    if (!m_volumeShader || m_n == 0) return;
    if (m_lutVersion != style.version) BuildLut(style);

    SavedGlState saved;
    saved.Save();

    GLint vp[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_VIEWPORT, vp);
    const bool haveDepth = CopySceneDepth(vp[2], vp[3]);

    const glm::mat4 invModel = glm::inverse(modelMatrix);
    const glm::vec3 camSim = glm::vec3(invModel * glm::vec4(cameraWorld, 1.0f));
    // Smjer prema svjetlu u prostoru simulacije (lightDirWorld pokazuje od svjetla prema sceni).
    const glm::vec3 toLightSim = glm::normalize(glm::vec3(invModel * glm::vec4(-lightDirWorld, 0.0f)));
    const glm::mat4 mvp = proj * view * modelMatrix;

    const bool cameraInside = camSim.x > 0.0f && camSim.x < 1.0f && camSim.y > 0.0f && camSim.y < 1.0f &&
                              camSim.z > 0.0f && camSim.z < 1.0f;

    // Ivice (i linija vode) u dva prolaza: zadnje prije dima, prednje poslije (line.frag bira po uPass).
    const auto drawLines = [&](int pass) {
        if (!style.showBox && style.waterLevel <= 0.0f) return;
        glDisable(GL_CULL_FACE);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LEQUAL);
        glDepthMask(GL_FALSE);
        glEnable(GL_BLEND);
        glBlendEquation(GL_FUNC_ADD);
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        m_lineShader->Bind();
        m_lineShader->SetUniform("uMVP", mvp);
        m_lineShader->SetUniform("uCamSim", camSim);
        m_lineShader->SetUniform("uPass", pass);
        if (style.showBox) {
            m_lineShader->SetUniform("uColor", glm::vec4(style.boxColor, style.boxOpacity));
            glBindVertexArray(m_edgeVao);
            glDrawArrays(GL_LINES, 0, 24);
        }
        if (style.waterLevel > 0.0f) {
            // meniskus: linija nivoa vode na staklu
            if (m_waterLineLevel != style.waterLevel) {
                const float L = style.waterLevel;
                const float pts[8 * 3] = {0, 0, L, 1, 0, L, 1, 0, L, 1, 1, L, 1, 1, L, 0, 1, L, 0, 1, L, 0, 0, L};
                if (m_waterLineVao) {
                    glDeleteBuffers(1, &m_waterLineVbo);
                    glDeleteVertexArrays(1, &m_waterLineVao);
                }
                m_waterLineVao = MakePositionVao(pts, 8 * 3, m_waterLineVbo);
                m_waterLineLevel = L;
            }
            m_lineShader->SetUniform("uColor", glm::vec4(style.waterLineColor, 0.9f));
            glBindVertexArray(m_waterLineVao);
            glDrawArrays(GL_LINES, 0, 8);
        }
    };
    drawLines(0);   // zadnje ivice: dim koji se crta poslije ih prekrije

    // Kamera van domene: prednje strane uz depth test (scena ispred domene zaklanja dim).
    // Kamera u domeni: zadnje strane bez depth testa (zraka krece od kamere).
    glEnable(GL_CULL_FACE);
    glCullFace(cameraInside ? GL_FRONT : GL_BACK);
    if (cameraInside) glDisable(GL_DEPTH_TEST);
    else { glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LEQUAL); }
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendEquation(GL_FUNC_ADD);
    glBlendFuncSeparate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);   // premnozena alfa

    glActiveTexture(GL_TEXTURE0 + kFieldUnit);
    glBindTexture(GL_TEXTURE_3D, m_fieldTex);
    glActiveTexture(GL_TEXTURE0 + kSolidUnit);
    glBindTexture(GL_TEXTURE_3D, m_solidTex);

    glActiveTexture(GL_TEXTURE0 + kLutUnit);
    glBindTexture(GL_TEXTURE_2D, m_lutTex);
    glActiveTexture(GL_TEXTURE0 + kDepthUnit);
    glBindTexture(GL_TEXTURE_2D, haveDepth ? m_depthTex : 0);

    const float h = 1.0f / static_cast<float>(m_n);
    m_volumeShader->Bind();
    m_volumeShader->SetUniform("uMVP", mvp);
    m_volumeShader->SetUniform("uCamSim", camSim);
    m_volumeShader->SetUniform("uToLight", toLightSim);
    m_volumeShader->SetUniform("uLightColor", lightColor * style.lightStrength);
    m_volumeShader->SetUniform("uN", static_cast<float>(m_n));
    m_volumeShader->SetUniform("uStep", std::max(0.1f, style.stepCells) * h);
    m_volumeShader->SetUniform("uUnitDist", 2.0f * h);   // VTK: SetScalarOpacityUnitDistance(2h)
    m_volumeShader->SetUniform("uShadowSteps", std::max(0, style.shadowSteps));
    m_volumeShader->SetUniform("uSmooth", style.smooth ? 1 : 0);
    m_volumeShader->SetUniform("uShade", style.smoke.shade ? 1 : 0);
    m_volumeShader->SetUniform("uAmbient", style.smoke.ambient);
    m_volumeShader->SetUniform("uDiffuse", style.smoke.diffuse);
    m_volumeShader->SetUniform("uFire", style.fire ? 1 : 0);
    m_volumeShader->SetUniform("uFireStart", style.fireStart);
    m_volumeShader->SetUniform("uFireFull", style.fireFull);
    m_volumeShader->SetUniform("uFireRatio", style.fireRatio);
    m_volumeShader->SetUniform("uFireIntensity", style.fireIntensity);
    m_volumeShader->SetUniform("uField", static_cast<int>(kFieldUnit));
    m_volumeShader->SetUniform("uSolid", static_cast<int>(kSolidUnit));
    m_volumeShader->SetUniform("uLut", static_cast<int>(kLutUnit));
    const bool water = style.waterLevel > 0.0f;
    m_volumeShader->SetUniform("uWater", water ? 1 : 0);
    m_volumeShader->SetUniform("uWaterLevel", style.waterLevel);
    m_volumeShader->SetUniform("uWaterColor", style.waterColor);
    // Kocka vode kao u VTK vieweru: svako lice ima prozirnost waterOpacity (zraka prolazi kroz dva).
    m_volumeShader->SetUniform("uWallAlpha", water ? style.waterOpacity : 0.0f);
    m_volumeShader->SetUniform("uSurfaceColor", style.surfaceColor);
    m_volumeShader->SetUniform("uSurfaceAlpha", style.surfaceOpacity);
    m_volumeShader->SetUniform("uDepth", static_cast<int>(kDepthUnit));
    m_volumeShader->SetUniform("uHaveDepth", haveDepth ? 1 : 0);
    m_volumeShader->SetUniform("uViewport", glm::vec4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3])));
    m_volumeShader->SetUniform("uInvViewProj", glm::inverse(proj * view));
    m_volumeShader->SetUniform("uWorldToSim", invModel);
    glBindVertexArray(m_cubeVao);
    glDrawArrays(GL_TRIANGLES, 0, 36);

    drawLines(1);   // prednje ivice preko dima

    saved.Restore();
}

// ---------------------------------------------------------------------------------------------------------------
// FXAA

FxaaPass::~FxaaPass()
{
    if (m_tex) glDeleteTextures(1, &m_tex);
    if (m_vao) glDeleteVertexArrays(1, &m_vao);
}

bool FxaaPass::Initialize()
{
    m_shader = std::make_unique<ShaderProgram>("fluid-app/shaders/fullscreen.vert", "fluid-app/shaders/fxaa.frag");
    glGenVertexArrays(1, &m_vao);
    glGenTextures(1, &m_tex);
    glBindTexture(GL_TEXTURE_2D, m_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    return m_shader->IsValid();
}

void FxaaPass::Apply()
{
    if (!m_shader) return;
    GLint vp[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_VIEWPORT, vp);
    if (vp[2] <= 0 || vp[3] <= 0) return;

    SavedGlState saved;
    saved.Save();
    GLint prevTex2d = 0;
    glActiveTexture(GL_TEXTURE0);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex2d);

    glBindTexture(GL_TEXTURE_2D, m_tex);
    if (vp[2] != m_w || vp[3] != m_h) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, vp[2], vp[3], 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        m_w = vp[2];
        m_h = vp[3];
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glReadBuffer(GL_BACK);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, vp[0], vp[1], vp[2], vp[3]);

    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDepthMask(GL_FALSE);
    m_shader->Bind();
    m_shader->SetUniform("uTex", 0);
    m_shader->SetUniform("uOrigin", glm::vec2(static_cast<float>(vp[0]), static_cast<float>(vp[1])));
    m_shader->SetUniform("uInvSize", glm::vec2(1.0f / vp[2], 1.0f / vp[3]));
    glBindVertexArray(m_vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex2d));
    saved.Restore();
}
