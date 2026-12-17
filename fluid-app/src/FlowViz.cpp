#include "FlowViz.h"

#include "core/ShaderProgram.h"

#include <glad/glad.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>

namespace {

constexpr GLuint kSliceUnit = 12;   // isto kao polje VolumeRenderera; vezivanje se vraca poslije crtanja

struct SavedState {
    GLboolean depthTest, depthMask, blend, cull, pointSize;
    GLint blendSrcRgb, blendDstRgb, blendSrcA, blendDstA, program, vao, activeTex, tex2d, depthFunc;

    void Save()
    {
        depthTest = glIsEnabled(GL_DEPTH_TEST);
        blend = glIsEnabled(GL_BLEND);
        cull = glIsEnabled(GL_CULL_FACE);
        pointSize = glIsEnabled(GL_PROGRAM_POINT_SIZE);
        glGetBooleanv(GL_DEPTH_WRITEMASK, &depthMask);
        glGetIntegerv(GL_DEPTH_FUNC, &depthFunc);
        glGetIntegerv(GL_BLEND_SRC_RGB, &blendSrcRgb);
        glGetIntegerv(GL_BLEND_DST_RGB, &blendDstRgb);
        glGetIntegerv(GL_BLEND_SRC_ALPHA, &blendSrcA);
        glGetIntegerv(GL_BLEND_DST_ALPHA, &blendDstA);
        glGetIntegerv(GL_CURRENT_PROGRAM, &program);
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao);
        glGetIntegerv(GL_ACTIVE_TEXTURE, &activeTex);
        glActiveTexture(GL_TEXTURE0 + kSliceUnit);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &tex2d);
    }

    void Restore() const
    {
        auto set = [](GLenum cap, GLboolean on) { on ? glEnable(cap) : glDisable(cap); };
        set(GL_DEPTH_TEST, depthTest);
        set(GL_BLEND, blend);
        set(GL_CULL_FACE, cull);
        set(GL_PROGRAM_POINT_SIZE, pointSize);
        glDepthMask(depthMask);
        glDepthFunc(static_cast<GLenum>(depthFunc));
        glBlendFuncSeparate(blendSrcRgb, blendDstRgb, blendSrcA, blendDstA);
        glActiveTexture(GL_TEXTURE0 + kSliceUnit);
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(tex2d));
        glActiveTexture(static_cast<GLenum>(activeTex));
        glUseProgram(static_cast<GLuint>(program));
        glBindVertexArray(static_cast<GLuint>(vao));
    }
};

} // namespace

FlowViz::FlowViz() = default;

FlowViz::~FlowViz()
{
    if (m_particleVbo) glDeleteBuffers(1, &m_particleVbo);
    if (m_particleVao) glDeleteVertexArrays(1, &m_particleVao);
    if (m_sliceVbo) glDeleteBuffers(1, &m_sliceVbo);
    if (m_sliceVao) glDeleteVertexArrays(1, &m_sliceVao);
    if (m_sliceTex) glDeleteTextures(1, &m_sliceTex);
}

bool FlowViz::Initialize()
{
    m_particleShader = std::make_unique<ShaderProgram>("fluid-app/shaders/particles.vert", "fluid-app/shaders/particles.frag");
    m_sliceShader = std::make_unique<ShaderProgram>("fluid-app/shaders/slice.vert", "fluid-app/shaders/slice.frag");
    if (!m_particleShader->IsValid() || !m_sliceShader->IsValid()) {
        spdlog::error("[FlowViz] Shaderi cestica / presjeka nisu prevedeni");
        return false;
    }

    glGenVertexArrays(1, &m_particleVao);
    glGenBuffers(1, &m_particleVbo);
    glBindVertexArray(m_particleVao);
    glBindBuffer(GL_ARRAY_BUFFER, m_particleVbo);
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 4 * sizeof(float), nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 4 * sizeof(float), reinterpret_cast<void*>(3 * sizeof(float)));

    glGenVertexArrays(1, &m_sliceVao);
    glGenBuffers(1, &m_sliceVbo);
    glBindVertexArray(m_sliceVao);
    glBindBuffer(GL_ARRAY_BUFFER, m_sliceVbo);
    glBufferData(GL_ARRAY_BUFFER, 6 * 3 * sizeof(float), nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), nullptr);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glGenTextures(1, &m_sliceTex);
    glBindTexture(GL_TEXTURE_2D, m_sliceTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    return true;
}

glm::vec3 FlowViz::Velocity(const glm::vec3& p) const
{
    if (m_n <= 0 || m_vel.size() != static_cast<std::size_t>(3) * m_n * m_n * m_n) return glm::vec3(0.0f);
    const int n = m_n;
    auto axis = [n](float x, int& i0, int& i1, float& t) {
        const float f = std::clamp(x * n - 0.5f, 0.0f, static_cast<float>(n - 1));
        i0 = std::min(static_cast<int>(f), n - 1);
        i1 = std::min(i0 + 1, n - 1);
        t = f - static_cast<float>(i0);
    };
    int i0, i1, j0, j1, k0, k1;
    float tx, ty, tz;
    axis(p.x, i0, i1, tx);
    axis(p.y, j0, j1, ty);
    axis(p.z, k0, k1, tz);
    auto at = [&](int i, int j, int k) {
        const std::size_t c = 3 * (static_cast<std::size_t>(i) + static_cast<std::size_t>(n) * (j + static_cast<std::size_t>(n) * k));
        return glm::vec3(m_vel[c], m_vel[c + 1], m_vel[c + 2]);
    };
    const glm::vec3 a = glm::mix(at(i0, j0, k0), at(i1, j0, k0), tx), b = glm::mix(at(i0, j1, k0), at(i1, j1, k0), tx);
    const glm::vec3 c = glm::mix(at(i0, j0, k1), at(i1, j0, k1), tx), d = glm::mix(at(i0, j1, k1), at(i1, j1, k1), tx);
    return glm::mix(glm::mix(a, b, ty), glm::mix(c, d, ty), tz);
}

bool FlowViz::Inside(const glm::vec3& p) const
{
    if (p.x < 0.0f || p.x > 1.0f || p.y < 0.0f || p.y > 1.0f || p.z < 0.0f || p.z > 1.0f) return false;
    return !m_lumen || m_lumen(p) > 0.0f;
}

glm::vec3 FlowViz::RandomInside(float xMin, float xMax)
{
    std::uniform_real_distribution<float> ux(xMin, xMax), u01(0.0f, 1.0f);
    for (int tries = 0; tries < 400; ++tries) {
        const glm::vec3 p(ux(m_rng), u01(m_rng), u01(m_rng));
        if (Inside(p) && (!m_lumen || m_lumen(p) > 0.004f)) return p;
    }
    return glm::vec3(0.5f * (xMin + xMax), 0.5f, 0.5f);
}

void FlowViz::Seed()
{
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    m_pos.resize(static_cast<std::size_t>(std::max(0, particleCount)));
    m_seed.resize(m_pos.size());
    for (std::size_t i = 0; i < m_pos.size(); ++i) {
        m_pos[i] = RandomInside(0.0f, 1.0f);
        m_seed[i] = u01(m_rng);
    }
    m_needUpload = true;
}

void FlowViz::Reset()
{
    m_pos.clear();
    m_time = -1.0;
}

void FlowViz::Advect(float dt)
{
    const int sub = std::max(1, static_cast<int>(std::ceil(dt / 0.01f)));
    const float h = dt / static_cast<float>(sub);
    for (glm::vec3& p : m_pos) {
        for (int s = 0; s < sub; ++s) {
            const glm::vec3 k1 = Velocity(p);
            const glm::vec3 k2 = Velocity(p + 0.5f * h * k1);
            p += h * k2;
        }
        // izasla kroz izlaz (ili zapela u zidu, sto se moze desiti uz interpolaciju): nova cestica na ulazu
        if (!Inside(p)) p = RandomInside(0.0f, 0.03f);
    }
    m_needUpload = true;
}

void FlowViz::SetField(int n, const std::vector<float>& vel, double time)
{
    if (n <= 0 || vel.size() != static_cast<std::size_t>(3) * n * n * n) return;
    m_n = n;
    m_vel = vel;
    m_fieldMax = 0.0f;
    for (std::size_t i = 0; i + 2 < m_vel.size(); i += 3)
        m_fieldMax = std::max(m_fieldMax, std::sqrt(m_vel[i] * m_vel[i] + m_vel[i + 1] * m_vel[i + 1] + m_vel[i + 2] * m_vel[i + 2]));

    const double dt = time - m_time;
    if (m_pos.size() != static_cast<std::size_t>(std::max(0, particleCount)) || m_time < 0.0 || dt < 0.0 || dt > 0.3) {
        Seed();   // pocetak, povratak unazad ili skok klizacem: cestice ispocetka
    } else if (dt > 0.0) {
        Advect(static_cast<float>(dt));
    }
    m_time = time;
    m_texDirty = true;
}

void FlowViz::BuildSliceTexture()
{
    const int W = std::max(16, 4 * m_n), H = W;
    m_tex.resize(static_cast<std::size_t>(W) * H * 2);
    const float texel = 1.0f / static_cast<float>(W);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) {
            const glm::vec3 p((c + 0.5f) / W, sliceY, (r + 0.5f) / H);
            const float d = m_lumen ? m_lumen(p) : 1.0f;
            const float inside = std::clamp(0.5f + d / (2.0f * texel), 0.0f, 1.0f);   // mekan rub (pola teksela)
            const std::size_t o = 2 * (static_cast<std::size_t>(r) * W + c);
            m_tex[o] = inside > 0.0f ? glm::length(Velocity(p)) : 0.0f;
            m_tex[o + 1] = inside;
        }
    GLint prevActive = 0, prev = 0;
    glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActive);
    glActiveTexture(GL_TEXTURE0 + kSliceUnit);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &prev);
    glBindTexture(GL_TEXTURE_2D, m_sliceTex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    if (W != m_texW || H != m_texH)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RG32F, W, H, 0, GL_RG, GL_FLOAT, m_tex.data());
    else
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RG, GL_FLOAT, m_tex.data());
    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prev));
    glActiveTexture(static_cast<GLenum>(prevActive));
    m_texW = W;
    m_texH = H;
    m_texDirty = false;
}

void FlowViz::Draw(const glm::mat4& view, const glm::mat4& proj, const glm::mat4& model, float worldScale)
{
    if (!m_particleShader || m_n <= 0) return;
    SavedState saved;
    saved.Save();

    const glm::mat4 mv = view * model;
    const glm::mat4 mvp = proj * mv;
    GLint vp[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_VIEWPORT, vp);

    const bool sheet = showSlice && !allParticles;
    if (sheet != m_lastSheet) m_needUpload = true;
    m_lastSheet = sheet;
    if (showParticles && !m_pos.empty()) {
        if (m_needUpload) {
            m_gpu.clear();
            m_gpu.reserve(m_pos.size() * 4);
            for (std::size_t i = 0; i < m_pos.size(); ++i) {
                if (sheet && (m_pos[i].y > sliceY || m_pos[i].y < sliceY - sheetDepth)) continue;
                m_gpu.insert(m_gpu.end(), {m_pos[i].x, m_pos[i].y, m_pos[i].z, m_seed[i]});
            }
            glBindBuffer(GL_ARRAY_BUFFER, m_particleVbo);
            glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(m_gpu.size() * sizeof(float)), m_gpu.data(), GL_DYNAMIC_DRAW);
            glBindBuffer(GL_ARRAY_BUFFER, 0);
            m_needUpload = false;
        }
        glEnable(GL_PROGRAM_POINT_SIZE);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LEQUAL);
        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);
        glDisable(GL_CULL_FACE);
        m_particleShader->Bind();
        m_particleShader->SetUniform("uMVP", mvp);
        m_particleShader->SetUniform("uModelView", mv);
        m_particleShader->SetUniform("uPxPerUnit", proj[1][1] * 0.5f * static_cast<float>(vp[3]));
        m_particleShader->SetUniform("uRadius", particleRadius * worldScale);
        m_particleShader->SetUniform("uColor", cellColor);
        glBindVertexArray(m_particleVao);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(m_gpu.size() / 4));
    }

    if (showSlice) {
        if (m_texDirty) BuildSliceTexture();
        const float y = sliceY;
        const float quad[6 * 3] = {0, y, 0, 1, y, 0, 1, y, 1, 0, y, 0, 1, y, 1, 0, y, 1};
        glBindBuffer(GL_ARRAY_BUFFER, m_sliceVbo);
        glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof quad, quad);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LEQUAL);
        glDepthMask(GL_FALSE);
        glEnable(GL_BLEND);
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        glDisable(GL_CULL_FACE);
        glActiveTexture(GL_TEXTURE0 + kSliceUnit);
        glBindTexture(GL_TEXTURE_2D, m_sliceTex);
        m_sliceShader->Bind();
        m_sliceShader->SetUniform("uMVP", mvp);
        m_sliceShader->SetUniform("uField", static_cast<int>(kSliceUnit));
        m_sliceShader->SetUniform("uMaxSpeed", maxSpeed);
        m_sliceShader->SetUniform("uAlpha", sliceAlpha);
        m_sliceShader->SetUniform("uContours", contours ? 1 : 0);
        glBindVertexArray(m_sliceVao);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    saved.Restore();
}
