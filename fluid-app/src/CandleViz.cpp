#include "CandleViz.h"

#include "core/ShaderProgram.h"

#include <glad/glad.h>
#include <glm/gtc/matrix_transform.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>

namespace {

constexpr int   kFlameRows = 12;        // traka po visini plamena (savija se kad se plamen nagne)
constexpr float kPuffLife = 4.5f;       // [s] koliko dugo se cestica dima crta
constexpr float kEmitRate = 420.0f;     // cestica u sekundi iz tek ugasenog fitilja

struct SavedState {
    GLboolean depthTest, depthMask, blend, cull, pointSize;
    GLint     blendSrcRgb, blendDstRgb, blendSrcA, blendDstA, program, vao;

    void Save()
    {
        depthTest = glIsEnabled(GL_DEPTH_TEST);
        blend = glIsEnabled(GL_BLEND);
        cull = glIsEnabled(GL_CULL_FACE);
        pointSize = glIsEnabled(GL_PROGRAM_POINT_SIZE);
        glGetBooleanv(GL_DEPTH_WRITEMASK, &depthMask);
        glGetIntegerv(GL_BLEND_SRC_RGB, &blendSrcRgb);
        glGetIntegerv(GL_BLEND_DST_RGB, &blendDstRgb);
        glGetIntegerv(GL_BLEND_SRC_ALPHA, &blendSrcA);
        glGetIntegerv(GL_BLEND_DST_ALPHA, &blendDstA);
        glGetIntegerv(GL_CURRENT_PROGRAM, &program);
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao);
    }

    void Restore() const
    {
        auto set = [](GLenum cap, GLboolean on) { on ? glEnable(cap) : glDisable(cap); };
        set(GL_DEPTH_TEST, depthTest);
        set(GL_BLEND, blend);
        set(GL_CULL_FACE, cull);
        set(GL_PROGRAM_POINT_SIZE, pointSize);
        glDepthMask(depthMask);
        glBlendFuncSeparate(blendSrcRgb, blendDstRgb, blendSrcA, blendDstA);
        glUseProgram(static_cast<GLuint>(program));
        glBindVertexArray(static_cast<GLuint>(vao));
    }
};

} // namespace

CandleViz::CandleViz() = default;

CandleViz::~CandleViz()
{
    if (m_flameVbo) glDeleteBuffers(1, &m_flameVbo);
    if (m_flameVao) glDeleteVertexArrays(1, &m_flameVao);
    if (m_smokeVbo) glDeleteBuffers(1, &m_smokeVbo);
    if (m_smokeVao) glDeleteVertexArrays(1, &m_smokeVao);
}

bool CandleViz::Initialize(std::vector<Wick> wicks)
{
    m_wicks = std::move(wicks);
    m_emitCarry.assign(m_wicks.size(), 0.0f);
    m_flameShader = std::make_unique<ShaderProgram>("fluid-app/shaders/candle_flame.vert", "fluid-app/shaders/candle_flame.frag");
    m_smokeShader = std::make_unique<ShaderProgram>("fluid-app/shaders/candle_smoke.vert", "fluid-app/shaders/candle_smoke.frag");
    if (!m_flameShader->IsValid() || !m_smokeShader->IsValid()) {
        spdlog::error("[CandleViz] Shaderi plamena / dima nisu prevedeni");
        return false;
    }
    // plamen: polozaj (3), uv (2), jacina, faza treperenja
    glGenVertexArrays(1, &m_flameVao);
    glGenBuffers(1, &m_flameVbo);
    glBindVertexArray(m_flameVao);
    glBindBuffer(GL_ARRAY_BUFFER, m_flameVbo);
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 7 * sizeof(float), nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 7 * sizeof(float), reinterpret_cast<void*>(3 * sizeof(float)));
    // dim: polozaj (3), poluprecnik [m], prozirnost
    glGenVertexArrays(1, &m_smokeVao);
    glGenBuffers(1, &m_smokeVbo);
    glBindVertexArray(m_smokeVao);
    glBindBuffer(GL_ARRAY_BUFFER, m_smokeVbo);
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), reinterpret_cast<void*>(3 * sizeof(float)));
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    return true;
}

float CandleViz::FlameStrength(std::size_t i, double t) const
{
    const Wick& w = m_wicks[i];
    if (t < w.on) return 0.0f;
    double a = 1.0;
    if (w.ramp > 0.0f) {
        const double x = std::min(1.0, (t - w.on) / w.ramp);
        a = x * x * (3.0 - 2.0 * x);
    }
    if (t > w.off) a *= std::exp(-(t - w.off) / 0.08);   // ugasen: plamen se skupi za ~0.2 s
    return static_cast<float>(a);
}

// Fitilj dimi odmah po gasenju (gusto), pa sve slabije dok se ne ohladi.
float CandleViz::SmokeRate(std::size_t i, double t) const
{
    const Wick& w = m_wicks[i];
    if (t < w.off || t > w.off + w.smokeFor) return 0.0f;
    const double x = (t - w.off) / w.smokeFor;
    return static_cast<float>(std::exp(-3.0 * x) * (1.0 - x * x));
}

glm::vec3 CandleViz::Velocity(const glm::vec3& p) const
{
    const int n = m_n;
    if (n <= 0 || m_vel.size() != static_cast<std::size_t>(3) * n * n * n) return glm::vec3(0.0f);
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

void CandleViz::SetField(int n, const std::vector<float>& vel, double time)
{
    m_n = n;
    m_vel = vel;
    const double dt = time - m_time;
    if (m_time < 0.0 || dt < 0.0 || dt > 0.3) {   // skok u vremenu (premotavanje): nit krece ispocetka
        m_puffs.clear();
        std::fill(m_emitCarry.begin(), m_emitCarry.end(), 0.0f);
        m_time = time;
        return;
    }
    if (dt <= 0.0) return;
    const int   sub = std::max(1, static_cast<int>(std::ceil(dt / 0.01)));
    const float h = static_cast<float>(dt / sub);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    for (int s = 0; s < sub; ++s) {
        const double t = m_time + static_cast<double>(h) * s;
        // RK2 (srednja tacka)
        for (Puff& p : m_puffs) {
            const glm::vec3 k1 = Velocity(p.p);
            const glm::vec3 k2 = Velocity(p.p + 0.5f * h * k1);
            p.p += h * k2;
            p.age += h;
        }
        // nove cestice iz fitilja: ravnomjerno u koraku, svaka vec malo odmakla
        for (std::size_t i = 0; i < m_wicks.size(); ++i) {
            const float rate = SmokeRate(i, t);
            if (rate <= 0.0f) continue;
            m_emitCarry[i] += kEmitRate * rate * h;
            while (m_emitCarry[i] >= 1.0f) {
                m_emitCarry[i] -= 1.0f;
                const float age = h * uni(m_rng);
                glm::vec3 p = m_wicks[i].top + glm::vec3(0.0f, 0.0f, 0.002f);
                p += age * Velocity(p);
                m_puffs.push_back({p, age, rate});
            }
        }
    }
    m_puffs.erase(std::remove_if(m_puffs.begin(), m_puffs.end(),
                                 [](const Puff& p) {
                                     return p.age > kPuffLife || p.p.z > 0.995f || p.p.x < 0.0f || p.p.x > 1.0f ||
                                            p.p.y < 0.0f || p.p.y > 1.0f;
                                 }),
                  m_puffs.end());
    m_time = time;
}

void CandleViz::Draw(const glm::mat4& view, const glm::mat4& proj, const glm::mat4& model, float worldScale, double time)
{
    if (!m_flameShader || m_wicks.empty()) return;
    SavedState saved;
    saved.Save();
    const glm::mat4 mv = view * model;
    const glm::mat4 mvp = proj * mv;
    const glm::vec3 camSim = glm::vec3(glm::inverse(mv) * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    GLint vp[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_VIEWPORT, vp);
    const float t = static_cast<float>(time);

    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);

    // Nit dima (prije plamena: plamen se dodaje preko)
    if (showSmoke && !m_puffs.empty()) {
        m_gpu.clear();
        m_gpu.reserve(m_puffs.size() * 5);
        for (const Puff& p : m_puffs) {
            const float r = 0.0016f + 0.0042f * std::sqrt(p.age);                       // nit se siri
            const float a = 0.085f * smokeDensity * p.strength * std::exp(-p.age / 1.7f)  // i blijedi
                            * std::min(1.0f, p.age / 0.05f);
            m_gpu.insert(m_gpu.end(), {p.p.x, p.p.y, p.p.z, r, a});
        }
        glBindBuffer(GL_ARRAY_BUFFER, m_smokeVbo);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(m_gpu.size() * sizeof(float)), m_gpu.data(), GL_DYNAMIC_DRAW);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        glEnable(GL_PROGRAM_POINT_SIZE);
        m_smokeShader->Bind();
        m_smokeShader->SetUniform("uMVP", mvp);
        m_smokeShader->SetUniform("uModelView", mv);
        m_smokeShader->SetUniform("uPxPerUnit", proj[1][1] * 0.5f * static_cast<float>(vp[3]));
        m_smokeShader->SetUniform("uWorldScale", worldScale);
        glBindVertexArray(m_smokeVao);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(m_gpu.size() / 5));
    }

    // Plamenovi: traka okrenuta prema kameri (oko vertikale), savijena po nagibu
    if (showFlames) {
        m_gpu.clear();
        for (std::size_t i = 0; i < m_wicks.size(); ++i) {
            const float s = FlameStrength(i, time);
            if (s <= 0.01f) continue;
            const glm::vec3 base = m_wicks[i].top + glm::vec3(0.0f, 0.0f, -0.012f);   // plavo dno obuhvati fitilj
            glm::vec3 toCam = camSim - base;
            toCam.z = 0.0f;
            const glm::vec3 right = glm::length(toCam) > 1e-5f ? glm::normalize(glm::cross(glm::vec3(0, 0, 1), toCam))
                                                               : glm::vec3(1, 0, 0);
            const float phase = 1.7f * static_cast<float>(i);
            // treperenje visine (sporo njihanje + brzo podrhtavanje) i rast pri paljenju
            const float flick = 1.0f + 0.05f * std::sin(7.3f * t + phase) + 0.035f * std::sin(17.9f * t + 2.1f * phase) +
                                0.02f * std::sin(31.0f * t + 0.7f * phase);
            const float H = flameHeight * flick * std::pow(s, 0.6f);
            const float W = flameWidth * std::pow(s, 0.4f);
            // nagib po zraku iznad fitilja (mirna soba: skoro uspravno), plus malo njihanja vrha
            glm::vec3 wind = Velocity(base + glm::vec3(0.0f, 0.0f, 0.04f));
            glm::vec2 lean(wind.x, wind.y);
            lean *= 0.08f;
            if (glm::length(lean) > 0.6f * flameWidth) lean = glm::normalize(lean) * 0.6f * flameWidth;
            lean += 0.06f * flameWidth * glm::vec2(std::sin(5.1f * t + phase), std::cos(4.3f * t + 1.3f * phase));
            for (int r = 0; r < kFlameRows; ++r) {
                const float v0 = -0.12f + 1.22f * static_cast<float>(r) / kFlameRows;
                const float v1 = -0.12f + 1.22f * static_cast<float>(r + 1) / kFlameRows;
                auto P = [&](float u, float v) {
                    const float vv = std::max(v, 0.0f);
                    return base + right * (u * W) + glm::vec3(lean * (vv * vv), v * H);
                };
                const glm::vec3 a = P(-1, v0), b = P(1, v0), c = P(1, v1), d = P(-1, v1);
                const float sp = s, ph = phase;
                m_gpu.insert(m_gpu.end(), {a.x, a.y, a.z, -1, v0, sp, ph, b.x, b.y, b.z, 1, v0, sp, ph,
                                           c.x, c.y, c.z, 1, v1, sp, ph, a.x, a.y, a.z, -1, v0, sp, ph,
                                           c.x, c.y, c.z, 1, v1, sp, ph, d.x, d.y, d.z, -1, v1, sp, ph});
            }
        }
        if (!m_gpu.empty()) {
            glBindBuffer(GL_ARRAY_BUFFER, m_flameVbo);
            glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(m_gpu.size() * sizeof(float)), m_gpu.data(), GL_DYNAMIC_DRAW);
            glBindBuffer(GL_ARRAY_BUFFER, 0);
            glBlendFunc(GL_ONE, GL_ONE);   // plamen svijetli (dodaje se), HDR vrijednosti daju bloom
            m_flameShader->Bind();
            m_flameShader->SetUniform("uMVP", mvp);
            m_flameShader->SetUniform("uTime", t);
            glBindVertexArray(m_flameVao);
            glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(m_gpu.size() / 7));
        }
    }
    saved.Restore();
}
