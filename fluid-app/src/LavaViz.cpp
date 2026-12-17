#include "LavaViz.h"

#include "Mesh.h"
#include "core/ShaderProgram.h"

#include <glad/glad.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <random>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float  kGravity = 9.81f;   // prostor simulacije je u metrima (kutija 1 m)

struct SavedState {
    GLboolean depthTest, depthMask, blend, cull, pointSize, polyOffset;
    GLint     program, vao;

    void Save()
    {
        depthTest = glIsEnabled(GL_DEPTH_TEST);
        blend = glIsEnabled(GL_BLEND);
        cull = glIsEnabled(GL_CULL_FACE);
        pointSize = glIsEnabled(GL_PROGRAM_POINT_SIZE);
        polyOffset = glIsEnabled(GL_POLYGON_OFFSET_FILL);
        glGetBooleanv(GL_DEPTH_WRITEMASK, &depthMask);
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
        set(GL_POLYGON_OFFSET_FILL, polyOffset);
        glDepthMask(depthMask);
        glUseProgram(static_cast<GLuint>(program));
        glBindVertexArray(static_cast<GLuint>(vao));
    }
};

} // namespace

LavaViz::LavaViz() = default;

LavaViz::~LavaViz()
{
    if (m_flowVbo) glDeleteBuffers(1, &m_flowVbo);
    if (m_flowIbo) glDeleteBuffers(1, &m_flowIbo);
    if (m_flowVao) glDeleteVertexArrays(1, &m_flowVao);
    if (m_bombVbo) glDeleteBuffers(1, &m_bombVbo);
    if (m_bombVao) glDeleteVertexArrays(1, &m_bombVao);
}

glm::vec3 LavaViz::ToSim(const glm::vec3& m) const
{
    return m_setup.center + m_setup.size * m;
}

bool LavaViz::Initialize(const Setup& setup)
{
    m_setup = setup;
    m_flowShader = std::make_unique<ShaderProgram>("fluid-app/shaders/lava_flow.vert", "fluid-app/shaders/lava_flow.frag");
    m_bombShader = std::make_unique<ShaderProgram>("fluid-app/shaders/lava_bomb.vert", "fluid-app/shaders/lava_bomb.frag");
    if (!m_flowShader->IsValid() || !m_bombShader->IsValid()) {
        spdlog::error("[LavaViz] Shaderi lave nisu prevedeni");
        return false;
    }
    BuildFlows();
    BuildBombs();
    return true;
}

// Rijeke: K traka od ruba kratera nadolje. Pravac prati udubljenja padine (manji poluprecnik na istoj visini),
// kao sto lava tece kroz jarke. Po vrhu: polozaj (3), s duz rijeke [m], poprecno -1..1, vrijeme dolaska cela,
// d(vrijeme dolaska)/ds i broj rijeke (za sum).
void LavaViz::BuildFlows()
{
    constexpr int    kRivers = 7, kSamples = 110;
    constexpr double H = kVolcanoHeight;
    constexpr double kOffset = 0.009;   // iznad mreze (tetive izmedju prstenova leze malo izvan profila)
    std::mt19937 rng(1517u);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::vector<float>    v;
    std::vector<uint32_t> idx;
    for (int k = 0; k < kRivers; ++k) {
        // pocetni ugao: najdublje udubljenje blizu ruba oko zadanog pravca
        double a = 2.0 * kPi * (k + 0.35 * uni(rng)) / kRivers;
        {
            double best = a, bestR = 1e9;
            for (int t = -20; t <= 20; ++t) {
                const double aa = a + 0.02 * t;
                const double r = volcanoSlopeRadius(0.85 * H, aa);
                if (r < bestR) { bestR = r; best = aa; }
            }
            a = best;
        }
        const double reach = 0.55 + 0.45 * uni(rng);              // dokle rijeka stigne (udio padine)
        const double zTop = H - 0.006, zBottom = H * (1.0 - reach) + 0.004;
        const float  tStart = m_setup.start + 0.15f + 0.9f * static_cast<float>(uni(rng));
        const float  tau = 1.6f + 1.8f * static_cast<float>(uni(rng));   // usporavanje cela [s]
        const double wiggle = 0.6 + 0.8 * uni(rng), phase = 6.0 * uni(rng);

        struct Pt { glm::dvec3 c, l, r; };
        std::vector<Pt>     pts;
        std::vector<double> s;
        double sum = 0.0;
        for (int i = 0; i < kSamples; ++i) {
            const double f = static_cast<double>(i) / (kSamples - 1);
            const double z = zTop + (zBottom - zTop) * f;
            // nizbrdo uz udubljenje: ugao se pomjera prema manjem poluprecniku, uz malo vijuganja
            const double dr = volcanoSlopeRadius(z, a + 0.01) - volcanoSlopeRadius(z, a - 0.01);
            a -= std::clamp(dr * 6.0, -0.012, 0.012);
            a += 0.004 * wiggle * std::sin(18.0 * f + phase);
            const double rc = volcanoSlopeRadius(z, a) + kOffset;
            const double halfW = 0.010 + 0.030 * std::pow(f, 0.7);       // siri se nizbrdo
            const double da = halfW / rc;
            auto at = [&](double ang) {
                const double r = volcanoSlopeRadius(z, ang) + kOffset;
                return glm::dvec3(r * std::cos(ang), r * std::sin(ang), z);
            };
            Pt p{at(a), at(a - da), at(a + da)};
            if (!pts.empty()) sum += glm::length(p.c - pts.back().c) * m_setup.size;
            pts.push_back(p);
            s.push_back(sum);
        }
        // Celo: s_f(t) = L (1 - exp(-(t - t0) / tau)), pa je vrijeme dolaska t0 - tau ln(1 - s / L); L je malo duze
        // od trake, da celo stigne do kraja u konacnom vremenu.
        const double L = sum * 1.06;
        const uint32_t base = static_cast<uint32_t>(v.size() / 9);
        for (std::size_t i = 0; i < pts.size(); ++i) {
            const double x = std::min(s[i] / L, 0.999);
            const double tReach = tStart - tau * std::log(1.0 - x);
            const double dTds = tau / (L * (1.0 - x));
            const glm::dvec3 side[2] = {pts[i].l, pts[i].r};
            for (int e = 0; e < 2; ++e) {
                const glm::vec3 p = ToSim(glm::vec3(side[e]));
                v.insert(v.end(), {p.x, p.y, p.z, static_cast<float>(s[i]), e == 0 ? -1.0f : 1.0f,
                                   static_cast<float>(tReach), static_cast<float>(dTds), static_cast<float>(k), 0.0f});
            }
        }
        for (uint32_t i = 0; i + 1 < pts.size(); ++i) {
            const uint32_t a0 = base + 2 * i, b0 = a0 + 1, a1 = a0 + 2, b1 = a0 + 3;
            idx.insert(idx.end(), {a0, b0, b1, a0, b1, a1});
        }
    }
    m_flowIndexCount = static_cast<std::int32_t>(idx.size());

    glGenVertexArrays(1, &m_flowVao);
    glGenBuffers(1, &m_flowVbo);
    glGenBuffers(1, &m_flowIbo);
    glBindVertexArray(m_flowVao);
    glBindBuffer(GL_ARRAY_BUFFER, m_flowVbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(v.size() * sizeof(float)), v.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_flowIbo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(idx.size() * sizeof(uint32_t)), idx.data(), GL_STATIC_DRAW);
    const GLsizei stride = 9 * sizeof(float);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, nullptr);
    glEnableVertexAttribArray(1);   // s, poprecno
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(3 * sizeof(float)));
    glEnableVertexAttribArray(2);   // vrijeme dolaska, d/ds, rijeka
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void*>(5 * sizeof(float)));
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

// Bombe: putanja se racuna unaprijed (korak 2 ms) do udara u tlo: padina (sa neravninama), zid i dno kratera ili
// ravno tlo oko vulkana.
void LavaViz::BuildBombs()
{
    constexpr int kBombs = 460;
    std::mt19937 rng(2203u);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::normal_distribution<float>       gauss(0.0f, 1.0f);
    const float duration = m_setup.end - m_setup.start;
    const float H = static_cast<float>(kVolcanoHeight);
    m_bombs.clear();
    for (int i = 0; i < kBombs; ++i) {
        Bomb b{};
        b.t0 = m_setup.start + 0.2f + (duration - 0.2f) * uni(rng);
        const float ang = 2.0f * static_cast<float>(kPi) * uni(rng);
        const float rr = 0.018f * std::sqrt(uni(rng));
        b.p0 = m_setup.vent + glm::vec3(rr * std::cos(ang), rr * std::sin(ang), 0.01f);
        // vecina skoro uvis (fontana), poneka koso daleko niz padinu
        const float tilt = std::min(0.9f, std::abs(gauss(rng)) * 0.32f);
        const float speed = 1.3f + 1.5f * std::pow(uni(rng), 0.8f);
        const float az = 2.0f * static_cast<float>(kPi) * uni(rng);
        b.v0 = speed * glm::vec3(std::sin(tilt) * std::cos(az), std::sin(tilt) * std::sin(az), std::cos(tilt));
        b.size = 0.0028f + 0.0055f * std::pow(uni(rng), 2.5f);

        glm::vec3 p = b.p0, vel = b.v0;
        constexpr float dt = 0.002f;
        float t = 0.0f;
        b.tLand = 3.0f;
        b.inCrater = false;
        for (; t < 3.0f; t += dt) {
            p += vel * dt;
            vel.z -= kGravity * dt;
            if (t < 0.03f || vel.z > 0.0f) continue;
            const glm::vec3 m = (p - m_setup.center) / m_setup.size;   // prostor modela
            const float R = std::hypot(m.x, m.y);
            bool hit = false;
            if (m.z <= 0.0f) hit = true;
            else if (R <= static_cast<float>(kVolcanoRimRadius)) {
                hit = m.z <= static_cast<float>(volcanoGroundHeight(R));
                b.inCrater = hit;
            } else if (m.z < H) {
                hit = R <= static_cast<float>(volcanoSlopeRadius(m.z, std::atan2(m.y, m.x))) + 0.004f;
            }
            if (hit) break;
        }
        b.tLand = t;
        m_bombs.push_back(b);
    }

    glGenVertexArrays(1, &m_bombVao);
    glGenBuffers(1, &m_bombVbo);
    glBindVertexArray(m_bombVao);
    glBindBuffer(GL_ARRAY_BUFFER, m_bombVbo);
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), nullptr);
    glEnableVertexAttribArray(1);   // toplota, velicina
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), reinterpret_cast<void*>(3 * sizeof(float)));
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

float LavaViz::FlowGlow(double time) const
{
    if (time < m_setup.start) return 0.0f;
    const double rise = std::min(1.0, (time - m_setup.start) / 1.5);
    const double cool = time > m_setup.end ? std::exp(-(time - m_setup.end) / 3.0) : 1.0;
    return static_cast<float>(rise * cool);
}

void LavaViz::Draw(const glm::mat4& view, const glm::mat4& proj, const glm::mat4& model, float worldScale, double time)
{
    if (!m_flowShader || time < m_setup.start) return;
    SavedState saved;
    saved.Save();
    const glm::mat4 mv = view * model;
    const glm::mat4 mvp = proj * mv;

    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);

    if (showFlows && m_flowIndexCount > 0) {
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(-1.0f, -4.0f);
        m_flowShader->Bind();
        m_flowShader->SetUniform("uMVP", mvp);
        m_flowShader->SetUniform("uTime", static_cast<float>(time));
        m_flowShader->SetUniform("uEnd", m_setup.end);
        m_flowShader->SetUniform("uBrightness", brightness);
        glBindVertexArray(m_flowVao);
        glDrawElements(GL_TRIANGLES, m_flowIndexCount, GL_UNSIGNED_INT, nullptr);
        glDisable(GL_POLYGON_OFFSET_FILL);
    }

    if (showBombs) {
        m_bombGpu.clear();
        const float t = static_cast<float>(time);
        for (const Bomb& b : m_bombs) {
            if (t < b.t0) continue;
            const float tau = t - b.t0;
            const float onGround = tau - b.tLand;
            if (onGround > (b.inCrater ? 0.0f : 2.5f)) continue;
            const float tt = std::min(tau, b.tLand);
            const glm::vec3 p = b.p0 + b.v0 * tt + glm::vec3(0.0f, 0.0f, -0.5f * kGravity * tt * tt);
            // u letu se kora tek pocinje hvatati; na tlu se komad brzo ohladi
            float heat = 1.0f - 0.22f * tt;
            if (onGround > 0.0f) heat *= std::exp(-onGround / 0.8f);
            m_bombGpu.insert(m_bombGpu.end(), {p.x, p.y, p.z, heat, b.size});
        }
        if (!m_bombGpu.empty()) {
            GLint vp[4] = {0, 0, 0, 0};
            glGetIntegerv(GL_VIEWPORT, vp);
            glBindBuffer(GL_ARRAY_BUFFER, m_bombVbo);
            glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(m_bombGpu.size() * sizeof(float)), m_bombGpu.data(),
                         GL_DYNAMIC_DRAW);
            glBindBuffer(GL_ARRAY_BUFFER, 0);
            glEnable(GL_PROGRAM_POINT_SIZE);
            m_bombShader->Bind();
            m_bombShader->SetUniform("uMVP", mvp);
            m_bombShader->SetUniform("uModelView", mv);
            m_bombShader->SetUniform("uPxPerUnit", proj[1][1] * 0.5f * static_cast<float>(vp[3]));
            m_bombShader->SetUniform("uWorldScale", worldScale);
            m_bombShader->SetUniform("uBrightness", brightness);
            glBindVertexArray(m_bombVao);
            glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(m_bombGpu.size() / 5));
        }
    }
    saved.Restore();
}
