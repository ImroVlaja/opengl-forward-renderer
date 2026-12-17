#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <vector>

class ShaderProgram;

/// Prikaz toka bez dima (S18, krv kroz arteriju): cestice koje nosi brzina i presjek obojen velicinom brzine.
///
/// Brzina dolazi iz frameova simulacije (centri celija, 3 n^3 vrijednosti, prostor simulacije [0,1]^3). Cestice se
/// pomjeraju na CPU-u (Runge-Kutta 2, trilinearna interpolacija) za onoliko vremena simulacije koliko je pustanje
/// odmaklo, pa stoje kad je pauza, a krenu ispocetka kad se pustanje vrati unazad. Unutrasnjost (lumen) zadaje
/// funkcija koja je > 0 u fluidu: cestice se radjaju samo tu, a presjek se crta samo tu.
class FlowViz {
public:
    FlowViz();
    ~FlowViz();
    FlowViz(const FlowViz&) = delete;
    FlowViz& operator=(const FlowViz&) = delete;

    bool Initialize();

    using Lumen = std::function<float(const glm::vec3&)>;
    void SetLumen(Lumen lumen) { m_lumen = std::move(lumen); }

    /// Novo polje brzine za trenutak time [s] (vrijeme simulacije koje se prikazuje).
    void SetField(int n, const std::vector<float>& vel, double time);
    void Reset();

    /// Crta u trenutno vezan framebuffer (poslije neprozirne geometrije). model: simulacija -> svijet.
    void Draw(const glm::mat4& view, const glm::mat4& proj, const glm::mat4& model, float worldScale);

    // podesavanja (ImGui)
    bool  showParticles = true;
    bool  showSlice = true;
    bool  contours = true;
    // Uz presjek se crtaju samo zrnca u tankom sloju ispred njega (kao tracer cestice u laserskom listu kod PIV
    // mjerenja); ostala se i dalje pomjeraju. Bez presjeka (ili sa allParticles) crtaju se sva.
    bool  allParticles = false;
    float sheetDepth = 0.05f;         ///< [m] debljina sloja ispred presjeka
    int   particleCount = 14000;
    float particleRadius = 0.0045f;   ///< [m] u prostoru simulacije
    float maxSpeed = 2.0f;            ///< [m/s] gornji kraj skale boja
    float sliceAlpha = 0.93f;
    float sliceY = 0.5f;              ///< ravan presjeka y = sliceY (prostor simulacije)
    glm::vec3 cellColor{0.72f, 0.05f, 0.06f};

    float CurrentMaxSpeed() const { return m_fieldMax; }

private:
    std::unique_ptr<ShaderProgram> m_particleShader, m_sliceShader;
    std::uint32_t m_particleVao = 0, m_particleVbo = 0;
    std::uint32_t m_sliceVao = 0, m_sliceVbo = 0, m_sliceTex = 0;
    int           m_texW = 0, m_texH = 0;

    Lumen              m_lumen;
    int                m_n = 0;
    std::vector<float> m_vel;
    double             m_time = -1.0;
    float              m_fieldMax = 0.0f;

    std::vector<glm::vec3> m_pos;
    std::vector<float>     m_seed;
    std::vector<float>     m_gpu;   // x y z seed po cestici
    std::mt19937           m_rng{12345u};
    bool                   m_needUpload = true;
    bool                   m_lastSheet = false;

    std::vector<float> m_tex;   // RG32F (brzina, unutra)
    bool               m_texDirty = true;

    glm::vec3 Velocity(const glm::vec3& p) const;
    bool      Inside(const glm::vec3& p) const;
    glm::vec3 RandomInside(float xMin, float xMax);
    void      Seed();
    void      Advect(float dt);
    void      BuildSliceTexture();
};
