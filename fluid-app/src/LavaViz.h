#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <memory>
#include <vector>

class ShaderProgram;

/// Lava za S15 (vulkan), samo u prikazu: solver je jednofazni (zrak, dim, toplota), pa tecnu lavu ne racuna.
///
/// - Rijeke lave: trake polozene po spoljnoj padini (volcanoSlopeRadius), od ruba kratera nadolje, uz udubljenja
///   padine. Cilo svake rijeke krece kad pocne erupcija i usporava (sve gusca lava); povrsina je kora sa uzarenim
///   pukotinama koje teku nizbrdo, a kad erupcija stane, rijeke se hlade i tamne.
/// - Vulkanske bombe: komadi lave izbaceni iz otvora po balistickoj putanji (gravitacija), padaju na padinu i tamo
///   se ohlade. Sve je funkcija vremena simulacije, pa radi i premotavanje unazad.
class LavaViz {
public:
    struct Setup {
        glm::vec3 center{0.5f, 0.5f, 0.0f};   ///< centar osnove vulkana (prostor simulacije)
        float     size = 0.74f;               ///< precnik osnove; jedinica modela -> simulacija
        glm::vec3 vent{0.5f, 0.5f, 0.3f};     ///< otvor kratera
        float     start = 2.0f;               ///< pocetak erupcije [s]
        float     end = 5.6f;                 ///< kraj erupcije [s]
    };

    LavaViz();
    ~LavaViz();
    LavaViz(const LavaViz&) = delete;
    LavaViz& operator=(const LavaViz&) = delete;

    bool Initialize(const Setup& setup);
    void Draw(const glm::mat4& view, const glm::mat4& proj, const glm::mat4& model, float worldScale, double time);

    /// Koliko jako rijeke svijetle (0..1), za svjetla scene.
    float FlowGlow(double time) const;

    bool  showFlows = true;
    bool  showBombs = true;
    float brightness = 1.0f;

private:
    struct Bomb {
        glm::vec3 p0, v0;
        float     t0, tLand, size;
        bool      inCrater;   ///< pada nazad u krater: nestane pri udaru
    };

    Setup m_setup;
    std::unique_ptr<ShaderProgram> m_flowShader, m_bombShader;
    std::uint32_t m_flowVao = 0, m_flowVbo = 0, m_flowIbo = 0, m_bombVao = 0, m_bombVbo = 0;
    std::int32_t  m_flowIndexCount = 0;
    std::vector<Bomb>  m_bombs;
    std::vector<float> m_bombGpu;

    glm::vec3 ToSim(const glm::vec3& m) const;
    void      BuildFlows();
    void      BuildBombs();
};
