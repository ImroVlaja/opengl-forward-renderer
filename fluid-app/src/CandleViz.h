#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

class ShaderProgram;

/// Plamenovi i niti dima za S16 (svijece). Plamen svijece (~1 cm) i nit dima su uzi od celije simulacije, pa ih
/// solver ne moze nacrtati; on racuna toplotu plamena i strujanje zraka, a ovdje se crta:
/// - plamen po obliku pravog plamena svijece (kapljica: plavo dno, tamnija jezgra uz fitilj, zuto-narandzasto tijelo,
///   uzan vrh), koji treperi i nagne se po brzini zraka iz simulacije; pali se (raste) i gasi (skupi se) po vremenu
///   izvora;
/// - nit dima iz ugasenog fitilja kao trag cestica (streakline): cestice izlaze iz fitilja i nosi ih izracunata
///   brzina (Runge-Kutta 2), pa vijugaju kako ih zrak nosi; nit se siri i blijedi sto je starija.
class CandleViz {
public:
    struct Wick {
        glm::vec3 top;           ///< vrh fitilja (prostor simulacije)
        float     on = 0.0f;     ///< paljenje [s]
        float     ramp = 0.35f;  ///< rast plamena pri paljenju [s]
        float     off = 1e9f;    ///< gasenje [s]
        float     smokeFor = 3.0f;   ///< koliko dugo fitilj dimi poslije gasenja [s]
    };

    CandleViz();
    ~CandleViz();
    CandleViz(const CandleViz&) = delete;
    CandleViz& operator=(const CandleViz&) = delete;

    bool Initialize(std::vector<Wick> wicks);

    /// Novo polje brzine (centri celija, 3 n^3) za vrijeme time: pomjera cestice dima i dodaje nove.
    void SetField(int n, const std::vector<float>& vel, double time);

    void Draw(const glm::mat4& view, const glm::mat4& proj, const glm::mat4& model, float worldScale, double time);

    /// Jacina plamena svijece i u trenutku t (0..1): za svjetla scene.
    float FlameStrength(std::size_t i, double t) const;
    std::size_t WickCount() const { return m_wicks.size(); }

    bool  showFlames = true;
    bool  showSmoke = true;
    float flameHeight = 0.07f;   ///< [m] visina plamena (prostor simulacije)
    float flameWidth = 0.022f;   ///< [m] najveca sirina
    float smokeDensity = 1.0f;

private:
    struct Puff {
        glm::vec3 p;
        float     age;
        float     strength;   ///< koliko je fitilj dimio kad je cestica izasla
    };

    std::vector<Wick> m_wicks;
    std::unique_ptr<ShaderProgram> m_flameShader, m_smokeShader;
    std::uint32_t m_flameVao = 0, m_flameVbo = 0, m_smokeVao = 0, m_smokeVbo = 0;

    int                m_n = 0;
    std::vector<float> m_vel;
    double             m_time = -1.0;
    std::vector<Puff>  m_puffs;
    std::vector<float> m_emitCarry;   // razlomak cestice koji ostaje za sljedeci korak, po fitilju
    std::vector<float> m_gpu;
    std::mt19937       m_rng{777u};

    glm::vec3 Velocity(const glm::vec3& p) const;
    float     SmokeRate(std::size_t i, double t) const;
};
