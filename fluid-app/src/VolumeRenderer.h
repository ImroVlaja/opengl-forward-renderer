#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <memory>
#include <vector>

class ShaderProgram;

/// Jedan sloj volumena (dim ili vatra): boja i prozirnost po vrijednosti, kao vtkColorTransferFunction i
/// vtkPiecewiseFunction u nasem VTK vieweru (SceneStyle). x je koncentracija u [0, 1].
struct TransferLayer {
    struct ColorKey { float x; glm::vec3 rgb; };
    struct AlphaKey { float x; float a; };
    std::vector<ColorKey> colors{{0.0f, {0.80f, 0.80f, 0.82f}}, {1.0f, {1.0f, 1.0f, 1.0f}}};
    std::vector<AlphaKey> opacity{{0.0f, 0.0f}, {0.02f, 0.0f}, {1.0f, 0.70f}};
    bool  shade = true;      ///< osvjetljenje (dim); bez njega boja je sama boja (tinta, vatra)
    float ambient = 0.45f;
    float diffuse = 0.7f;
};

/// Podesavanja izgleda volumena (mijenjaju se iz ImGui panela).
struct VolumeStyle {
    TransferLayer smoke;
    TransferLayer fireLayer;
    float densityMul = 1.0f;       ///< mnozi prozirnost (kao gustina u nasem vieweru)
    float lightStrength = 1.0f;
    float stepCells = 0.5f;        ///< korak zrake u celijama (VTK: 0.35)
    int   shadowSteps = 6;         ///< koraka prema svjetlu (samosjena); 0 = bez samosjene
    bool  smooth = true;           ///< trikubno (B-spline) uzorkovanje umjesto trilinearnog: bez "kockica" mreze
    // Vatra (S7, S10, S12): udio vatre f = smoothstep(start, full, theta / (c + 0.02) / ratio), kao FireParams.
    bool  fire = false;
    float fireStart = 0.55f, fireFull = 0.92f, fireRatio = 24.0f / 28.0f;
    float fireIntensity = 5.0f;    ///< jacina svjetla vatre (HDR, pa je hvata bloom renderera)
    bool      showBox = true;
    glm::vec3 boxColor{0.55f, 0.62f, 0.80f};
    float     boxOpacity = 0.45f;
    float     waterLevel = 0.0f;   ///< > 0: voda do tog nivoa (S4, S5)
    glm::vec3 waterColor{0.42f, 0.76f, 0.84f};
    float     waterOpacity = 0.20f;  ///< kao kocka vode u nasem vieweru (prozirnost za cijelu dubinu ~ 2 lica)
    glm::vec3 surfaceColor{0.66f, 0.86f, 0.92f};
    float     surfaceOpacity = 0.32f;
    glm::vec3 waterLineColor{0.30f, 0.55f, 0.62f};
    int   version = 0;             ///< povecati kad se promijene slojevi ili densityMul (ponovo se pravi tablica)
};

/// Volume ray-casting polja simulacije u HDR framebuffer renderera.
///
/// Polje je u prostoru simulacije: kocka [0,1]^3, z je "gore". modelMatrix preslikava taj prostor u svijet
/// renderera (y je gore). Zraka se zaustavlja na stvarnoj geometriji scene: depth renderera (renderbuffer HDR
/// framebuffera) se kopira u teksturu (glBlitFramebuffer), pa model zaklanja dim tacno po svojoj povrsini, a ne
/// po vokselima prepreke (koji bi dali "stepenice").
class VolumeRenderer {
public:
    VolumeRenderer();
    ~VolumeRenderer();

    VolumeRenderer(const VolumeRenderer&) = delete;
    VolumeRenderer& operator=(const VolumeRenderer&) = delete;

    bool Initialize();

    /// c i theta: n^3 vrijednosti, indeks i + n*(j + n*k) (kao Grid3D). theta moze biti prazan.
    void Upload(int n, const std::vector<float>& c, const std::vector<float>& theta,
                const std::vector<std::uint8_t>& solid);

    /// Crta u trenutno vezan framebuffer (Scene::OnPostRender). Cuva i vraca GL stanje koje mijenja.
    void Draw(const glm::mat4& view, const glm::mat4& proj, const glm::vec3& cameraWorld,
              const glm::mat4& modelMatrix, const glm::vec3& lightDirWorld, const glm::vec3& lightColor,
              const VolumeStyle& style);

private:
    std::unique_ptr<ShaderProgram> m_volumeShader;
    std::unique_ptr<ShaderProgram> m_lineShader;
    std::uint32_t m_fieldTex = 0;   // RG16F: r = c, g = theta
    std::uint32_t m_solidTex = 0;   // R8: 1 = cvrsto
    std::uint32_t m_lutTex = 0;     // RGBA32F 256x2: red 0 dim, red 1 vatra (rgb boja, a prozirnost)
    int           m_lutVersion = -1;
    std::uint32_t m_depthFbo = 0, m_depthTex = 0;   // kopija depth buffera scene
    int           m_depthW = 0, m_depthH = 0;
    bool CopySceneDepth(int w, int h);
    std::uint32_t m_cubeVao = 0, m_cubeVbo = 0;
    std::uint32_t m_edgeVao = 0, m_edgeVbo = 0;
    std::uint32_t m_waterLineVao = 0, m_waterLineVbo = 0;   // linija nivoa vode na zidovima
    float         m_waterLineLevel = -1.0f;
    int m_n = 0;
    std::vector<float> m_rg;          // medjuspremnik za upload
    std::vector<std::uint8_t> m_solid8;

    void BuildLut(const VolumeStyle& style);
};

/// FXAA (anti-aliasing) preko slike u zadnjem baferu, poslije tone mappinga renderera, a prije ImGui-ja.
/// Renderer nema MSAA, pa su ivice modela i linija nazubljene; ovo ih izgladi bez diranja renderera.
class FxaaPass {
public:
    ~FxaaPass();
    bool Initialize();
    void Apply();   ///< na trenutni viewport podrazumijevanog framebuffera

private:
    std::unique_ptr<ShaderProgram> m_shader;
    std::uint32_t m_tex = 0, m_vao = 0;
    int m_w = 0, m_h = 0;
};
