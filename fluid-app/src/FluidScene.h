#pragma once

#include "VolumeRenderer.h"
#include "scene/Scene.h"

// simulacija (fluid_core) i frameovi za pustanje (isti kao u nasem VTK vieweru)
#include "SimConfig.h"
#include "render/AnimatedMesh.h"
#include "render/FrameStore.h"
#include "render/MovieWriter.h"
#include "render/SceneStyle.h"

#include "core/MeshData.h"   // VertexPNT

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class FluidSolver;
class Material;
class MaterialInstance;
class Mesh;
class ShaderProgram;

/// Jedan scenarij simulacije (S1, S2, ...) kao scena renderera.
///
/// Kao nas VTK viewer: simulacija prvo racuna u svojoj niti (OpenMP unutar koraka) i svaki k-ti korak
/// sprema frame u FrameStore, a prikaz pusta frameove glatko (linearna interpolacija izmedju susjednih
/// frameova), neovisno o tome koliko traje korak. Pustanje moze krenuti dok racun jos traje.
/// Dim se crta u OnPostRender, nakon neprozirne geometrije, a prije tone mappinga i blooma renderera.
class FluidScene : public Scene {
public:
    struct Options {
        int    every = 0;          ///< frame svaki k-ti korak; 0 = svaki drugi (glatko pustanje)
        int    steps = 0;          ///< broj koraka; 0 = kao scenarij (uz podesavanja za prikaz)
        double maxRamMB = 1500.0;  ///< najvise RAM-a za frameove ovog scenarija
    };

    FluidScene(ScenarioId id, int n, Options opt);
    ~FluidScene() override;

    bool Setup();
    void OnUpdate(float deltaTime, IInputProvider& input) override;
    void OnPostRender() override;
    void OnImGuiRender() override;

    /// Broj OpenMP niti simulacije. omp_set_num_threads vazi samo za nit koja ga pozove, pa ga nit
    /// simulacije postavlja sama na pocetku (inace bi dobila podrazumijevani broj = sve jezgre).
    static void SetOmpThreads(int threads) { s_ompThreads = threads; }

    /// Snimak slike (bez UI-ja) kad pustanje dostigne zadano vrijeme, pa gasenje programa (--shot).
    void SetAutoShot(const std::string& path, float simSeconds) { m_autoShotPath = path; m_autoShotTime = simSeconds; }

    /// Snimanje animacije od t = 0 do kraja (ili do maxSeconds vremena simulacije) u .avi (MJPEG) ili .gif, pa gasenje
    /// programa ako je quitAfter (--video / --gif).
    void SetAutoRecord(const std::string& path, float maxSeconds, bool quitAfter)
    {
        m_autoRecPath = path; m_autoRecMax = maxSeconds; m_autoRecQuit = quitAfter;
    }

private:
    static inline int s_ompThreads = 0;

    ScenarioId m_id;
    int        m_n;
    Options    m_opt;
    SimConfig  m_cfg;
    std::unique_ptr<FluidSolver> m_solver;

    // Prostor simulacije [0,1]^3 (z gore) -> svijet renderera (y gore); domena stoji na podu, centar u (0, 0, 0).
    float     m_worldSize = 2.0f;
    glm::mat4 m_simToWorld{1.0f};

    // --- racun (nit simulacije) ---
    std::thread         m_thread;
    std::atomic<bool>   m_quit{false};
    std::atomic<bool>   m_computeDone{false};
    std::atomic<bool>   m_solverReady{false};   // solver se pravi u niti, kad scena prvi put postane aktivna
    bool                m_objectsBuilt = false; // prepreka / model dodani u scenu (glavna nit)
    std::atomic<bool>   m_ramFull{false};
    std::atomic<int>    m_stepDone{0};
    std::atomic<double> m_stepMs{0.0};
    std::atomic<std::int64_t> m_lastActiveNs{0};   // racun stoji dok scena nije aktivna
    std::string         m_error;                    // pod m_solidMutex
    int                 m_steps = 0, m_every = 5;
    FrameStore          m_store;
    // Maska prepreke po frameu, samo kad se prepreka mijenja (animirani model, S12); inace jedna.
    mutable std::mutex  m_solidMutex;
    std::vector<std::vector<std::uint8_t>> m_solidFrames;
    void ComputeLoop();
    void KeepFrame();

    // --- pustanje (glavna nit) ---
    double m_playTime = 0.0;   // [s] vrijeme simulacije
    float  m_speed = 1.0f;     // 1 = stvarno vrijeme simulacije
    bool   m_playing = true;
    bool   m_loop = true;
    double m_uploadedTime = -1.0;
    std::vector<float> m_c0, m_t0, m_c1, m_t1, m_c, m_theta;
    void UpdatePlayback(float deltaTime);

    // --- snimci ---
    std::string m_autoShotPath;
    float       m_autoShotTime = 0.0f;
    bool        m_shotRequested = false;   // F12
    bool SaveScreenshot(const std::string& path) const;
    /// Slika scene (bez UI-ja) iz zadnjeg bafera, redovi odozgo nadolje.
    bool ReadViewport(std::vector<std::uint8_t>& rgb, int& w, int& h) const;

    // --- snimanje animacije (AVI / GIF) ---
    // Pustanje ide fiksnim korakom brzina / fps po frameu videa (neovisno o brzini racunara); ako racun jos nije
    // stigao do sljedeceg trenutka, snimanje ceka.
    enum class RecKind { None, Avi, Gif };
    RecKind     m_rec = RecKind::None;
    std::string m_recPath;
    double      m_recTime = 0.0, m_recEnd = 0.0;
    float       m_recFps = 30.0f;
    float       m_gifScale = 0.5f;
    int         m_recW = 0, m_recH = 0;
    bool        m_recQuit = false;
    std::unique_ptr<MjpegAviWriter> m_avi;
    std::unique_ptr<GifWriter>      m_gif;
    std::vector<std::uint8_t>       m_recRgb, m_recSmall, m_recJpeg;
    std::string m_recStatus;
    std::string m_autoRecPath;
    float       m_autoRecMax = 0.0f;
    bool        m_autoRecQuit = false;
    void StartRecording(const std::string& path, double maxSeconds, bool quitAfter);
    void CaptureRecordingFrame();
    void StopRecording();
    double TotalTime() const { return m_steps * static_cast<double>(m_cfg.dt); }

    // --- kamera misem (kao ParaView): lijevo okretanje oko tacke, srednje/Shift pomjeranje, tockic zoom ---
    bool      m_dragRotate = false, m_dragPan = false;
    double    m_dragX = 0.0, m_dragY = 0.0;
    glm::vec3 m_orbitTarget{0.0f, 1.0f, 0.0f};
    void UpdateMouseOrbit();
    void ApplyScrollZoom();

    // --- prikaz ---
    VolumeRenderer m_volume;
    FxaaPass       m_fxaa;
    bool           m_fxaaOn = true;
    void ApplySceneStyle();
    VolumeStyle    m_style;
    bool           m_volumeReady = false;
    glm::vec3      m_lightDir{-0.45f, -1.0f, -0.35f};
    glm::vec3      m_lightColor{1.0f, 0.96f, 0.88f};
    glm::vec3      m_cameraAnchor{0.0f, 1.0f, 0.0f};

    std::shared_ptr<ShaderProgram> m_meshShader;
    std::shared_ptr<Material>      m_baseMaterial;
    std::vector<std::unique_ptr<MaterialInstance>> m_materials;
    std::vector<std::shared_ptr<Mesh>> m_meshes;

    MaterialInstance* CreateMaterial(const char* name, glm::vec3 albedo, float metallic, float roughness);
    void AddMeshItem(const std::shared_ptr<Mesh>& mesh, const MaterialInstance* material, glm::vec3 translation,
                     glm::vec3 scale, bool castShadow = true);
    void BuildRoom();
    void BuildObstacles();

    // Izgled iz naseg viewera (kamera, vatra, animirani model)
    SceneStyle m_sceneStyle;

    // Animirani model (S12): ista topologija u svim uzorcima, polozaji po vremenu simulacije. Svaki trougao je
    // nacrtan dvaput (lice i nalicje), jer su krila jednostruka povrs, a renderer odsijeca zadnje strane.
    AnimatedMesh              m_anim;
    std::shared_ptr<Mesh>     m_animMesh;
    std::vector<VertexPNT>    m_animVerts;
    std::vector<float>        m_animPos;
    std::vector<glm::vec3>    m_animNormals;
    double                    m_animTime = -1.0;
    bool BuildAnimatedModel(const std::string& dir);
    void UpdateAnimatedModel(double t);
};
