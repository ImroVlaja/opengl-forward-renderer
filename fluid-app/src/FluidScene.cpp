#include "FluidScene.h"

#include "assets/AssetImporter.h"
#include "core/IInputProvider.h"
#include "core/Material.h"
#include "core/Mesh.h"
#include "core/MeshData.h"
#include "core/ShaderProgram.h"
#include "core/Texture2D.h"
#include "scene/LightBuilder.h"

// simulacija (fluid_core)
#include "FluidSolver.h"
#include "Mesh.h"
#include "Parallel.h"

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#include <glm/gtc/matrix_transform.hpp>
#include <imgui.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

namespace {

std::int64_t NowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Tockic misa: vlastiti callback (prethodni, renderera i ImGui-ja, i dalje se zove), jer renderer tockicem samo
// malo mijenja FOV. Ovdje tockic primice / odmice kameru tacki oko koje se okrece.
GLFWscrollfun g_prevScroll = nullptr;
double        g_scrollAccum = 0.0;
bool          g_scrollInstalled = false;

void ScrollCallback(GLFWwindow* win, double xoff, double yoff)
{
    if (g_prevScroll) g_prevScroll(win, xoff, yoff);
    g_scrollAccum += yoff;
}

void InstallScrollCallback()
{
    if (g_scrollInstalled) return;
    GLFWwindow* win = glfwGetCurrentContext();
    if (!win) return;
    g_prevScroll = glfwSetScrollCallback(win, ScrollCallback);
    g_scrollInstalled = true;
}

void AddSubMesh(MeshData& data, const char* name)
{
    SubMesh subMesh;
    subMesh.name = name;
    subMesh.indexByteOffset = 0;
    subMesh.indexCount = static_cast<uint32_t>(data.indices.size());
    subMesh.baseVertex = 0;
    subMesh.materialIndex = 0;
    subMesh.hasTangents = true;
    data.submeshes.push_back(subMesh);
}

MeshData BuildPlane(float halfExtent)
{
    MeshData data;
    data.name = "FluidFloor";
    data.vertices = {
        {{-halfExtent, 0.0f, -halfExtent}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{ halfExtent, 0.0f, -halfExtent}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{ halfExtent, 0.0f,  halfExtent}, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
        {{-halfExtent, 0.0f,  halfExtent}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}},
    };
    data.indices = {0, 2, 1, 0, 3, 2};
    AddSubMesh(data, "Plane");
    return data;
}

/// Mreza prepreke iz simulacije (koordinate simulacije) -> MeshData u svijetu renderera.
/// Glatke normale kao vtkPolyDataNormals u nasem vieweru: normala ugla trougla je zbir normala susjednih
/// trouglova (tezina = povrsina) koji sa njim zaklapaju manje od 60 stepeni, pa su oble povrsine (cajnik, kugla)
/// glatke, a ostre ivice (kutija, dno cajnika) ostaju ostre.
MeshData BuildFromTriMesh(const TriMesh& tm, const glm::mat4& simToWorld)
{
    MeshData data;
    data.name = "FluidObstacle";
    const std::size_t nv = tm.v.size(), nt = tm.t.size();
    std::vector<glm::vec3> pos(nv);
    for (std::size_t i = 0; i < nv; ++i)
        pos[i] = glm::vec3(simToWorld * glm::vec4(float(tm.v[i].x), float(tm.v[i].y), float(tm.v[i].z), 1.0f));

    std::vector<glm::vec3> faceN(nt);        // nenormalizovana (duzina = 2 x povrsina)
    std::vector<std::vector<uint32_t>> around(nv);
    for (std::size_t f = 0; f < nt; ++f) {
        const auto& t = tm.t[f];
        faceN[f] = glm::cross(pos[t[1]] - pos[t[0]], pos[t[2]] - pos[t[0]]);
        for (int a = 0; a < 3; ++a) around[t[a]].push_back(static_cast<uint32_t>(f));
    }

    const float cosCrease = std::cos(glm::radians(60.0f));
    data.vertices.reserve(nt * 3);
    data.indices.reserve(nt * 3);
    for (std::size_t f = 0; f < nt; ++f) {
        const float len = glm::length(faceN[f]);
        if (len < 1e-12f) continue;
        const glm::vec3 nf = faceN[f] / len;
        const auto& t = tm.t[f];
        const glm::vec3 tangent = glm::normalize(pos[t[1]] - pos[t[0]]);
        const uint32_t base = static_cast<uint32_t>(data.vertices.size());
        for (int a = 0; a < 3; ++a) {
            glm::vec3 n(0.0f);
            for (uint32_t g : around[t[a]]) {
                const float lg = glm::length(faceN[g]);
                if (lg > 1e-12f && glm::dot(faceN[g] / lg, nf) >= cosCrease) n += faceN[g];
            }
            const float ln = glm::length(n);
            data.vertices.push_back({pos[t[a]], ln > 1e-12f ? n / ln : nf, {0.0f, 0.0f}, glm::vec4(tangent, 1.0f)});
        }
        data.indices.insert(data.indices.end(), {base, base + 1, base + 2});
    }
    AddSubMesh(data, "Obstacle");
    return data;
}

std::string ResolveSimPath(const std::string& path)
{
    if (path.rfind("builtin:", 0) == 0) return path;
    namespace fs = std::filesystem;
    if (fs::exists(path)) return path;
    const fs::path alt = fs::path(FLUID_SIM_DIR) / path;
    return fs::exists(alt) ? alt.string() : path;
}

} // namespace

FluidScene::FluidScene(ScenarioId id, int n, Options opt)
    : m_id(id), m_n(n), m_opt(opt)
{
}

FluidScene::~FluidScene()
{
    m_quit = true;
    if (m_thread.joinable()) m_thread.join();
}

bool FluidScene::Setup()
{
    m_cfg = makeScenario(m_id, m_n);
    applyVizSettings(m_cfg);
    m_steps = m_opt.steps > 0 ? m_opt.steps : m_cfg.steps;
    m_every = m_opt.every > 0 ? m_opt.every : 2;
    if (m_cfg.hasMesh) m_cfg.mesh.path = ResolveSimPath(m_cfg.mesh.path);
    m_sceneStyle = sceneStyleFor(m_id);
    ApplySceneStyle();
    SetSceneName(m_sceneStyle.title.empty() ? m_cfg.name : m_sceneStyle.title);

    // Simulacija (x, y, z), z gore -> svijet (X, Y, Z), y gore: X = S(x - 0.5), Y = S z, Z = -S(y - 0.5).
    // Rotacija -90 stepeni oko x (determinanta +1, pa orijentacija trouglova ostaje ista).
    const float s = m_worldSize;
    m_simToWorld = glm::mat4(1.0f);
    m_simToWorld[0] = glm::vec4(s, 0.0f, 0.0f, 0.0f);
    m_simToWorld[1] = glm::vec4(0.0f, 0.0f, -s, 0.0f);
    m_simToWorld[2] = glm::vec4(0.0f, s, 0.0f, 0.0f);
    m_simToWorld[3] = glm::vec4(-0.5f * s, 0.0f, 0.5f * s, 1.0f);

    m_meshShader = AssetImporter::LoadShader("assets/shaders/mesh.vert", "assets/shaders/mesh.frag");
    if (!m_meshShader || !m_meshShader->IsValid()) {
        spdlog::error("[FluidScene] Mesh shader failed to load");
        return false;
    }
    m_baseMaterial = std::make_shared<Material>(m_meshShader);
    m_baseMaterial->SetVec4("u_TintColor", {1.0f, 1.0f, 1.0f, 1.0f});
    m_baseMaterial->SetFloat("u_AoStrength", 1.0f);

    m_volumeReady = m_volume.Initialize();
    if (!m_volumeReady) return false;
    if (!m_fxaa.Initialize()) m_fxaaOn = false;

    BuildRoom();

    // Nit krece odmah, ali solver pravi (vokselizacija prepreke, ucitavanje animacije) i racuna tek kad scena
    // postane aktivna (vidi ComputeLoop): start programa je brz i bez obzira na broj scenarija.
    m_thread = std::thread(&FluidScene::ComputeLoop, this);
    return true;
}

void FluidScene::ApplySceneStyle()
{
    // Slojevi volumena iz naseg viewera: {c} ili, uz vatru, {dim, vatra}.
    const auto convert = [](const VolumeLayerStyle& in) {
        TransferLayer t;
        t.colors.clear();
        for (const auto& p : in.colors)
            t.colors.push_back({float(p.x), glm::vec3(float(p.r), float(p.g), float(p.b))});
        t.opacity.clear();
        for (const auto& p : in.opacity) t.opacity.push_back({float(p.x), float(p.a)});
        t.shade = in.shade;
        t.ambient = float(in.ambient);
        t.diffuse = float(in.diffuse);
        return t;
    };
    const auto& layers = m_sceneStyle.layers;
    if (!layers.empty()) m_style.smoke = convert(layers[0]);
    m_style.fire = m_sceneStyle.fire && layers.size() > 1;
    if (m_style.fire) m_style.fireLayer = convert(layers[1]);
    m_style.boxColor = glm::vec3(float(m_sceneStyle.boxColor[0]), float(m_sceneStyle.boxColor[1]),
                                 float(m_sceneStyle.boxColor[2]));
    m_style.boxOpacity = static_cast<float>(m_sceneStyle.boxOpacity);
    m_style.waterLevel = static_cast<float>(m_sceneStyle.waterLevel);
    ++m_style.version;
}

MaterialInstance* FluidScene::CreateMaterial(const char* name, glm::vec3 albedo, float metallic, float roughness)
{
    auto material = std::make_unique<MaterialInstance>(m_baseMaterial);
    material->SetName(name);
    material->SetVec3("u_AlbedoColor", albedo);
    material->SetFloat("u_MetallicValue", metallic);
    material->SetFloat("u_RoughnessValue", roughness);
    material->SetVec3("u_EmissiveColor", glm::vec3(0.0f));
    material->SetFloat("u_EmissiveStrength", 1.0f);
    MaterialInstance* raw = material.get();
    m_materials.push_back(std::move(material));
    return raw;
}

void FluidScene::AddMeshItem(const std::shared_ptr<Mesh>& mesh, const MaterialInstance* material,
                             glm::vec3 translation, glm::vec3 scale, bool castShadow)
{
    RenderItem item;
    item.meshMulti = mesh.get();
    item.subMeshIndex = 0;
    item.material = material;
    item.transform.SetTranslation(translation);
    item.transform.SetScale(scale);
    item.flags.castShadow = castShadow;
    item.flags.receiveShadow = true;
    AddObject(item);
}

void FluidScene::BuildRoom()
{
    // Pozadina i okvir kao u nasem vieweru (SceneStyle).
    const double* bg = m_sceneStyle.background;
    const bool water = m_sceneStyle.waterLevel > 0.0;
    if (water)   // S4, S5: umjesto bijele pozadine iz viewera tamno plava, uz tamni sto ispod posude
        SetClearColor({0.055f, 0.075f, 0.11f, 1.0f});
    else
        SetClearColor({float(bg[0]), float(bg[1]), float(bg[2]), 1.0f});
    m_style.showBox = m_sceneStyle.showBox || m_sceneStyle.animatedDir.empty();
    SetSkyboxVisible(false);
    SetAmbientLight({0.045f, 0.052f, 0.060f}, 0.65f);

    auto& lights = GetLights();
    lights.Clear();
    lights.SetDirectionalLight(DirectionalLightBuilder()
                                   .Direction(m_lightDir)
                                   .Color(m_lightColor)
                                   .Intensity(2.4f)
                                   .CastShadow(true)
                                   .ShadowResolution(2048, 2048)
                                   .ShadowBias(0.0045f, 0.025f)
                                   .PCFRadius(1)
                                   .Name("Sun")
                                   .Build());
    lights.AddPointLight(PointLightBuilder()
                             .Position({-4.4f, 3.4f, 4.2f})
                             .Color({0.55f, 0.70f, 1.0f})
                             .Intensity(2.0f)
                             .Radius(14.0f)
                             .Name("CoolFill")
                             .Build());

    // Kamera kao u nasem vieweru (SceneStyle, koordinate simulacije), samo prevedena u svijet renderera.
    const auto toWorld = [this](const double* p) {
        return glm::vec3(m_simToWorld * glm::vec4(float(p[0]), float(p[1]), float(p[2]), 1.0f));
    };
    Camera cam;
    cam.SetPosition(toWorld(m_sceneStyle.camPos));
    cam.SetTarget(toWorld(m_sceneStyle.camFocal));
    cam.SetFOV(static_cast<float>(m_sceneStyle.viewAngle) + 8.0f);   // malo sire: prozor je sirok (16:9)
    // Scena je mala (domena 2 m): blizak "far" zbija kaskade sjena oko nje, pa sjene nisu kockaste.
    cam.SetClipPlanes(0.05f, 25.0f);
    SetCamera(cam);
    m_cameraAnchor = toWorld(m_sceneStyle.camFocal);
    m_orbitTarget = m_cameraAnchor;

    auto plane = std::make_shared<Mesh>(BuildPlane(1.0f));
    m_meshes.push_back(plane);
    auto* floorMat = water ? CreateMaterial("mat_fluid_table", {0.10f, 0.075f, 0.06f}, 0.0f, 0.7f)
                           : CreateMaterial("mat_fluid_floor", {0.035f, 0.038f, 0.045f}, 0.0f, 0.9f);
    if (m_sceneStyle.showFloor || water)
        AddMeshItem(plane, floorMat, {0.0f, -0.005f, 0.0f}, {8.0f, 1.0f, 8.0f}, false);
}

void FluidScene::BuildObstacles()
{
    const TriMesh& tm = m_solver->obstacleMesh();
    if (tm.empty()) return;
    auto mesh = std::make_shared<Mesh>(BuildFromTriMesh(tm, m_simToWorld));
    m_meshes.push_back(mesh);
    auto* mat = CreateMaterial("mat_fluid_obstacle", {0.72f, 0.30f, 0.22f}, 0.0f, 0.55f);
    AddMeshItem(mesh, mat, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
}

bool FluidScene::BuildAnimatedModel(const std::string& dir)
{
    try {
        m_anim = loadAnimatedMesh(dir);
    } catch (const std::exception& e) {
        spdlog::warn("[FluidScene] Animirani model {}: {}; crta se prepreka", dir, e.what());
        return false;
    }
    if (m_anim.empty()) return false;

    const std::size_t np = m_anim.pointCount;
    const std::size_t nt = m_anim.triMaterial.size();
    MeshData data;
    data.name = "AnimatedModel";
    data.vertices.resize(2 * np);   // [0, np): lice, [np, 2np): nalicje (obrnute normale)
    for (std::size_t i = 0; i < np; ++i) {
        const glm::vec2 uv(m_anim.uv[2 * i], m_anim.uv[2 * i + 1]);
        data.vertices[i].uv = uv;
        data.vertices[np + i].uv = uv;
    }

    // Jedan submesh po materijalu (teksturi); u svakom prvo lica, pa nalicja sa obrnutim redoslijedom vrhova.
    auto* plain = CreateMaterial("mat_model_plain", {0.78f, 0.78f, 0.82f}, 0.0f, 0.7f);
    for (std::size_t mat = 0; mat < std::max<std::size_t>(1, m_anim.textures.size()); ++mat) {
        SubMesh sm;
        sm.name = "model_" + std::to_string(mat);
        sm.indexByteOffset = static_cast<uint32_t>(data.indices.size() * sizeof(uint32_t));
        for (std::size_t t = 0; t < nt; ++t) {
            if (m_anim.triMaterial[t] != mat) continue;
            const uint32_t a = m_anim.tris[3 * t], b = m_anim.tris[3 * t + 1], c = m_anim.tris[3 * t + 2];
            data.indices.insert(data.indices.end(), {a, b, c});
            data.indices.insert(data.indices.end(), {uint32_t(np + a), uint32_t(np + c), uint32_t(np + b)});
        }
        sm.indexCount = static_cast<uint32_t>(data.indices.size() * sizeof(uint32_t) - sm.indexByteOffset) / 4;
        sm.baseVertex = 0;
        sm.materialIndex = static_cast<uint32_t>(mat);
        sm.hasTangents = false;
        if (sm.indexCount > 0) data.submeshes.push_back(sm);
    }
    if (!data.IsValid()) return false;

    m_animMesh = std::make_shared<Mesh>(data);
    m_meshes.push_back(m_animMesh);
    m_animVerts = data.vertices;
    UpdateAnimatedModel(0.0);

    for (uint32_t i = 0; i < m_animMesh->SubMeshCount(); ++i) {
        const std::size_t mat = m_animMesh->GetSubMesh(i).materialIndex;
        MaterialInstance* material = plain;
        if (mat < m_anim.textures.size() && !m_anim.textures[mat].empty()) {
            auto tex = AssetImporter::LoadTexture(m_anim.textures[mat], TextureColorSpace::sRGB);
            if (tex) {
                material = CreateMaterial(("mat_model_" + std::to_string(mat)).c_str(), {1.0f, 1.0f, 1.0f}, 0.0f, 0.75f);
                material->SetTexture(TextureSlot::Albedo, tex);
            }
        }
        RenderItem item;
        item.meshMulti = m_animMesh.get();
        item.subMeshIndex = i;
        item.material = material;
        item.flags.castShadow = true;
        item.flags.receiveShadow = true;
        AddObject(item);
    }
    spdlog::info("[FluidScene] Animirani model: {} tacaka, {} trouglova, {} uzoraka", np, nt, m_anim.frames.size());
    return true;
}

void FluidScene::UpdateAnimatedModel(double t)
{
    if (!m_animMesh || t == m_animTime) return;
    m_anim.positionsAt(t, m_animPos);
    const std::size_t np = m_anim.pointCount;
    if (m_animPos.size() != 3 * np) return;

    for (std::size_t i = 0; i < np; ++i) {
        const glm::vec3 p(m_simToWorld * glm::vec4(m_animPos[3 * i], m_animPos[3 * i + 1], m_animPos[3 * i + 2], 1.0f));
        m_animVerts[i].position = p;
        m_animVerts[np + i].position = p;
    }
    // Glatke normale: zbir normala trouglova oko tacke (tezina = povrsina).
    m_animNormals.assign(np, glm::vec3(0.0f));
    for (std::size_t t3 = 0; t3 + 2 < m_anim.tris.size(); t3 += 3) {
        const uint32_t a = m_anim.tris[t3], b = m_anim.tris[t3 + 1], c = m_anim.tris[t3 + 2];
        const glm::vec3 n = glm::cross(m_animVerts[b].position - m_animVerts[a].position,
                                       m_animVerts[c].position - m_animVerts[a].position);
        m_animNormals[a] += n;
        m_animNormals[b] += n;
        m_animNormals[c] += n;
    }
    for (std::size_t i = 0; i < np; ++i) {
        const float len = glm::length(m_animNormals[i]);
        const glm::vec3 n = len > 1e-12f ? m_animNormals[i] / len : glm::vec3(0.0f, 1.0f, 0.0f);
        m_animVerts[i].normal = n;
        m_animVerts[np + i].normal = -n;
    }
    m_animMesh->UpdateVertices(m_animVerts);
    m_animTime = t;
}

void FluidScene::KeepFrame()
{
    const Grid3D& g = m_solver->grid();
    const int step = m_solver->stepCount();
    const double t = step * static_cast<double>(m_cfg.dt);
    static const std::vector<float> none;
    const double maxBytes = m_opt.maxRamMB * 1048576.0;
    if (m_store.bytes() >= maxBytes) { m_ramFull = true; return; }

    // Maska prepreke: za animirani model po frameu, inace samo jednom. Upisuje se prije frame-a, da prikaz
    // nikad ne vidi frame bez maske.
    {
        std::lock_guard<std::mutex> lock(m_solidMutex);
        if (m_cfg.animation.enabled || m_solidFrames.empty()) m_solidFrames.push_back(g.solid);
    }
    m_store.add(step, t, g.c, m_cfg.useTemperature ? g.theta : none);
}

void FluidScene::ComputeLoop()
{
    using clock = std::chrono::steady_clock;
    if (openmpAvailable()) {
        setThreadCount(s_ompThreads > 0 ? s_ompThreads : std::max(1, maxThreadCount() - 1));
        setLoopSchedule("static");
    }

    try {
        while (!m_quit && NowNs() - m_lastActiveNs.load() > 300'000'000)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (m_quit) return;
        spdlog::info("[FluidScene] {} N = {}: pripremam simulaciju", m_cfg.name, m_n);
        m_solver = std::make_unique<FluidSolver>(m_cfg);
        m_solver->setOpenMP(openmpAvailable());
        KeepFrame();   // frame 0 (pocetno stanje)
        m_solverReady = true;

        while (!m_quit && m_stepDone < m_steps && !m_ramFull) {
            const bool active = NowNs() - m_lastActiveNs.load() < 300'000'000;   // 0.3 s
            if (!active) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }
            const auto t0 = clock::now();
            m_solver->step();
            m_stepMs = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
            const int done = m_solver->stepCount();
            m_stepDone = done;
            if (m_solver->diagnosticsCount() > 0 && !m_solver->lastDiagnostics().ok()) {
                std::lock_guard<std::mutex> lock(m_solidMutex);
                m_error = "nevazece vrijednosti (NaN/Inf) u koraku " + std::to_string(done);
                break;
            }
            if (done % m_every == 0 || done == m_steps) KeepFrame();
            if (done % 100 == 0)
                spdlog::info("[FluidScene] {} korak {}/{}: {:.1f} ms po koraku", m_cfg.name, done, m_steps,
                             m_stepMs.load());
        }
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(m_solidMutex);
        m_error = e.what();
    }
    spdlog::info("[FluidScene] {}: racun gotov, {} frameova, {:.0f} MB", m_cfg.name, m_store.size(),
                 m_store.bytes() / 1048576.0);
    m_computeDone = true;
}

void FluidScene::UpdatePlayback(float deltaTime)
{
    const std::size_t count = m_store.size();
    if (count == 0) return;
    const double tLast = m_store.info(count - 1).time;

    if (m_playing) m_playTime += static_cast<double>(deltaTime) * m_speed;
    if (m_playTime >= tLast) {
        // Kraj izracunatog: dok racun traje, prikaz ceka na zadnjem frameu; poslije ide ispocetka (ili stoji).
        if (m_computeDone && m_loop && m_playing && tLast > 0.0) m_playTime = 0.0;
        else m_playTime = tLast;
    }
    if (m_playTime < 0.0) m_playTime = 0.0;
    if (m_playTime == m_uploadedTime) return;

    // Frame i: zadnji sa vremenom <= m_playTime (frameovi su ravnomjerni, pa je to procjena + popravka).
    const double dtFrame = m_cfg.dt * m_every;
    std::size_t i = std::min(count - 1, static_cast<std::size_t>(m_playTime / dtFrame));
    while (i > 0 && m_store.info(i).time > m_playTime) --i;
    while (i + 1 < count && m_store.info(i + 1).time <= m_playTime) ++i;

    FrameStore::Info info0, info1;
    if (!m_store.get(i, m_c0, m_t0, info0)) return;
    const std::vector<float>* c = &m_c0;
    const std::vector<float>* th = &m_t0;
    if (i + 1 < count && m_store.get(i + 1, m_c1, m_t1, info1) && info1.time > info0.time) {
        const float w = static_cast<float>((m_playTime - info0.time) / (info1.time - info0.time));
        m_c.resize(m_c0.size());
        for (std::size_t k = 0; k < m_c0.size(); ++k) m_c[k] = m_c0[k] + w * (m_c1[k] - m_c0[k]);
        m_theta.resize(m_t0.size());
        if (m_t1.size() == m_t0.size())
            for (std::size_t k = 0; k < m_t0.size(); ++k) m_theta[k] = m_t0[k] + w * (m_t1[k] - m_t0[k]);
        else
            m_theta = m_t0;
        c = &m_c;
        th = &m_theta;
    }

    std::lock_guard<std::mutex> lock(m_solidMutex);
    const std::size_t si = std::min(i, m_solidFrames.size() - 1);
    m_volume.Upload(m_n, *c, *th, m_solidFrames[si]);
    m_uploadedTime = m_playTime;
}

void FluidScene::OnUpdate(float deltaTime, IInputProvider& input)
{
    m_lastActiveNs = NowNs();

    InstallScrollCallback();
    glm::vec3 moveDirXZ{0.0f};
    const float fov = GetCamera().GetFOV();   // tockic renderera mijenja FOV; zoom je ovdje (ApplyScrollZoom)
    UpdateStandardCameraAndPlayer(deltaTime, input, m_cameraAnchor, moveDirXZ, 0.0f);
    GetCamera().SetFOV(fov);
    // Automatski snimak (--shot / --video / --gif) ide bez misa, da kamera bude ista kao u scenariju.
    const bool automatic = !m_autoShotPath.empty() || !m_autoRecPath.empty() || m_recQuit;
    if (!automatic) {
        if (!input.IsMouseCaptured()) UpdateMouseOrbit();   // TAB / desni klik i dalje rade kao prije (slobodan let)
        ApplyScrollZoom();
    }

    if (!input.ShouldBlockKeyboard()) {
        if (input.IsKeyPressed(GLFW_KEY_P)) m_playing = !m_playing;
        if (input.IsKeyPressed(GLFW_KEY_R)) m_playTime = 0.0;
        if (input.IsKeyPressed(GLFW_KEY_F12)) m_shotRequested = true;
        if (input.IsKeyPressed(GLFW_KEY_F9)) {
            if (m_rec != RecKind::None) StopRecording();
            else StartRecording("snimci/" + m_cfg.name + ".avi", 0.0, false);
        }
    }

    if (!m_autoRecPath.empty() && m_solverReady) {
        StartRecording(m_autoRecPath, m_autoRecMax, m_autoRecQuit);
        m_autoRecPath.clear();
    }
    if (m_rec != RecKind::None) {
        // Snimanje: vrijeme ide fiksnim korakom (CaptureRecordingFrame), a ovdje samo ceka racun ako kasni.
        m_playing = false;
        const double computed = m_store.size() > 0 ? m_store.info(m_store.size() - 1).time : 0.0;
        m_playTime = std::min(m_recTime, computed);
    }

    // Uz --shot: pustanje ide brzinom racuna, da snimak bude bas u zadanom trenutku simulacije.
    if (!m_autoShotPath.empty()) {
        m_playing = false;
        m_playTime = std::min<double>(m_autoShotTime, m_stepDone.load() * static_cast<double>(m_cfg.dt));
    }

    if (m_solverReady && !m_objectsBuilt) {
        // Prepreka / model u sceni (GL objekti se prave u glavnoj niti).
        const bool animated = !m_sceneStyle.animatedDir.empty() &&
                              BuildAnimatedModel(ResolveSimPath("models/" + m_sceneStyle.animatedDir));
        if (!animated) BuildObstacles();
        m_objectsBuilt = true;
    }
    if (m_volumeReady) UpdatePlayback(deltaTime);
    UpdateAnimatedModel(m_playTime);
}

void FluidScene::UpdateMouseOrbit()
{
    GLFWwindow* win = glfwGetCurrentContext();
    if (!win) return;
    double x = 0.0, y = 0.0;
    glfwGetCursorPos(win, &x, &y);
    const bool overUi = ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse;
    const bool left = glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    const bool middle = glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
    const bool shift = glfwGetKey(win, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                       glfwGetKey(win, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
    const bool wantPan = middle || (left && shift);
    const bool wantRotate = left && !shift;

    Camera& cam = GetCamera();
    // Pocetak povlacenja (ne preko UI prozora): tacka okretanja je na istoj udaljenosti kao prije, ispred kamere,
    // pa kamera ne skace ni nakon slobodnog leta (WASD / TAB).
    if ((wantRotate && !m_dragRotate) || (wantPan && !m_dragPan)) {
        if (overUi) return;
        const float dist = std::max(0.3f, glm::length(cam.GetPosition() - m_orbitTarget));
        m_orbitTarget = cam.GetPosition() + cam.GetForward() * dist;
        m_dragX = x;
        m_dragY = y;
    }
    m_dragRotate = wantRotate;
    m_dragPan = wantPan;
    if (!m_dragRotate && !m_dragPan) return;

    const float dx = static_cast<float>(x - m_dragX), dy = static_cast<float>(y - m_dragY);
    m_dragX = x;
    m_dragY = y;
    if (dx == 0.0f && dy == 0.0f) return;

    glm::vec3 offset = cam.GetPosition() - m_orbitTarget;
    const float dist = glm::length(offset);
    if (m_dragRotate) {
        // azimut oko svjetske vertikale, elevacija oko desne ose kamere (bez prelaska preko pola)
        const float kRad = 0.008f;
        const glm::vec3 up(0.0f, 1.0f, 0.0f);
        offset = glm::vec3(glm::rotate(glm::mat4(1.0f), -dx * kRad, up) * glm::vec4(offset, 0.0f));
        const glm::vec3 right = glm::normalize(glm::cross(up, offset));
        const float elev = std::asin(std::clamp(offset.y / dist, -1.0f, 1.0f));
        const float dElev = std::clamp(dy * kRad, -1.45f - elev, 1.45f - elev);
        offset = glm::vec3(glm::rotate(glm::mat4(1.0f), -dElev, right) * glm::vec4(offset, 0.0f));
        cam.SetPosition(m_orbitTarget + offset);
        cam.SetTarget(m_orbitTarget);
    } else {
        int wh = 0, ww = 0;
        glfwGetFramebufferSize(win, &ww, &wh);
        const float k = 2.0f * dist * std::tan(glm::radians(cam.GetFOV()) * 0.5f) / std::max(1, wh);
        const glm::vec3 shiftW = (-cam.GetRight() * dx + cam.GetUp() * dy) * k;
        m_orbitTarget += shiftW;
        cam.SetPosition(cam.GetPosition() + shiftW);
    }
}

void FluidScene::ApplyScrollZoom()
{
    const double scroll = g_scrollAccum;
    g_scrollAccum = 0.0;
    if (scroll == 0.0) return;
    if (ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse) return;   // tockic nad panelom (klizaci)
    Camera& cam = GetCamera();
    // tacka okretanja ostaje ispred kamere na istoj udaljenosti (kao kod povlacenja)
    const float dist = std::max(0.3f, glm::length(cam.GetPosition() - m_orbitTarget));
    m_orbitTarget = cam.GetPosition() + cam.GetForward() * dist;
    const float newDist = std::clamp(dist * std::pow(0.88f, static_cast<float>(scroll)), 0.15f, 20.0f);
    cam.SetPosition(m_orbitTarget - cam.GetForward() * newDist);
}

void FluidScene::OnPostRender()
{
    if (!m_volumeReady) return;
    const Camera& cam = GetCamera();
    m_volume.Draw(cam.GetView(), cam.GetProjection(), cam.GetPosition(), m_simToWorld,
                  glm::normalize(m_lightDir), m_lightColor, m_style);
}

bool FluidScene::ReadViewport(std::vector<std::uint8_t>& rgb, int& w, int& h) const
{
    // Poziva se iz OnImGuiRender: post-process je vec u zadnjem baferu, ImGui jos nije nacrtan, a viewport je
    // pravougaonik scene (bez bocne trake).
    GLint vp[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_VIEWPORT, vp);
    w = vp[2];
    h = vp[3];
    if (w <= 0 || h <= 0) return false;
    const std::size_t row = static_cast<std::size_t>(w) * 3;
    rgb.resize(row * h);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glReadBuffer(GL_BACK);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(vp[0], vp[1], w, h, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    // OpenGL daje redove odozdo nagore
    std::vector<std::uint8_t> tmp(row);
    for (int y = 0; y < h / 2; ++y) {
        std::uint8_t* a = rgb.data() + row * y;
        std::uint8_t* b = rgb.data() + row * (h - 1 - y);
        std::copy(a, a + row, tmp.data());
        std::copy(b, b + row, a);
        std::copy(tmp.data(), tmp.data() + row, b);
    }
    return true;
}

bool FluidScene::SaveScreenshot(const std::string& path) const
{
    std::vector<std::uint8_t> px;
    int w = 0, h = 0;
    if (!ReadViewport(px, w, h)) return false;
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    stbi_flip_vertically_on_write(0);
    const bool ok = stbi_write_png(path.c_str(), w, h, 3, px.data(), w * 3) != 0;
    spdlog::info("[FluidScene] Snimak {} ({}x{}){}", path, w, h, ok ? "" : " NIJE upisan");
    return ok;
}

void FluidScene::StartRecording(const std::string& path, double maxSeconds, bool quitAfter)
{
    StopRecording();
    const std::string ext = std::filesystem::path(path).extension().string();
    m_rec = (ext == ".gif" || ext == ".GIF") ? RecKind::Gif : RecKind::Avi;
    m_recPath = path;
    m_recTime = 0.0;
    m_recEnd = maxSeconds > 0.0 ? std::min(maxSeconds, TotalTime()) : TotalTime();
    m_recQuit = quitAfter;
    m_recW = m_recH = 0;   // velicina se uzima sa prvog framea
    m_recStatus = "Snimam " + path;
    spdlog::info("[FluidScene] Snimanje {} (0 .. {:.2f} s, brzina {:.2f}x, {} fps)", path, m_recEnd, m_speed, m_recFps);
}

void FluidScene::StopRecording()
{
    if (m_rec == RecKind::None) return;
    int frames = 0;
    bool ok = false;
    if (m_avi) { frames = m_avi->frames(); ok = m_avi->close(); }
    if (m_gif) { frames = m_gif->frames(); ok = m_gif->close(); }
    m_avi.reset();
    m_gif.reset();
    m_rec = RecKind::None;
    m_playing = true;
    m_recStatus = (ok ? "Snimljeno: " : "Snimanje NIJE uspjelo: ") + m_recPath + " (" + std::to_string(frames) + " frameova)";
    spdlog::info("[FluidScene] {}", m_recStatus);
    if (m_recQuit) glfwSetWindowShouldClose(glfwGetCurrentContext(), GLFW_TRUE);
}

void FluidScene::CaptureRecordingFrame()
{
    // Frame se snima tek kad je prikazano bas vrijeme m_recTime (racun je stigao do njega).
    if (m_rec == RecKind::None || m_uploadedTime < m_recTime - 1e-9) return;
    int fullW = 0, fullH = 0;
    if (!ReadViewport(m_recRgb, fullW, fullH)) return;
    if (m_recW == 0) {
        m_recW = fullW & ~1;   // parne dimenzije (MJPEG / playeri)
        m_recH = fullH & ~1;
        std::filesystem::path p(m_recPath);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        bool ok = false;
        if (m_rec == RecKind::Avi) {
            m_avi = std::make_unique<MjpegAviWriter>();
            ok = m_avi->open(m_recPath, m_recW, m_recH, m_recFps);
        } else {
            int gw = 0, gh = 0;
            std::vector<std::uint8_t> probe(static_cast<std::size_t>(m_recW) * m_recH * 3);
            downscaleRgb(probe, m_recW, m_recH, m_gifScale, m_recSmall, gw, gh);
            m_gif = std::make_unique<GifWriter>();
            ok = m_gif->open(m_recPath, gw, gh, m_recFps);
        }
        if (!ok) {
            StopRecording();
            return;
        }
    }
    if (fullW < m_recW || fullH < m_recH) {
        StopRecording();   // prozor je smanjen tokom snimanja
        return;
    }
    // izrez na velicinu prvog framea
    const std::size_t srcRow = static_cast<std::size_t>(fullW) * 3, dstRow = static_cast<std::size_t>(m_recW) * 3;
    std::vector<std::uint8_t> frame(dstRow * m_recH);
    for (int y = 0; y < m_recH; ++y)
        std::copy(m_recRgb.data() + srcRow * y, m_recRgb.data() + srcRow * y + dstRow, frame.data() + dstRow * y);

    if (m_avi) {
        m_recJpeg.clear();
        stbi_flip_vertically_on_write(0);
        stbi_write_jpg_to_func(
            [](void* ctx, void* data, int size) {
                auto* out = static_cast<std::vector<std::uint8_t>*>(ctx);
                const auto* b = static_cast<const std::uint8_t*>(data);
                out->insert(out->end(), b, b + size);
            },
            &m_recJpeg, m_recW, m_recH, 3, frame.data(), 92);
        m_avi->addJpeg(m_recJpeg.data(), m_recJpeg.size());
    } else if (m_gif) {
        int gw = 0, gh = 0;
        downscaleRgb(frame, m_recW, m_recH, m_gifScale, m_recSmall, gw, gh);
        m_gif->addFrame(m_recSmall.data());
    }

    m_recTime += static_cast<double>(m_speed) / m_recFps;
    if (m_recTime > m_recEnd + 1e-9) StopRecording();
}

void FluidScene::OnImGuiRender()
{
    if (m_fxaaOn) m_fxaa.Apply();   // prije snimka i prije ImGui-ja (ImGui se crta poslije ove funkcije)
    if (m_shotRequested) {
        m_shotRequested = false;
        char name[128];
        std::snprintf(name, sizeof(name), "snimci/%s_t%06.3f.png", m_cfg.name.c_str(), m_playTime);
        SaveScreenshot(name);
    }
    CaptureRecordingFrame();
    if (!m_autoShotPath.empty() && m_uploadedTime >= m_autoShotTime - 1e-6) {
        SaveScreenshot(m_autoShotPath);
        m_autoShotPath.clear();
        glfwSetWindowShouldClose(glfwGetCurrentContext(), GLFW_TRUE);
    }

    ImGui::SetNextWindowPos(ImVec2(ImGui::GetIO().DisplaySize.x - 330.0f, 40.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(310.0f, 0.0f), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Simulacija")) { ImGui::End(); return; }

    ImGui::Text("%s  |  N = %d  |  %s", m_cfg.name.c_str(), m_n, openmpAvailable() ? "OpenMP" : "serijski");

    const int done = m_stepDone.load();
    if (!m_computeDone) {
        ImGui::Text("Racunam: korak %d / %d  (%.0f ms po koraku)", done, m_steps, m_stepMs.load());
        ImGui::ProgressBar(m_steps > 0 ? static_cast<float>(done) / m_steps : 1.0f);
    } else {
        ImGui::Text("Izracunato: %d koraka, %zu frameova, %.0f MB", done, m_store.size(), m_store.bytes() / 1048576.0);
    }
    if (m_ramFull) ImGui::TextColored(ImVec4(1, 0.6f, 0.3f, 1), "RAM limit za frameove je dostignut");
    {
        std::lock_guard<std::mutex> lock(m_solidMutex);
        if (!m_error.empty()) ImGui::TextColored(ImVec4(1, 0.3f, 0.3f, 1), "Greska: %s", m_error.c_str());
    }

    ImGui::SeparatorText("Pustanje");
    const double computedTime = m_store.size() > 0 ? m_store.info(m_store.size() - 1).time : 0.0;
    const double totalTime = m_steps * static_cast<double>(m_cfg.dt);
    if (ImGui::Button(m_playing ? "Pauza (P)" : "Pusti (P)")) m_playing = !m_playing;
    ImGui::SameLine();
    if (ImGui::Button("Ispocetka (R)")) m_playTime = 0.0;
    ImGui::SameLine();
    ImGui::Checkbox("Ponavljaj", &m_loop);
    float t = static_cast<float>(m_playTime);
    if (ImGui::SliderFloat("Vrijeme [s]", &t, 0.0f, static_cast<float>(totalTime), "%.2f"))
        m_playTime = std::min<double>(t, computedTime);
    ImGui::SliderFloat("Brzina", &m_speed, 0.1f, 2.0f, "%.2fx");
    ImGui::Text("izracunato do %.2f s od %.2f s", computedTime, totalTime);

    ImGui::SeparatorText("Prikaz");
    if (ImGui::SliderFloat("Gustina", &m_style.densityMul, 0.1f, 4.0f, "%.2fx", ImGuiSliderFlags_Logarithmic))
        ++m_style.version;
    if (m_style.fire) ImGui::SliderFloat("Jacina vatre", &m_style.fireIntensity, 0.0f, 15.0f, "%.1f");
    ImGui::SliderFloat("Svjetlo", &m_style.lightStrength, 0.0f, 3.0f);
    ImGui::SliderFloat("Korak zrake [celija]", &m_style.stepCells, 0.25f, 1.5f, "%.2f");
    ImGui::SliderInt("Koraci sjene", &m_style.shadowSteps, 0, 16);
    ImGui::Checkbox("Glatko (trikubno)", &m_style.smooth);
    ImGui::SameLine();
    ImGui::Checkbox("FXAA", &m_fxaaOn);
    ImGui::Checkbox("Ivice domene", &m_style.showBox);

    ImGui::SeparatorText("Snimak i video");
    if (ImGui::Button("Slika (F12)")) m_shotRequested = true;
    if (m_rec == RecKind::None) {
        ImGui::SameLine();
        if (ImGui::Button("Video .avi (F9)")) StartRecording("snimci/" + m_cfg.name + ".avi", 0.0, false);
        ImGui::SameLine();
        if (ImGui::Button("GIF")) StartRecording("snimci/" + m_cfg.name + ".gif", 0.0, false);
        ImGui::SliderFloat("fps", &m_recFps, 10.0f, 60.0f, "%.0f");
        ImGui::SliderFloat("GIF velicina", &m_gifScale, 0.25f, 1.0f, "%.2f");
    } else {
        ImGui::SameLine();
        if (ImGui::Button("Zaustavi snimanje")) StopRecording();
        ImGui::ProgressBar(m_recEnd > 0.0 ? static_cast<float>(m_recTime / m_recEnd) : 0.0f);
    }
    if (!m_recStatus.empty()) ImGui::TextWrapped("%s", m_recStatus.c_str());
    ImGui::TextDisabled("Mis: lijevo okretanje, srednje / Shift+lijevo pomjeranje,\ntockic zoom; TAB / desni klik + WASD let");

    ImGui::End();
}
