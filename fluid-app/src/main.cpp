// FluidApp: scenariji simulacije nekompresibilnog fluida (Incompressible-Fluid-3D-Simulation) u forward
// rendereru. Pokretanje (iz bilo kojeg foldera; program sam prelazi u renderer/):
//
//   renderer\fluid.bat S12                      jedan scenarij
//   renderer\fluid.bat S4 S5 --N 48             vise scenarija (tipke 1..9)
//   build\fluid-app\Release\FluidApp.exe [S0..S18 ...] [--N 64] [--every K] [--steps K] [--threads T]
//        [--max-ram MB] [--scene k] [--shot slika.png --at sekunde] [--video film.avi | --gif film.gif [--dur s]]
//
// Bez liste scenarija: S1 S2 S3 S4 S5 S7 S11 S12 S13. Novi scenariji (rade se zasebno, npr. fluid.bat S15 S16 S17 S18):
// S15 vulkan, S16 svijece, S17 zmaj napada dvorac, S18 krv kroz arteriju sa suzenjem (cestice i presjek brzine). Tipke 1..9 biraju scenarij; racuna se samo aktivni, i to jednom
// (frameovi ostaju u RAM-u), a zatim se pusta glatko. P pauza, R ispocetka, F12 slika, F9 video.
// Mis: lijevo okretanje, srednje (ili Shift+lijevo) pomjeranje, tockic zoom.

#include "FluidScene.h"
#include "app/Application.h"

#include "Parallel.h"   // simulacija

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    int n = 64;
    std::size_t startScene = 0;
    std::string shotPath;
    float shotAt = 3.0f;
    int threads = 0;   // 0 = sve logicke jezgre osim jedne
    FluidScene::Options opt;
    std::vector<ScenarioId> ids;
    std::string recPath;
    float recDur = 0.0f;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool hasNext = i + 1 < argc;
        if (a == "--scene" && hasNext) startScene = static_cast<std::size_t>(std::max(1, std::atoi(argv[++i])) - 1);
        else if (a == "--shot" && hasNext) shotPath = argv[++i];
        else if (a == "--at" && hasNext) shotAt = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--threads" && hasNext) threads = std::atoi(argv[++i]);
        else if (a == "--N" && hasNext) n = std::max(8, std::atoi(argv[++i]));
        else if (a == "--every" && hasNext) opt.every = std::max(1, std::atoi(argv[++i]));
        else if (a == "--steps" && hasNext) opt.steps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--max-ram" && hasNext) opt.maxRamMB = std::atof(argv[++i]);
        else if ((a == "--video" || a == "--gif") && hasNext) recPath = argv[++i];
        else if (a == "--dur" && hasNext) recDur = static_cast<float>(std::atof(argv[++i]));
        else if (!a.empty() && (a[0] == 'S' || a[0] == 's')) {
            try {
                const ScenarioId id = parseScenario(a);
                if (id == ScenarioId::S14)
                    spdlog::warn("[FluidApp] S14 (crtanje dima misem) radi samo u nasem VTK vieweru; ovdje se samo racuna");
                ids.push_back(id);
            } catch (const std::exception& e) {
                spdlog::error("[FluidApp] {}", e.what());
            }
        }
        else if (!a.empty() && a[0] >= '0' && a[0] <= '9') n = std::max(8, std::atoi(a.c_str()));
        else spdlog::warn("[FluidApp] Nepoznat argument: {}", a);
    }
    if (ids.empty())
        ids = {ScenarioId::S1, ScenarioId::S2, ScenarioId::S3, ScenarioId::S4, ScenarioId::S5,
               ScenarioId::S7, ScenarioId::S11, ScenarioId::S12, ScenarioId::S13};

    // Renderer cita config/settings.json, assets/ i shadere relativno prema radnom folderu (folder renderer/).
    // Putanje --shot / --video ostaju u odnosu na folder iz kojeg je program pokrenut.
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!shotPath.empty()) shotPath = fs::absolute(shotPath, ec).string();
    if (!recPath.empty()) recPath = fs::absolute(recPath, ec).string();
    if (!fs::exists("config/settings.json", ec)) {
        fs::current_path(FLUID_RENDERER_DIR, ec);
        if (ec) spdlog::warn("[FluidApp] Ne mogu preci u {}: {}", FLUID_RENDERER_DIR, ec.message());
    }

    spdlog::info("[FluidApp] Starting (N = {})", n);

    Application app;
    if (!app.Initialize()) {
        spdlog::error("[FluidApp] Application::Initialize() failed");
        return -1;
    }

    // Jedna logicka jezgra ostaje za render nit (postavlja ga svaka nit simulacije za sebe).
    FluidScene::SetOmpThreads(threads > 0 ? threads : std::max(1, maxThreadCount() - 1));

    std::vector<std::unique_ptr<FluidScene>> owned;
    std::vector<Scene*> scenes;
    for (ScenarioId id : ids) {
        auto scene = std::make_unique<FluidScene>(id, n, opt);
        if (scene->Setup()) {
            scenes.push_back(scene.get());
            owned.push_back(std::move(scene));
        } else {
            spdlog::error("[FluidApp] Scenarij {} nije pripremljen", scenarioName(id));
        }
    }

    for (std::size_t i = 0; i < scenes.size(); ++i)
        spdlog::info("[FluidApp] Press {} for {}", i + 1, scenes[i]->GetName());

    if (startScene >= owned.size()) startScene = 0;
    if (!shotPath.empty() && !owned.empty()) owned[startScene]->SetAutoShot(shotPath, shotAt);
    if (!recPath.empty() && !owned.empty()) owned[startScene]->SetAutoRecord(recPath, recDur, true);

    if (!scenes.empty())
        app.Run(scenes, startScene);
    else
        spdlog::error("[FluidApp] Nijedan scenarij nije pripremljen");

    owned.clear();   // zaustavlja niti simulacije prije gasenja GL konteksta
    spdlog::info("[FluidApp] Shutting down");
    return 0;
}
