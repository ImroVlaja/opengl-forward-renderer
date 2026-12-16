cmake_minimum_required(VERSION 3.26.0)
project(FluidApp)

set(CMAKE_CXX_STANDARD 20)

# Nasa simulacija (repo Incompressible-Fluid-3D-Simulation, folder implementacija). Renderer je submodule
# u renderer/ tog repoa, pa je simulacija dva nivoa iznad ovog foldera. Uzima se samo biblioteka fluid_core:
# bez testova i bez naseg VTK viewera (fluid_app), koji se i dalje gradi zasebno iz implementacija/.
set(FLUID_SIM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../implementacija" CACHE PATH "Folder implementacija/ simulacije")
set(FLUID_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(FLUID_WITH_RENDER OFF CACHE BOOL "" FORCE)
add_subdirectory("${FLUID_SIM_DIR}" fluid_sim)

add_executable(${PROJECT_NAME}
        src/main.cpp
        src/FluidScene.h
        src/FluidScene.cpp
        src/VolumeRenderer.h
        src/VolumeRenderer.cpp
        # iz naseg viewera, bez VTK-a: frameovi u RAM-u i animirani model
        "${FLUID_SIM_DIR}/src/render/FrameStore.cpp"
        "${FLUID_SIM_DIR}/src/render/AnimatedMesh.cpp"
        "${FLUID_SIM_DIR}/src/render/SceneStyle.cpp"
        "${FLUID_SIM_DIR}/src/render/MovieWriter.cpp"
)

target_link_libraries(${PROJECT_NAME} PRIVATE
        RendererLib
        fluid_core
)

# Modeli scenarija (models/...) se traze relativno prema folderu simulacije.
# Renderer trazi config/, assets/ i shadere relativno prema radnom folderu; ako exe nije pokrenut iz renderer/,
# main prelazi u FLUID_RENDERER_DIR (pa radi i dvoklik na exe ili pokretanje iz bilo kojeg foldera).
target_compile_definitions(${PROJECT_NAME} PRIVATE "FLUID_SIM_DIR=\"${FLUID_SIM_DIR}\""
        "FLUID_RENDERER_DIR=\"${CMAKE_SOURCE_DIR}\"")

# libomp140 pored exe-a (funkcija iz CMakeLists simulacije)
fluid_copy_openmp_dll(${PROJECT_NAME})

# Asseti renderera + nasi shaderi pored exe-a (program se pokrece iz foldera renderer/, kao TestApp)
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/assets"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/assets"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/fluid-app/shaders"
        COMMENT "Copying assets to fluid app output directory"
)
