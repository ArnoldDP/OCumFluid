cmake_minimum_required(VERSION 3.21)

project(OCumFluid VERSION 0.1.0 LANGUAGES CXX)

# ---- CommonLibSSE-NG (alandtse/CommonLibVR, branch ng) as a source submodule ----
# 1.6.1170 is the only runtime we test on, so build AE-only.
set(ENABLE_SKYRIM_SE OFF CACHE BOOL "" FORCE)
set(ENABLE_SKYRIM_AE ON  CACHE BOOL "" FORCE)
set(ENABLE_SKYRIM_VR OFF CACHE BOOL "" FORCE)
set(BUILD_TESTS      OFF CACHE BOOL "" FORCE)
set(SKSE_SUPPORT_XBYAK ON CACHE BOOL "" FORCE)

add_subdirectory(lib/commonlibsse-ng commonlib)

# A plain source add_subdirectory does not define the helper; pull it in ourselves.
if(NOT COMMAND add_commonlibsse_plugin)
	include(lib/commonlibsse-ng/cmake/CommonLibSSE.cmake)
endif()

find_package(nlohmann_json CONFIG REQUIRED)

file(GLOB_RECURSE PLUGIN_SOURCES CONFIGURE_DEPENDS src/*.cpp)

add_commonlibsse_plugin(${PROJECT_NAME}
	AUTHOR "reisk"
	SOURCES ${PLUGIN_SOURCES})

target_compile_features(${PROJECT_NAME} PRIVATE cxx_std_23)
target_compile_options(${PROJECT_NAME} PRIVATE /Zc:preprocessor /permissive- /EHsc /MP /W4 /utf-8)
target_compile_definitions(${PROJECT_NAME} PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
target_include_directories(${PROJECT_NAME} PRIVATE src external/SKSEMenuFramework)
target_precompile_headers(${PROJECT_NAME} PRIVATE src/PCH.h)
target_link_libraries(${PROJECT_NAME} PRIVATE nlohmann_json::nlohmann_json)

# ---- Deploy: copy DLL + PDB into an MO2 mod folder after every build ----
set(OCUMFLUID_DEPLOY_DIR "C:/OCM/mods/OCumFluid" CACHE PATH "MO2 mod folder to deploy into (empty = no deploy)")
if(OCUMFLUID_DEPLOY_DIR)
	add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
		COMMAND ${CMAKE_COMMAND} -E make_directory "${OCUMFLUID_DEPLOY_DIR}/SKSE/Plugins"
		COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:${PROJECT_NAME}>" "${OCUMFLUID_DEPLOY_DIR}/SKSE/Plugins/"
		COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_PDB_FILE:${PROJECT_NAME}>" "${OCUMFLUID_DEPLOY_DIR}/SKSE/Plugins/"
		COMMENT "Deploying ${PROJECT_NAME} to ${OCUMFLUID_DEPLOY_DIR}")
endif()
