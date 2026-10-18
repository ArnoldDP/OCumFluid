#include "Settings.h"

namespace Settings
{
	namespace
	{
		Data       g_data;
		std::mutex g_lock;

		std::filesystem::path ConfigPath()
		{
			return std::filesystem::path("Data/SKSE/Plugins/OCumFluid.json");
		}

		template <class T>
		void Read(const nlohmann::json& j, const char* key, T& out)
		{
			if (auto it = j.find(key); it != j.end()) {
				try {
					out = it->get<T>();
				} catch (const std::exception& e) {
					logs::warn("Settings: bad value for '{}': {}", key, e.what());
				}
			}
		}

		nlohmann::json ToJson(const FluidProfile& p)
		{
			return {
				{ "name", p.name },
				{ "viscosity", p.viscosity },
				{ "cohesion", p.cohesion },
				{ "adhesion", p.adhesion },
				{ "particleRadius", p.particleRadius },
				{ "color", { p.color[0], p.color[1], p.color[2] } },
				{ "opacity", p.opacity },
				{ "milkiness", p.milkiness },
				{ "elasticity", p.elasticity }
			};
		}

		FluidProfile FromJson(const nlohmann::json& j)
		{
			FluidProfile p;
			Read(j, "name", p.name);
			Read(j, "viscosity", p.viscosity);
			Read(j, "cohesion", p.cohesion);
			Read(j, "adhesion", p.adhesion);
			Read(j, "particleRadius", p.particleRadius);
			Read(j, "opacity", p.opacity);
			Read(j, "milkiness", p.milkiness);
			Read(j, "elasticity", p.elasticity);
			if (auto it = j.find("color"); it != j.end() && it->is_array() && it->size() == 3) {
				for (int i = 0; i < 3; ++i) p.color[i] = (*it)[i].get<float>();
			}
			return p;
		}
	}

	Data&       Get() { return g_data; }
	std::mutex& Lock() { return g_lock; }

	void ResetToDefaults()
	{
		std::scoped_lock l(g_lock);
		g_data = Data{};
	}

	void Load()
	{
		const auto path = ConfigPath();
		if (!std::filesystem::exists(path)) {
			logs::info("Settings: no config at {}, using defaults", path.string());
			Save();
			return;
		}
		try {
			std::ifstream f(path);
			const auto    j = nlohmann::json::parse(f, nullptr, true, true);

			std::scoped_lock l(g_lock);
			auto&            d = g_data;
			Read(j, "enabled", d.enabled);
			Read(j, "debugDraw", d.debugDraw);
			Read(j, "pauseSimulation", d.pauseSimulation);
			Read(j, "simBackend", d.simBackend);
			Read(j, "gpuCapacity", d.gpuCapacity);
			Read(j, "gpuParticleRadius", d.gpuParticleRadius);
			Read(j, "surfaceTension", d.surfaceTension);
			Read(j, "gpuStiffness", d.gpuStiffness);
			Read(j, "depthCollision", d.depthCollision);
			Read(j, "depthWorldOnly", d.depthWorldOnly);
			Read(j, "actorMargin", d.actorMargin);
			Read(j, "meshCollision", d.meshCollision);
			Read(j, "capsuleScale", d.capsuleScale);
			Read(j, "filmMobility", d.filmMobility);
			Read(j, "dripRate", d.dripRate);
			Read(j, "surfaceThickness", d.surfaceThickness);
			Read(j, "stringLength", d.stringLength);
			Read(j, "strandThickness", d.strandThickness);
			Read(j, "stringStiffness", d.stringStiffness);
			Read(j, "stringPlasticity", d.stringPlasticity);
			Read(j, "inheritVelocity", d.inheritVelocity);
			Read(j, "emitClearance", d.emitClearance);
			Read(j, "flingSensitivity", d.flingSensitivity);
			Read(j, "transferRate", d.transferRate);
			Read(j, "surfaceOffset", d.surfaceOffset);
			Read(j, "surfaceTracking", d.surfaceTracking);
			Read(j, "meshAttach", d.meshAttach);
			Read(j, "meshAttachDistance", d.meshAttachDistance);
			Read(j, "filmStability", d.filmStability);
			Read(j, "temporalSmoothing", d.temporalSmoothing);
			Read(j, "maxParticles", d.maxParticles);
			Read(j, "substeps", d.substeps);
			Read(j, "solverIterations", d.solverIterations);
			Read(j, "gravity", d.gravity);
			Read(j, "airDrag", d.airDrag);
			Read(j, "residueLifetime", d.residueLifetime);
			Read(j, "emitSpeed", d.emitSpeed);
			Read(j, "emitSpread", d.emitSpread);
			Read(j, "pulseVolume", d.pulseVolume);
			Read(j, "minVolume", d.minVolume);
			Read(j, "renderMode", d.renderMode);
			Read(j, "renderStage", d.renderStage);
			if (!j.contains("renderStageV2")) d.renderStage = d.renderStage == 2 ? 1 : 0;  // pre-removal of the in-scene stage
			if (!j.contains("renderStageV3")) d.renderStage = 3;  // before anti-aliasing became the default
			Read(j, "sceneOcclusion", d.sceneOcclusion);
			Read(j, "depthConvention", d.depthConvention);
			Read(j, "depthStabilize", d.depthStabilize);
			Read(j, "renderRadiusScale", d.renderRadiusScale);
			Read(j, "smoothing", d.smoothing);
			Read(j, "smoothIterations", d.smoothIterations);
			Read(j, "depthThreshold", d.depthThreshold);
			Read(j, "thicknessSmoothing", d.thicknessSmoothing);
			Read(j, "minParticlePixels", d.minParticlePixels);
			Read(j, "temporalBlend", d.temporalBlend);
			Read(j, "stretchAmount", d.stretchAmount);
			Read(j, "maxStretch", d.maxStretch);
			Read(j, "motionStretch", d.motionStretch);
			Read(j, "filmSpread", d.filmSpread);
			Read(j, "edgeSoftness", d.edgeSoftness);
			Read(j, "normalRadius", d.normalRadius);
			Read(j, "groundGrip", d.groundGrip);
			Read(j, "thicknessScale", d.thicknessScale);
			Read(j, "specular", d.specular);
			Read(j, "gloss", d.gloss);
			Read(j, "refraction", d.refraction);
			Read(j, "depthBias", d.depthBias);
			Read(j, "filmDepthSlack", d.filmDepthSlack);
			Read(j, "lightingMode", d.lightingMode);
			Read(j, "lightIntensity", d.lightIntensity);
			Read(j, "ambientIntensity", d.ambientIntensity);
			Read(j, "sunShadows", d.sunShadows);
			Read(j, "maxLights", d.maxLights);
			Read(j, "enableVolumes", d.enableVolumes);
			Read(j, "volumeCapacityScale", d.volumeCapacityScale);
			Read(j, "drainRate", d.drainRate);
			if (auto it = j.find("profiles"); it != j.end() && it->is_array() && !it->empty()) {
				d.profiles.clear();
				for (const auto& pj : *it) d.profiles.push_back(FromJson(pj));
			}
			logs::info("Settings: loaded {}", path.string());
		} catch (const std::exception& e) {
			logs::error("Settings: failed to parse {}: {} (keeping defaults)", path.string(), e.what());
		}
	}

	void Save()
	{
		nlohmann::json j;
		{
			std::scoped_lock l(g_lock);
			const auto&      d = g_data;
			j = {
				{ "enabled", d.enabled },
				{ "debugDraw", d.debugDraw },
				{ "pauseSimulation", d.pauseSimulation },
				{ "simBackend", d.simBackend },
				{ "gpuCapacity", d.gpuCapacity },
				{ "gpuParticleRadius", d.gpuParticleRadius },
				{ "surfaceTension", d.surfaceTension },
				{ "gpuStiffness", d.gpuStiffness },
				{ "depthCollision", d.depthCollision },
				{ "depthWorldOnly", d.depthWorldOnly },
				{ "actorMargin", d.actorMargin },
				{ "meshCollision", d.meshCollision },
				{ "capsuleScale", d.capsuleScale },
				{ "filmMobility", d.filmMobility },
				{ "dripRate", d.dripRate },
				{ "surfaceThickness", d.surfaceThickness },
				{ "stringLength", d.stringLength },
				{ "strandThickness", d.strandThickness },
				{ "stringStiffness", d.stringStiffness },
				{ "stringPlasticity", d.stringPlasticity },
				{ "inheritVelocity", d.inheritVelocity },
				{ "emitClearance", d.emitClearance },
				{ "flingSensitivity", d.flingSensitivity },
				{ "transferRate", d.transferRate },
				{ "surfaceOffset", d.surfaceOffset },
				{ "surfaceTracking", d.surfaceTracking },
				{ "meshAttach", d.meshAttach },
				{ "meshAttachDistance", d.meshAttachDistance },
				{ "filmStability", d.filmStability },
				{ "temporalSmoothing", d.temporalSmoothing },
				{ "maxParticles", d.maxParticles },
				{ "substeps", d.substeps },
				{ "solverIterations", d.solverIterations },
				{ "gravity", d.gravity },
				{ "airDrag", d.airDrag },
				{ "residueLifetime", d.residueLifetime },
				{ "emitSpeed", d.emitSpeed },
				{ "emitSpread", d.emitSpread },
				{ "pulseVolume", d.pulseVolume },
				{ "minVolume", d.minVolume },
				{ "renderMode", d.renderMode },
				{ "renderStage", d.renderStage },
				{ "renderStageV2", true },
				{ "renderStageV3", true },
				{ "sceneOcclusion", d.sceneOcclusion },
				{ "depthConvention", d.depthConvention },
				{ "depthStabilize", d.depthStabilize },
				{ "renderRadiusScale", d.renderRadiusScale },
				{ "smoothing", d.smoothing },
				{ "smoothIterations", d.smoothIterations },
				{ "depthThreshold", d.depthThreshold },
				{ "thicknessSmoothing", d.thicknessSmoothing },
				{ "minParticlePixels", d.minParticlePixels },
				{ "temporalBlend", d.temporalBlend },
				{ "stretchAmount", d.stretchAmount },
				{ "maxStretch", d.maxStretch },
				{ "motionStretch", d.motionStretch },
				{ "filmSpread", d.filmSpread },
				{ "edgeSoftness", d.edgeSoftness },
				{ "normalRadius", d.normalRadius },
				{ "groundGrip", d.groundGrip },
				{ "thicknessScale", d.thicknessScale },
				{ "specular", d.specular },
				{ "gloss", d.gloss },
				{ "refraction", d.refraction },
				{ "depthBias", d.depthBias },
				{ "filmDepthSlack", d.filmDepthSlack },
				{ "lightingMode", d.lightingMode },
				{ "lightIntensity", d.lightIntensity },
				{ "ambientIntensity", d.ambientIntensity },
				{ "sunShadows", d.sunShadows },
				{ "maxLights", d.maxLights },
				{ "enableVolumes", d.enableVolumes },
				{ "volumeCapacityScale", d.volumeCapacityScale },
				{ "drainRate", d.drainRate },
			};
			auto& arr = j["profiles"] = nlohmann::json::array();
			for (const auto& p : d.profiles) arr.push_back(ToJson(p));
		}
		try {
			const auto path = ConfigPath();
			std::filesystem::create_directories(path.parent_path());
			std::ofstream f(path);
			f << j.dump(2);
			logs::info("Settings: saved {}", path.string());
		} catch (const std::exception& e) {
			logs::error("Settings: failed to save: {}", e.what());
		}
	}
}
