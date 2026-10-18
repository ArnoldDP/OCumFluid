#include "Menu.h"

#include "Events.h"
#include "Renderer.h"
#include "Settings.h"
#include "Simulation.h"

#include "SKSEMenuFramework.h"

namespace Menu
{
	namespace
	{
		void Tooltip(const char* text)
		{
			ImGui::SameLine();
			ImGui::TextDisabled("(?)");
			if (ImGui::IsItemHovered()) {
				ImGui::SetTooltip("%s", text);
			}
		}

		void __stdcall RenderGeneral()
		{
			auto& s = Settings::Get();
			std::scoped_lock l(Settings::Lock());

			ImGui::Checkbox("Enabled", &s.enabled);
			ImGui::Checkbox("Debug draw body colliders", &s.debugDraw);
			ImGui::Checkbox("Pause simulation", &s.pauseSimulation);
			Tooltip("Diagnostic: freezes the fluid in place while it keeps being drawn every frame. If something still flickers while paused, it comes from rendering, not the simulation.");
			Tooltip("Draws the skeleton capsules the fluid collides with and sticks to.");

			ImGui::Separator();
			ImGui::Text("Test on the player");
			if (ImGui::Button("Shot")) Simulation::TestEmit(Simulation::EmitKind::kMale);
			ImGui::SameLine();
			if (ImGui::Button("Spurt")) Simulation::TestEmit(Simulation::EmitKind::kSquirtSpurt);
			ImGui::SameLine();
			if (ImGui::Button("Flow")) Simulation::TestEmit(Simulation::EmitKind::kSquirtFlow);
			ImGui::SameLine();
			if (ImGui::Button("Clear")) Simulation::Clear();
			Tooltip("Emits from the player's genital node (falls back to the pelvis). Close the menu to watch it.");
			const auto sim = Simulation::GetStats();
			ImGui::Text("Particles: %d airborne, %d stuck | emitters %d | colliders %d", sim.free, sim.stuck, sim.emitters, sim.colliders);

			ImGui::Separator();
			ImGui::Text("Status");
			const auto st = Events::GetStatus();
			ImGui::Text("OStim scenes seen: %d", st.scenesStarted);
			ImGui::Text("Emission events seen: %d", st.emitEvents);
			ImGui::Text("Last event: %s", st.lastEvent.c_str());
		}

		void __stdcall RenderSimulation()
		{
			auto& s = Settings::Get();
			std::scoped_lock l(Settings::Lock());

			if (ImGui::CollapsingHeader("Backend", ImGuiTreeNodeFlags_DefaultOpen)) {
				const char* backends[] = { "CPU", "GPU (compute shaders)" };
				ImGui::Combo("Simulation backend", &s.simBackend, backends, 2, -1);
				Tooltip("GPU: position-based fluids with tens of thousands of particles, real incompressibility and surface tension. CPU: the original lightweight simulation.");
				if (s.simBackend == 1) {
					ImGui::SliderInt("GPU particle pool", &s.gpuCapacity, 8192, 262144);
					Tooltip("Maximum live particles. When full, the oldest residue is recycled first.");
					ImGui::SliderFloat("GPU particle size", &s.gpuParticleRadius, 0.1f, 0.8f, "%.2f u");
					Tooltip("Smaller particles give finer strands and droplets but need many more of them (8x per halving).");
					ImGui::SliderFloat("Surface tension", &s.surfaceTension, 0.0f, 0.5f, "%.3f");
					Tooltip("Pulls the fluid into strands, necks and droplets. Scaled per profile by Cohesion.");
					ImGui::SliderFloat("Stiffness", &s.gpuStiffness, 0.0f, 1.0f, "%.2f");
					Tooltip("How hard the fluid resists being compressed. Too high and dense bursts spray apart; too low and it squashes flat.");
					ImGui::Separator();
					ImGui::Checkbox("Collide with rendered surfaces", &s.depthCollision);
					Tooltip("Uses the game's depth buffer: fluid lands on the surfaces you see.");
					ImGui::Checkbox("World only (actors use their meshes)", &s.depthWorldOnly);
					Tooltip("Depth collision only for ground, beds and furniture. Characters collide with their skinned meshes instead, which is exact, works where the camera can't see, and isn't affected by the near-camera dithering.");
					ImGui::SliderFloat("Actor margin", &s.actorMargin, 0.0f, 20.0f, "%.1f u");
					Tooltip("Visible surfaces this close to a character count as the character (skin, clothing, hair) and are left to the mesh collision.");
					ImGui::Checkbox("Collide with actor meshes", &s.meshCollision);
					ImGui::SliderFloat("Surface thickness", &s.surfaceThickness, 1.0f, 20.0f, "%.1f u");
					Tooltip("How far behind a visible surface still counts as touching it. Too low and fast fluid passes through; too high and it catches on things behind.");
					ImGui::SliderFloat("Backstop capsule size", &s.capsuleScale, 0.3f, 1.2f, "%.2fx");
					Tooltip("Capsules catch fluid where the camera can't see the body. Keep them inside the body (below 1) so they never hold fluid off the skin.");
					ImGui::SliderFloat("Film mobility", &s.filmMobility, 0.1f, 4.0f, "%.2fx");
					Tooltip("How freely fluid on a surface runs downhill. Scaled per profile by Viscosity and Adhesion.");
					ImGui::SliderFloat("Drip rate", &s.dripRate, 0.0f, 4.0f, "%.2fx");
					Tooltip("How readily fluid that collects on undersides and low points pinches off and drips.");
					ImGui::Separator();
					ImGui::Text("Webbing");
					ImGui::SliderFloat("String length", &s.stringLength, 2.0f, 40.0f, "%.1f u");
					ImGui::SliderFloat("Strand thickness", &s.strandThickness, 0.0f, 1.0f, "%.2f");
					Tooltip("Webbing links between particles are drawn as thin strands that neck in the middle and thin out as they stretch. Relative to a particle's size; 0 = don't draw them.");
					Tooltip("How far a string can stretch before it snaps. Per-profile strength is Elasticity.");
					ImGui::SliderFloat("String stiffness", &s.stringStiffness, 0.0f, 1.0f, "%.2f");
					ImGui::SliderFloat("String plasticity", &s.stringPlasticity, 0.0f, 2.0f, "%.2f");
					Tooltip("How quickly a held stretch becomes permanent: higher gives long, thinning, sagging strands; lower snaps back.");
					ImGui::Separator();
					ImGui::Text("Motion");
					ImGui::SliderFloat("Fling sensitivity", &s.flingSensitivity, 0.0f, 4.0f, "%.2fx");
					Tooltip("How easily sudden body movement throws fluid off. 0 = never.");
					ImGui::SliderFloat("Transfer rate", &s.transferRate, 0.0f, 4.0f, "%.2fx");
					Tooltip("How readily fluid moves onto another person's body where they touch.");
					ImGui::Separator();
					ImGui::Text("Stability");
					ImGui::SliderFloat("Surface offset", &s.surfaceOffset, -1.0f, 1.5f, "%.2f radii");
					Tooltip("How far fluid on a surface sits off it. 0 = centred on the surface; negative sinks it in slightly.");
					ImGui::Checkbox("Attach to skin meshes", &s.meshAttach);
					Tooltip("Fluid on body, hands, feet or face follows the actual skinned mesh (every pose, physics jiggle, morph and expression) instead of riding a single bone.");
					ImGui::SliderFloat("Mesh attach distance", &s.meshAttachDistance, 1.0f, 20.0f, "%.1f u");
					Tooltip("How far from the body mesh a landing can be and still attach to it; further away falls back to the nearest bone.");
					ImGui::TextDisabled("%s", Simulation::MeshStatus());
					ImGui::SliderFloat("Surface tracking", &s.surfaceTracking, 0.0f, 1.0f, "%.2f");
					Tooltip("Pulls fluid that has drifted off the skin (as animations bend the body) back onto the visible surface. Range is set by Surface thickness.");
					ImGui::SliderFloat("Film stability", &s.filmStability, 0.0f, 1.0f, "%.2f");
					Tooltip("Damps the small per-frame jostling of fluid resting on skin and ground.");
					ImGui::SliderFloat("Temporal smoothing", &s.temporalSmoothing, 0.0f, 0.95f, "%.2f");
					Tooltip("Blends each particle's drawn shape over a few frames to remove flicker and popping. Too high and fast fluid smears.");
					ImGui::TextDisabled("Debug draw colours particles: white = airborne, green = on a body, blue = on the world.");
					ImGui::TextDisabled("%s", Simulation::GpuStatus());
				}
			}
			if (ImGui::CollapsingHeader("Solver", ImGuiTreeNodeFlags_DefaultOpen)) {
				if (s.simBackend == 0) {
					ImGui::SliderInt("Max particles", &s.maxParticles, 100, 5000);
					Tooltip("Hard cap across all active effects. CPU cost scales with this.");
				}
				ImGui::SliderInt("Substeps per frame", &s.substeps, 1, 8);
				ImGui::SliderInt("Solver iterations", &s.solverIterations, 1, 8);
				ImGui::SliderFloat("Gravity", &s.gravity, 0.0f, 2.0f, "%.2fx");
				ImGui::SliderFloat("Air drag", &s.airDrag, 0.0f, 0.2f, "%.3f");
				ImGui::SliderFloat("Residue lifetime", &s.residueLifetime, 1.0f, 120.0f, "%.0f s");
			}
			if (ImGui::CollapsingHeader("Emission", ImGuiTreeNodeFlags_DefaultOpen)) {
				ImGui::SliderFloat("Emit speed", &s.emitSpeed, 20.0f, 600.0f, "%.0f u/s");
				ImGui::SliderFloat("Spread", &s.emitSpread, 0.0f, 30.0f, "%.1f deg");
				ImGui::SliderFloat("Pulse volume", &s.pulseVolume, 0.1f, 4.0f, "%.2fx");
				ImGui::SliderFloat("Minimum volume", &s.minVolume, 0.05f, 1.0f, "%.2fx");
				Tooltip("OCum scales each orgasm by how full the character is; a nearly drained one can report almost nothing. This is the least a shot will produce.");
				ImGui::SliderFloat("Inherit motion", &s.inheritVelocity, 0.0f, 2.0f, "%.2fx");
				Tooltip("How much of the emitter's own movement the fluid carries, e.g. a thrust or pull-out flinging it.");
				ImGui::SliderFloat("Emitter clearance", &s.emitClearance, 0.0f, 0.2f, "%.3f s");
				Tooltip("GPU: new fluid ignores collisions this long, so it leaves the emitter instead of sticking to it straight away. Lower it if very close targets get missed.");
			}
			if (ImGui::CollapsingHeader("Containment volumes", ImGuiTreeNodeFlags_DefaultOpen)) {
				ImGui::Checkbox("Enable filling", &s.enableVolumes);
				ImGui::SliderFloat("Capacity scale", &s.volumeCapacityScale, 0.1f, 4.0f, "%.2fx");
				ImGui::SliderFloat("Drain rate", &s.drainRate, 0.0f, 1.0f, "%.2f /s");
			}
		}

		void __stdcall RenderRendering()
		{
			auto& s = Settings::Get();
			std::scoped_lock l(Settings::Lock());

			const char* modes[] = { "Particles (debug)", "Fluid surface" };
			ImGui::Combo("Mode", &s.renderMode, modes, 2, -1);
			const char* stages[] = { "Before UI", "Overlay (after everything)", "Before tonemapping (experimental)", "Before anti-aliasing (recommended)" };
			ImGui::Combo("Draw stage", &s.renderStage, stages, 4, -1);
			Tooltip("Before anti-aliasing: drawn into the scene before TAA / DLSS / FSR with the game's camera jitter and motion vectors, so the anti-aliasing resolves the fluid like everything else (no shimmer or jitter). Recommended.");
			Tooltip("Before UI: drawn into the finished frame, under the HUD and menus (most compatible). Overlay: on top of everything, only if Before UI doesn't work. Before tonemapping: drawn into the HDR scene just before tonemapping (vanilla, Community Shaders / Bottled Shaders and Effects 11 alike), so exposure, bloom and grading apply to the fluid; falls back to Before UI if it isn't reached.");
			ImGui::Text("Active: %s", Renderer::ActiveStage());
			ImGui::Checkbox("Hide behind bodies and world", &s.sceneOcclusion);
			Tooltip("Tests against the game's depth buffer. Turn off if the fluid vanishes entirely.");
			const char* conventions[] = { "Auto", "Standard", "Reversed" };
			ImGui::Combo("Depth convention", &s.depthConvention, conventions, 3, -1);
			Tooltip("How the game's depth buffer is stored. Auto reads it from the projection; force it only if a renderer mod uses reversed depth and fluid near surfaces looks wrong.");
			ImGui::SliderInt("Depth stabilisation", &s.depthStabilize, 0, 4, "%d px");
			Tooltip("Skyrim dithers actors that get close to the camera, which punches moving holes in the depth buffer and makes nearby fluid flicker. This fills them in. 0 = off.");
			ImGui::SliderFloat("Depth test slack", &s.depthBias, 0.0f, 5.0f, "%.1f u");
			ImGui::SliderFloat("Film depth slack", &s.filmDepthSlack, 0.0f, 8.0f, "%.1f u");
			Tooltip("Extra slack for fluid lying on skin or surfaces, which sits at the surface's own depth and would otherwise flicker against it. Too high and it shows through thin things in front (fingers, hair).");
			ImGui::SliderFloat("Drawn size", &s.renderRadiusScale, 0.1f, 4.0f, "%.2fx", ImGuiSliderFlags_Logarithmic);
			Tooltip("Spheres drawn larger than the simulated particles merge into a continuous surface.");
			if (ImGui::CollapsingHeader("Surface", ImGuiTreeNodeFlags_DefaultOpen)) {
				ImGui::SliderFloat("Smoothing", &s.smoothing, 0.0f, 6.0f, "%.1f u");
				ImGui::SliderInt("Smoothing passes", &s.smoothIterations, 1, 4);
				Tooltip("Each pass is a full multi-scale smoothing sweep; more passes flatten stubborn beading further.");
				ImGui::SliderFloat("Edge preserve", &s.depthThreshold, 0.2f, 10.0f, "%.1f u");
				Tooltip("Depth gap the smoothing won't blend across, so separate streams stay separate.");
				ImGui::SliderFloat("Thickness smoothing", &s.thicknessSmoothing, 0.0f, 4.0f, "%.2fx");
				Tooltip("Blurs how see-through the fluid is, so thin or translucent fluid reads as one body instead of little balls.");
				ImGui::SliderFloat("Minimum particle size", &s.minParticlePixels, 0.5f, 4.0f, "%.1f px");
				Tooltip("Distant or tiny droplets are drawn at least this big (and fainter to match) so they don't shimmer.");
				ImGui::SliderFloat("Temporal blending", &s.temporalBlend, 0.0f, 0.95f, "%.2f");
				Tooltip("Blends the fluid surface with last frame's (reprojected for camera motion) to remove flicker. Higher is steadier but fast-moving fluid can trail slightly. 0 = off.");
			}
			if (ImGui::CollapsingHeader("Particle shape", ImGuiTreeNodeFlags_DefaultOpen)) {
				ImGui::SliderFloat("Stretch amount", &s.stretchAmount, 0.0f, 1.0f, "%.2f");
				Tooltip("How much particles take the shape of their neighbours: 0 = round, 1 = strands along streams and flat sheets on surfaces.");
				ImGui::SliderFloat("Max stretch", &s.maxStretch, 1.0f, 12.0f, "%.1f : 1");
				Tooltip("Cap on how elongated a particle can get. Higher gives thinner, smoother ribbons.");
				ImGui::SliderFloat("Motion stretch", &s.motionStretch, 0.0f, 3.0f, "%.2fx");
				Tooltip("How much isolated flying droplets stretch along their direction of travel.");
				ImGui::SliderFloat("Film spread", &s.filmSpread, 0.0f, 4.0f, "%.2fx");
				ImGui::SliderFloat("Edge softness", &s.edgeSoftness, 0.0f, 2.0f, "%.2f");
				Tooltip("Outlines fade out with the fluid's thickness instead of a hard one-pixel edge, so they don't shimmer. 0 = hard edges.");
				ImGui::SliderInt("Normal smoothing", &s.normalRadius, 0, 3, "%d px");
				Tooltip("Surface direction is fitted over this many pixels, so highlights, milkiness and cartoon bands don't sparkle. 0 = old two-pixel method.");
				ImGui::SliderFloat("Ground grip", &s.groundGrip, 0.0f, 2.0f, "%.2f");
				Tooltip("Static friction for fluid on the world: it only runs down real slopes instead of creeping across flat floors. Thicker, stickier profiles grip more. 0 = slides on any slope.");
				Tooltip("GPU: fluid on skin and surfaces is drawn as flat discs this much wider, so thin films read as one continuous layer instead of beads. 0 = off.");
			}
			if (ImGui::CollapsingHeader("Lighting", ImGuiTreeNodeFlags_DefaultOpen)) {
				const char* lighting[] = { "Estimate from screen", "Game lights" };
				ImGui::Combo("Light source", &s.lightingMode, lighting, 2, -1);
				Tooltip("Game lights: the actual sun, ambient and nearby lights (torches, fires) the game is using.");
				ImGui::SliderFloat("Light intensity", &s.lightIntensity, 0.0f, 4.0f, "%.2fx");
				ImGui::SliderFloat("Ambient intensity", &s.ambientIntensity, 0.0f, 4.0f, "%.2fx");
				ImGui::Checkbox("Sun shadows", &s.sunShadows);
				Tooltip("Screen-space shadow rays: bodies and objects on screen shade fluid that is behind them relative to the sun.");
				ImGui::SliderInt("Nearby lights", &s.maxLights, 0, 8);
				ImGui::Text("%s", Renderer::LightingStatus());
			}
			if (ImGui::CollapsingHeader("Shading", ImGuiTreeNodeFlags_DefaultOpen)) {
				ImGui::SliderFloat("Absorption", &s.thicknessScale, 0.05f, 3.0f, "%.2f");
				Tooltip("How quickly thicker fluid turns opaque.");
				ImGui::SliderFloat("Specular", &s.specular, 0.0f, 2.0f);
				ImGui::SliderFloat("Glossiness", &s.gloss, 4.0f, 256.0f, "%.0f");
				ImGui::SliderFloat("Refraction", &s.refraction, 0.0f, 2.0f);
			}
		}

		void __stdcall RenderProfiles()
		{
			auto& s = Settings::Get();
			std::scoped_lock l(Settings::Lock());

			for (int i = 0; i < static_cast<int>(s.profiles.size()); ++i) {
				auto& p = s.profiles[i];
				ImGui::PushID(i);
				if (ImGui::CollapsingHeader(p.name.c_str(), ImGuiTreeNodeFlags_DefaultOpen)) {
					ImGui::SliderFloat("Viscosity", &p.viscosity, 0.0f, 1.0f);
					Tooltip("0 = runs like water, 1 = thick ooze.");
					ImGui::SliderFloat("Cohesion", &p.cohesion, 0.0f, 1.0f);
					Tooltip("How strongly the fluid holds together instead of breaking into droplets.");
					ImGui::SliderFloat("Adhesion", &p.adhesion, 0.0f, 1.0f);
					Tooltip("How strongly it sticks to bodies and surfaces on contact.");
					ImGui::SliderFloat("Particle radius", &p.particleRadius, 0.2f, 2.0f, "%.2f u");
					ImGui::ColorEdit3("Colour", p.color);
					ImGui::SliderFloat("Opacity", &p.opacity, 0.05f, 1.0f);
					ImGui::SliderFloat("Milkiness", &p.milkiness, 0.0f, 1.0f);
					Tooltip("0 = clear and glassy like water, 1 = dense, pearly and light-scattering.");
					ImGui::SliderFloat("Elasticity", &p.elasticity, 0.0f, 1.0f);
					Tooltip("GPU only: forms stretchy strings and webbing between drops and surfaces. 0 = none.");
				}
				ImGui::PopID();
			}
		}

		void __stdcall RenderSave()
		{
			if (ImGui::Button("Save settings")) {
				Settings::Save();
			}
			ImGui::SameLine();
			if (ImGui::Button("Reload from file")) {
				Settings::Load();
			}
			ImGui::SameLine();
			if (ImGui::Button("Reset to defaults")) {
				Settings::ResetToDefaults();
			}
			ImGui::TextDisabled("Saved to Data/SKSE/Plugins/OCumFluid.json");
		}
	}

	void Register()
	{
		if (!SKSEMenuFramework::IsInstalled() || !GetModuleHandleW(L"SKSEMenuFramework")) {
			logs::info("Menu: SKSE Menu Framework not installed, skipping menu registration");
			return;
		}
		SKSEMenuFramework::SetSection("OCum Fluid");
		SKSEMenuFramework::AddSectionItem("General", RenderGeneral);
		SKSEMenuFramework::AddSectionItem("Simulation", RenderSimulation);
		SKSEMenuFramework::AddSectionItem("Rendering", RenderRendering);
		SKSEMenuFramework::AddSectionItem("Fluid profiles", RenderProfiles);
		SKSEMenuFramework::AddSectionItem("Save / load", RenderSave);
		logs::info("Menu: registered with SKSE Menu Framework");
	}
}
