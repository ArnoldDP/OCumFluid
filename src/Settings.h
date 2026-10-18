#pragma once

// Tunable simulation settings. Edited live from the SKSE Menu Framework page and
// persisted to Data/SKSE/Plugins/OCumFluid.json.
namespace Settings
{
	// One fluid's material behaviour. Two profiles ship by default (thick / watery);
	// emitters pick one by index.
	struct FluidProfile
	{
		std::string name{ "Thick" };
		float       viscosity{ 0.60f };   // 0 = water-like, 1 = barely flows (XSPH velocity smoothing)
		float       cohesion{ 0.50f };    // surface-tension pull between neighbours
		float       adhesion{ 0.70f };    // how strongly particles stick to bodies/surfaces on contact
		float       particleRadius{ 0.6f };  // game units (~1 unit = 1.43 cm)
		float       color[3]{ 0.95f, 0.94f, 0.90f };
		float       opacity{ 0.85f };
		float       milkiness{ 0.85f };      // 0 = clear like water, 1 = dense milky scattering
		float       elasticity{ 0.6f };      // GPU webbing: how strongly it forms stretchy strings (0 = none)
	};

	struct Data
	{
		bool enabled{ true };
		bool debugDraw{ false };
		bool pauseSimulation{ false };  // diagnostic: freeze the fluid (still drawn every frame)

		// Simulation
		int   simBackend{ 1 };          // 0 = CPU, 1 = GPU (compute shaders)
		int   gpuCapacity{ 65536 };     // GPU particle pool
		float gpuParticleRadius{ 0.3f };// GPU particle size, game units (smaller = finer detail, more particles)
		float surfaceTension{ 0.1f };   // GPU: strength of strands, necking and droplet formation
		float gpuStiffness{ 0.3f };     // GPU: 0 = soft and squishy, 1 = rigidly incompressible
		bool  depthCollision{ true };   // GPU: collide with the rendered scene
		bool  depthWorldOnly{ true };   // GPU: depth collision for the world only; actors use their meshes
		float actorMargin{ 8.0f };      // GPU: depth hits this close to an actor's capsules count as that actor
		bool  meshCollision{ true };    // GPU: collide with the skinned actor meshes
		float capsuleScale{ 0.7f };     // GPU: backstop capsules, shrunk to sit inside the body
		float filmMobility{ 1.0f };     // GPU: how freely film slides over surfaces
		float dripRate{ 1.0f };         // GPU: how readily collected film drips off
		float surfaceThickness{ 6.0f }; // GPU: how far behind a visible surface still counts as touching it
		float stringLength{ 14.0f };    // GPU webbing: strings snap beyond this length (game units)
		float strandThickness{ 0.35f }; // GPU webbing: drawn strand thickness relative to a particle (0 = strands not drawn)
		float stringStiffness{ 0.5f };  // GPU webbing: how hard strings pull back
		float stringPlasticity{ 0.3f }; // GPU webbing: how quickly held strings lengthen and thin
		float inheritVelocity{ 1.0f };  // emitted fluid carries this much of the emitter's motion
		float emitClearance{ 0.06f };   // GPU: seconds new fluid ignores collisions, so it clears the emitter's own body
		float flingSensitivity{ 1.0f }; // GPU: how easily sudden body movement throws fluid off
		float transferRate{ 1.0f };     // GPU: how readily fluid moves to another body on contact
		float surfaceOffset{ 0.0f };    // GPU: film distance off the surface, in particle radii (0 = centred on it)
		float surfaceTracking{ 0.6f };  // GPU: pull drifting film back onto visible skin (animations deform skin)
		bool  meshAttach{ true };       // GPU: fluid on a body follows the skinned body mesh, not a single bone
		float meshAttachDistance{ 6.0f };// GPU: furthest from the body mesh a landing can be and still attach to it
		float filmStability{ 0.6f };    // GPU: damps solver jitter in fluid resting on surfaces
		float temporalSmoothing{ 0.6f };// GPU: blends each particle's drawn shape over frames (anti-flicker)
		int   maxParticles{ 1500 };     // CPU backend cap
		int   substeps{ 3 };
		int   solverIterations{ 3 };
		float gravity{ 1.0f };          // multiplier on game gravity
		float airDrag{ 0.02f };
		float residueLifetime{ 20.0f }; // seconds a stuck particle lingers before fading

		// Emission
		float emitSpeed{ 220.0f };      // game units / s at the nozzle
		float emitSpread{ 4.0f };       // cone half-angle, degrees
		float pulseVolume{ 1.0f };      // multiplier on OCum's per-pulse amount
		float minVolume{ 0.5f };        // floor on OCum's amount (a drained character still produces this much)

		// Rendering
		int   renderMode{ 1 };          // 0 = shaded splats (debug), 1 = screen-space fluid
		int   renderStage{ 3 };         // 0 = before UI, 1 = overlay, 2 = before tonemapping, 3 = before anti-aliasing (TAA/DLSS/FSR)
		int   depthConvention{ 0 };     // 0 = auto (from the projection), 1 = standard, 2 = reversed depth
		bool  sceneOcclusion{ true };   // hide fluid behind bodies/world using the game's depth buffer
		int   depthStabilize{ 2 };      // px: nearest-depth filter over the scene depth (fills dithered actors); 0 = off
		float renderRadiusScale{ 1.6f };// drawn sphere size relative to the simulated radius
		float smoothing{ 1.5f };        // surface blur radius, game units
		int   smoothIterations{ 2 };
		float depthThreshold{ 2.0f };   // depth gap (units) the blur won't smooth across
		float thicknessSmoothing{ 1.5f };// blur on thickness/milkiness, relative to the surface smoothing radius
		float minParticlePixels{ 1.5f };// particles never draw smaller than this radius on screen (anti-shimmer)
		float temporalBlend{ 0.7f };    // weight of last frame's fluid surface (TAA-style, anti-flicker); 0 = off
		float stretchAmount{ 1.0f };    // 0 = round particles, 1 = fully shaped by their neighbours
		float maxStretch{ 4.0f };       // longest : shortest axis cap
		float motionStretch{ 1.0f };    // elongation of airborne droplets along their path
		float filmSpread{ 2.0f };       // GPU: fluid on surfaces drawn as flat discs this much wider (0 = off)
		float edgeSoftness{ 0.5f };     // outlines fade out with thickness instead of a hard edge (0 = hard)
		int   normalRadius{ 2 };        // px radius of the surface fit for normals (0 = old 2-tap)
		float groundGrip{ 1.0f };       // GPU: static friction for fluid on the world (0 = slides on any slope)
		float thicknessScale{ 0.6f };   // light absorption per unit of fluid thickness
		float specular{ 0.8f };
		float gloss{ 64.0f };
		float refraction{ 0.5f };
		float depthBias{ 0.5f };        // units of slack when testing against scene depth
		float filmDepthSlack{ 2.0f };   // extra slack for fluid lying on a surface (it sits at the surface's own depth)
		int   lightingMode{ 1 };        // 0 = estimate from the screen, 1 = the game's sun/ambient/lights
		float lightIntensity{ 1.0f };   // multiplier on sun and point lights
		float ambientIntensity{ 1.0f }; // multiplier on the game's directional ambient
		bool  sunShadows{ true };       // screen-space shadow rays toward the sun
		int   maxLights{ 8 };           // nearby point lights considered (up to 8)

		// Containment volumes ("filling")
		bool  enableVolumes{ true };
		float volumeCapacityScale{ 1.0f };
		float drainRate{ 0.05f };       // fraction of contents drained per second

		std::vector<FluidProfile> profiles{
			FluidProfile{},
			FluidProfile{ "Watery", 0.05f, 0.15f, 0.25f, 0.45f, { 0.92f, 0.95f, 1.0f }, 0.45f, 0.08f, 0.0f }
		};
	};

	Data& Get();
	std::mutex& Lock();  // guard reads from the sim thread against menu edits

	void Load();
	void Save();
	void ResetToDefaults();
}
