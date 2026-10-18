#pragma once

#include "Settings.h"

struct ID3D11ShaderResourceView;

// GPU fluid simulation (position-based fluids in compute shaders). The CPU side (Simulation)
// supplies new particles, body colliders and the camera each frame; everything else, including
// the renderer's ellipsoid splats, stays on the GPU. Main thread only (D3D immediate context).
namespace GpuSim
{
	constexpr int kMaxColliders = 256;

	struct SpawnIn
	{
		float         x[3];
		std::uint32_t profile;
		float         v[3];
		std::uint32_t slot;  // filled in by Step
	};

	// Matches the HLSL Collider struct (112 bytes).
	struct Collider
	{
		float a[3];
		float radius;
		float b[3];
		float valid;
		float r0[4], r1[4], r2[4];  // rows of the bone's world rotation; w = bone velocity x, y, z
		float ts[4];                // translate, scale
		float acc[4];               // bone acceleration, w = actor index
	};
	static_assert(sizeof(Collider) == 112);

	struct StepInput
	{
		float                 dt{ 0 };
		std::vector<SpawnIn>* spawns{ nullptr };
		const Collider*       colliders{ nullptr };  // kMaxColliders entries, stable slots
		int                   colliderCount{ 0 };    // highest used slot + 1
		float                 floorZ{ -1e9f };
		float                 camPos[3]{}, camRight[3]{}, camUp[3]{}, camFwd[3]{};
	};

	// The rendered scene's depth for collisions, set by the renderer before each tick.
	struct SceneDepth
	{
		ID3D11ShaderResourceView* srv{ nullptr };
		float                     a{ 0 }, b{ 0 };        // view depth = b / (ndc - a)
		float                     tanX{ 1 }, tanY{ 1 };
		float                     width{ 0 }, height{ 0 };
		float                     jitterU{ 0 }, jitterV{ 0 };  // TAA/upscaler jitter, in UV
	};
	void SetSceneDepth(const SceneDepth& a_depth);

	bool Step(const Settings::Data& a_settings, StepInput& a_in);
	void Clear();

	ID3D11ShaderResourceView* SplatSRV();  // valid after a successful Step
	std::uint32_t             Capacity();
	std::uint32_t             SplatCount();  // particles plus webbing strand pieces
	bool                      HasParticles();
	void                      Counts(int& a_free, int& a_stuck);
	const char*               Status();
}
