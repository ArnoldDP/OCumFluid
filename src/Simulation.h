#pragma once

// CPU particle simulation: viscous particles emitted from actor nodes, colliding with and
// sticking to capsules built from the actors' skeletons. Ticked once per
// frame from the present hook (see Renderer), which also draws the projected snapshot.
namespace Simulation
{
	enum class EmitKind
	{
		kMale,        // ocum_play_cum_shoot_effect: pulsed shot from the Urethra node
		kSquirtSpurt, // ocum_squirt_spurt: short burst from the female genital node
		kSquirtFlow,  // ocum_squirt_flow: longer, weaker stream
	};

	struct Stats
	{
		int free{ 0 };
		int stuck{ 0 };
		int emitters{ 0 };
		int colliders{ 0 };
	};

	// Thread-safe; may be called from event sinks.
	void QueueEmission(RE::TESObjectREFR* a_actor, EmitKind a_kind, float a_amount);
	void TestEmit(EmitKind a_kind);  // emits from the player, for tuning without a scene
	void Clear();

	void        Tick(float a_delta);  // game thread only
	// The camera the frame is actually rendered with (from the renderer's camera cache). When set
	// before Tick, the simulation and its splats use it instead of the NiCamera node, which can be
	// out of step with what was rendered (drift, jitter). Cleared at the end of every Tick.
	void        SetRenderCamera(const float a_pos[3], const float a_right[3], const float a_up[3], const float a_fwd[3]);
	bool        HasActivity();        // any fluid alive, emitting, or queued
	int         TakeCameraDisagreements();  // diagnostic: frames the camera's two orientations disagreed
	Stats       GetStats();
	const char* GpuStatus();
	const char* MeshStatus();

	// Snapshot of the last tick in camera space, for the renderer.
	// One ellipsoid splat in camera space (+x right, +y up, +z forward, game units).
	// i0..i2 are the rows of the inverse ellipsoid matrix, so local = inv * (p - c) and the
	// surface is |local| = 1. Layout matches the HLSL structured buffer (64 bytes).
	struct DrawPoint
	{
		float         c[3];
		float         bound;  // largest semi-axis, for the screen quad
		float         i0[3];
		std::uint32_t col;    // ABGR, alpha = opacity * residue fade
		float         i1[3];
		float         milk;
		float         i2[3];
		float         pad;
	};
	static_assert(sizeof(DrawPoint) == 64);

	struct DrawLine
	{
		float x0, y0, x1, y1;  // 0..1 screen, y up
	};
	struct FrameInfo
	{
		bool  valid{ false };
		bool  gpu{ false };  // splats live on the GPU (GpuSim::SplatSRV), not in the point list
		float focus[3]{};    // world point the fluid is centred around, for picking lights
		float pos[3]{};      // camera position, world
		float right[3]{};  // camera basis, world (view x, y, z)
		float up[3]{};
		float fwd[3]{};
	};
	void GetDrawData(std::vector<DrawPoint>& a_points, std::vector<DrawLine>& a_lines, FrameInfo& a_frame);
}
