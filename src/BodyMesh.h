#pragma once

// Skinned actor meshes for mesh attachment.
//
// For actors near the fluid, finds the skin meshes: body, hands, forearms, feet and calves (by
// their dismember body slots) and the face (the dynamic shape using the FaceGen skin material;
// hair, eyes and brows use other materials and are ignored). Reads bind-pose vertices, bone
// weights and triangles once, and skins them on the CPU every frame with the same formula as the
// game's vertex shader. The face's positions are re-read every frame (expressions, phonemes):
//   world = sum_i weight_i * (bone_i.world * skinToBone_i) * bindPosition
// The GPU simulation attaches surface film to a triangle + barycentric point of this mesh, so
// fluid follows the real skin through any pose, physics or morph instead of a single rigid bone.
//
// Game thread only.
namespace BodyMesh
{
	constexpr int kMaxBodies = 16;  // meshes, across all actors (several per actor)

	struct Float4
	{
		float x, y, z, w;
	};

	// Matches the HLSL BodyInfo struct (32 bytes).
	struct BodyInfo
	{
		std::uint32_t vertexOffset, vertexCount;
		std::uint32_t triOffset, triCount;
		std::int32_t  actorIndex;  // index into this frame's collider actor table, -1 if none
		std::uint32_t pad[3];
	};
	static_assert(sizeof(BodyInfo) == 32);

	// a_actors: this frame's actors in collider-table order (their index is the actor index the
	// GPU sees on colliders). Loads new bodies, drops stale ones, and skins all of them.
	void Update(const std::vector<RE::FormID>& a_actors);
	void Clear();

	// Current frame data (all bodies concatenated in body-table order).
	const std::vector<Float4>&        Skinned();     // per vertex, world space
	const std::vector<std::uint32_t>& Triangles();   // 4 per triangle: v0, v1, v2 (global), 0
	const std::vector<std::uint32_t>& AdjStart();    // per vertex + 1: CSR offsets into AdjList
	const std::vector<std::uint32_t>& AdjList();     // triangles touching each vertex (global)
	const std::vector<BodyInfo>&      Bodies();
	std::uint64_t                     Generation();  // changes whenever the static data above changes

	// Debug: a sample of the skinned mesh's edges in world space.
	void        DebugEdges(std::vector<std::pair<RE::NiPoint3, RE::NiPoint3>>& a_out, int a_maxEdges);
	const char* Status();
}
