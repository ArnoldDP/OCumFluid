#pragma once

// Spatial hash of the skinned actor-mesh triangles, rebuilt once per frame for mesh collision.
// Each triangle goes into the cell of its centroid (cells are larger than a triangle), as a
// linked list (head per cell, next per triangle). Its own small pass because the main
// simulation shaders already use all of the compute shader's writable buffer slots; the
// simulation reads these as read-only buffers.
namespace TriBinShaders
{
	inline constexpr const char* kSource = R"(
cbuffer Bin : register(b0)
{
	float4 gCell;    // cell size, unused x3
	uint4  gCounts;  // hash mask, triangle count, unused, unused
};

StructuredBuffer<float4>   tSkinned : register(t0);
StructuredBuffer<uint4>    tTris    : register(t1);
RWStructuredBuffer<int>    uHead    : register(u0);
RWStructuredBuffer<int>    uNext    : register(u1);

uint HashCell(int3 c)
{
	return ((uint)(c.x * 73856093) ^ (uint)(c.y * 19349663) ^ (uint)(c.z * 83492791)) & gCounts.x;
}

[numthreads(256, 1, 1)]
void CSTriClear(uint3 id : SV_DispatchThreadID)
{
	if (id.x <= gCounts.x) uHead[id.x] = -1;
}

[numthreads(256, 1, 1)]
void CSTriBin(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= gCounts.y) return;
	uint4  t = tTris[id.x];
	float3 c = (tSkinned[t.x].xyz + tSkinned[t.y].xyz + tSkinned[t.z].xyz) / 3.0;
	int    prev;
	InterlockedExchange(uHead[HashCell((int3)floor(c / gCell.x))], (int)id.x, prev);
	uNext[id.x] = prev;
}
)";
}
