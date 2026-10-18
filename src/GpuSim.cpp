#include "GpuSim.h"

#include "D3DState.h"
#include "BodyMesh.h"
#include "GpuShaders.h"
#include "TriBinShaders.h"

#include <d3d11.h>
#include <d3dcompiler.h>

#include <cmath>
#include <numbers>

namespace GpuSim
{
	namespace
	{
		template <class T>
		void SafeRelease(T*& p)
		{
			if (p) {
				p->Release();
				p = nullptr;
			}
		}

		// Matches the HLSL structs.
		struct GpuParticle
		{
			float x[3], age, v[3];
			std::uint32_t profile;
			float xp[3];
			std::int32_t attach;
			float local[3], lambda;
			float nLocal[3], pad;
		};
		static_assert(sizeof(GpuParticle) == 80);

		struct GpuProfile
		{
			float         viscosity, cohesion, adhesion, drip;
			std::uint32_t col;
			float         opacity, milk, elasticity;
			float         plasticity, pad0, pad1, pad2;
		};
		static_assert(sizeof(GpuProfile) == 48);

		constexpr UINT kSpringsPerParticle = 8;

		constexpr UINT kSplatStride = 64;
		constexpr UINT kMaxProfiles = 8;
		constexpr UINT kMaxSpawns = 16384;

		struct alignas(16) SimCB
		{
			float         step[4];
			float         kernel[4];
			float         pbf[4];
			float         pbf2[4];
			std::uint32_t counts[4];
			float         life[4];
			float         camPos[4], camRight[4], camUp[4], camFwd[4];
			float         limits[4];  // max speed, max correction per iteration, cohesion rate, unused
			float         depth[4];   // projection a, b, tan x, tan y
			float         depth2[4];  // depth width, height, collision on, surface thickness
			float         film[4];    // capsule scale, mobility, drip rate, film offset
			float         aniso[4];   // stretch amount, max stretch ratio, motion stretch, unused
			float         spring[4];  // string length, stiffness, yield ratio, unused
			float         motion[4];  // fling threshold (acceleration), transfer rate, unused, unused
			float         stable[4];  // film correction scale, temporal blend, debug colours, surface tracking
			float         mesh[4];    // body count, mesh attach on, max attach distance, mesh data changed
			float         mesh2[4];   // triangle grid cell, mesh collision on, depth world-only, actor margin
			std::uint32_t mesh3[4];   // triangle grid hash mask, triangle count
			float         jitter[4];  // scene-depth UV offset
		};

		struct Buffer
		{
			ID3D11Buffer*              buf{ nullptr };
			ID3D11UnorderedAccessView* uav{ nullptr };
			ID3D11ShaderResourceView*  srv{ nullptr };

			void Release()
			{
				SafeRelease(uav);
				SafeRelease(srv);
				SafeRelease(buf);
			}
		};

		ID3D11Device*        g_device{ nullptr };
		ID3D11DeviceContext* g_ctx{ nullptr };

		enum Kernel
		{
			kClear,
			kSpawn,
			kPredict,
			kGridClear,
			kGridBuild,
			kSpringUpdate,
			kSpringSolve,
			kLambda,
			kDelta,
			kApply,
			kVelocity,
			kMeshResolve,
			kViscosity,
			kApplyVelocity,
			kAniso,
			kStrands,
			kKernelCount
		};
		constexpr const char* kKernelNames[kKernelCount] = { "CSClear", "CSSpawn", "CSPredict", "CSGridClear", "CSGridBuild", "CSSpringUpdate", "CSSpringSolve", "CSLambda",
			"CSDelta", "CSApply", "CSVelocity", "CSMeshResolve", "CSViscosity", "CSApplyVelocity", "CSAniso", "CSStrands" };
		ID3D11ComputeShader* g_cs[kKernelCount]{};

		Buffer           g_particles, g_cellHead, g_next, g_scratch, g_splats, g_counters, g_springs, g_history;
		Buffer           g_colliders, g_profiles, g_spawns;
		ID3D11Buffer*    g_cb{ nullptr };
		ID3D11Buffer*    g_staging[3]{};
		std::uint32_t    g_capacity{ 0 };
		std::uint32_t    g_hashSize{ 0 };
		std::uint32_t    g_cursor{ 0 };
		std::uint32_t    g_frame{ 0 };
		std::uint32_t    g_seed{ 1 };
		bool             g_ready{ false };
		bool             g_failed{ false };
		std::atomic_bool g_clearRequested{ false };
		bool             g_needsClear{ true };
		int              g_free{ 0 }, g_stuck{ 0 };
		int              g_recentSpawnFrames{ 0 };
		// Whether fluid exists is decided on the CPU: particles can live at most g_maxLife seconds
		// after the last spawn. The GPU's particle count comes back late and unreliably under load
		// (it read zero on some frames in busy scenes), and gating drawing on it made the whole
		// fluid vanish for those frames and the simulation stall.
		double           g_clock{ 0.0 };
		double           g_lastSpawn{ -1e9 };
		double           g_maxLife{ 30.0 };
		std::string      g_status{ "GPU: not started" };
		SceneDepth       g_depth;

		bool Compile()
		{
			for (int k = 0; k < kKernelCount; ++k) {
				ID3DBlob* blob = nullptr;
				ID3DBlob* err = nullptr;
				const auto hr = D3DCompile(GpuShaders::kSource, std::strlen(GpuShaders::kSource), "OCumFluidSim", nullptr, nullptr,
					kKernelNames[k], "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err);
				if (FAILED(hr)) {
					logs::error("GpuSim: compiling {} failed: {}", kKernelNames[k], err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
					SafeRelease(err);
					return false;
				}
				SafeRelease(err);
				g_device->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &g_cs[k]);
				blob->Release();
				if (!g_cs[k]) return false;
			}
			return true;
		}

		bool MakeStructured(Buffer& b, UINT stride, UINT count, bool uav, bool dynamic)
		{
			D3D11_BUFFER_DESC bd{};
			bd.ByteWidth = stride * count;
			bd.StructureByteStride = stride;
			bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
			bd.BindFlags = D3D11_BIND_SHADER_RESOURCE | (uav ? D3D11_BIND_UNORDERED_ACCESS : 0);
			bd.Usage = dynamic ? D3D11_USAGE_DYNAMIC : D3D11_USAGE_DEFAULT;
			bd.CPUAccessFlags = dynamic ? D3D11_CPU_ACCESS_WRITE : 0;
			if (FAILED(g_device->CreateBuffer(&bd, nullptr, &b.buf))) return false;
			if (FAILED(g_device->CreateShaderResourceView(b.buf, nullptr, &b.srv))) return false;
			if (uav && FAILED(g_device->CreateUnorderedAccessView(b.buf, nullptr, &b.uav))) return false;
			return true;
		}

		bool MakeCounters()
		{
			D3D11_BUFFER_DESC bd{};
			bd.ByteWidth = 16;
			bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
			bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
			if (FAILED(g_device->CreateBuffer(&bd, nullptr, &g_counters.buf))) return false;
			D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
			ud.Format = DXGI_FORMAT_R32_TYPELESS;
			ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
			ud.Buffer.NumElements = 4;
			ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
			if (FAILED(g_device->CreateUnorderedAccessView(g_counters.buf, &ud, &g_counters.uav))) return false;
			D3D11_BUFFER_DESC sd{};
			sd.ByteWidth = 16;
			sd.Usage = D3D11_USAGE_STAGING;
			sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
			for (auto*& s : g_staging)
				if (FAILED(g_device->CreateBuffer(&sd, nullptr, &s))) return false;
			return true;
		}

		void ReleaseParticleBuffers()
		{
			g_particles.Release();
			g_cellHead.Release();
			g_next.Release();
			g_scratch.Release();
			g_splats.Release();
			g_springs.Release();
			g_history.Release();
			g_capacity = 0;
		}

		bool EnsureCapacity(std::uint32_t capacity)
		{
			capacity = std::clamp<std::uint32_t>(capacity, 1024, 262144);
			capacity = (capacity + 255) & ~255u;
			if (capacity == g_capacity) return true;
			ReleaseParticleBuffers();
			g_hashSize = 1;
			while (g_hashSize < capacity * 2) g_hashSize <<= 1;
			if (!MakeStructured(g_particles, sizeof(GpuParticle), capacity, true, false) ||
				!MakeStructured(g_cellHead, 4, g_hashSize, true, false) ||
				!MakeStructured(g_next, 4, capacity, true, false) ||
				!MakeStructured(g_scratch, 16, capacity, true, false) ||
				!MakeStructured(g_splats, kSplatStride, capacity * (1 + kSpringsPerParticle * 2), true, false) ||  // particles, then 2 per webbing link
				!MakeStructured(g_springs, 8, capacity * kSpringsPerParticle, true, false) ||
				!MakeStructured(g_history, 16, capacity * 3, true, false)) {
				logs::error("GpuSim: failed to allocate buffers for {} particles", capacity);
				ReleaseParticleBuffers();
				return false;
			}
			g_capacity = capacity;
			g_cursor = 0;
			g_needsClear = true;
			logs::info("GpuSim: capacity {} particles (hash table {})", capacity, g_hashSize);
			return true;
		}

		bool Init()
		{
			auto& rd = RE::BSGraphics::Renderer::GetSingleton()->GetRuntimeData();
			if (!rd.forwarder || !rd.context) return false;
			g_device = reinterpret_cast<ID3D11Device*>(rd.forwarder);
			g_ctx = reinterpret_cast<ID3D11DeviceContext*>(rd.context);
			if (!Compile()) return false;

			D3D11_BUFFER_DESC cbd{};
			cbd.ByteWidth = sizeof(SimCB);
			cbd.Usage = D3D11_USAGE_DYNAMIC;
			cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
			cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
			if (FAILED(g_device->CreateBuffer(&cbd, nullptr, &g_cb))) return false;
			if (!MakeStructured(g_colliders, sizeof(Collider), kMaxColliders, false, true) ||
				!MakeStructured(g_profiles, sizeof(GpuProfile), kMaxProfiles, false, true) ||
				!MakeStructured(g_spawns, sizeof(SpawnIn), kMaxSpawns, false, true) || !MakeCounters()) {
				logs::error("GpuSim: failed to create buffers");
				return false;
			}
			logs::info("GpuSim: initialized");
			return true;
		}

		template <class T>
		void Upload(ID3D11Buffer* buf, const T* data, std::size_t count)
		{
			D3D11_MAPPED_SUBRESOURCE map{};
			if (SUCCEEDED(g_ctx->Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) {
				std::memcpy(map.pData, data, count * sizeof(T));
				g_ctx->Unmap(buf, 0);
			}
		}

		void Dispatch(Kernel k, std::uint32_t threads, std::uint32_t groupSize = 256)
		{
			if (threads == 0) return;
			g_ctx->CSSetShader(g_cs[k], nullptr, 0);
			g_ctx->Dispatch((threads + groupSize - 1) / groupSize, 1, 1);
		}

		// The game also uses compute; leave its bindings exactly as we found them.
		struct CSBackup
		{
			ID3D11ComputeShader*       cs{ nullptr };
			ID3D11Buffer*              cb{ nullptr };
			ID3D11ShaderResourceView*  srv[11]{};
			ID3D11UnorderedAccessView* uav[8]{};

			void Save()
			{
				g_ctx->CSGetShader(&cs, nullptr, nullptr);
				g_ctx->CSGetConstantBuffers(0, 1, &cb);
				g_ctx->CSGetShaderResources(0, 11, srv);
				g_ctx->CSGetUnorderedAccessViews(0, 8, uav);
			}
			void Restore()
			{
				g_ctx->CSSetShader(cs, nullptr, 0);
				g_ctx->CSSetConstantBuffers(0, 1, &cb);
				g_ctx->CSSetShaderResources(0, 11, srv);
				g_ctx->CSSetUnorderedAccessViews(0, 8, uav, nullptr);
				SafeRelease(cs);
				SafeRelease(cb);
				for (auto*& s : srv) SafeRelease(s);
				for (auto*& u : uav) SafeRelease(u);
			}
		};

		std::uint32_t PackColor(const Settings::FluidProfile& pr)
		{
			auto b = [](float v) { return static_cast<std::uint32_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); };
			return b(pr.color[0]) | (b(pr.color[1]) << 8) | (b(pr.color[2]) << 16);
		}

		// Rest density and relaxation for the chosen particle size, measured on an ideal lattice.
		struct KernelConsts
		{
			float h, poly6, spiky, rho0, eps, wdq;
		};

		KernelConsts MakeKernel(float radius)
		{
			KernelConsts k{};
			const float pi = std::numbers::pi_v<float>;
			k.h = radius * 4.0f;
			k.poly6 = 315.0f / (64.0f * pi * std::pow(k.h, 9.0f));
			k.spiky = -45.0f / (pi * std::pow(k.h, 6.0f));
			auto poly6 = [&](float r2) {
				const float d = k.h * k.h - r2;
				return d > 0 ? k.poly6 * d * d * d : 0.0f;
			};
			const float spacing = radius * 2.0f;
			const int   n = static_cast<int>(std::ceil(k.h / spacing));
			float       rho = 0.0f, grad2 = 0.0f;
			for (int x = -n; x <= n; ++x)
				for (int y = -n; y <= n; ++y)
					for (int z = -n; z <= n; ++z) {
						const float r2 = spacing * spacing * static_cast<float>(x * x + y * y + z * z);
						rho += poly6(r2);
						const float r = std::sqrt(r2);
						if (r > 1e-5f && r < k.h) {
							const float g = k.spiky * (k.h - r) * (k.h - r);
							grad2 += g * g;
						}
					}
			k.rho0 = rho;
			k.eps = grad2 / (rho * rho);  // scaled by stiffness at step time
			k.wdq = poly6(0.04f * k.h * k.h);  // delta q = 0.2 h
			return k;
		}
	}

	namespace
	{
		// Body mesh buffers: static data re-created when the mesh set changes, skinned positions
		// and the body table re-uploaded every frame.
		Buffer        g_meshSkinned, g_meshTris, g_meshAdjStart, g_meshAdjList, g_meshBodies;
		UINT          g_meshSkinnedCap{ 0 };
		std::uint64_t g_meshGeneration{ 0 };
		UINT          g_meshBodyCount{ 0 };

		bool MakeImmutable(Buffer& b, UINT stride, const void* data, UINT count)
		{
			b.Release();
			if (count == 0) return true;
			D3D11_BUFFER_DESC bd{};
			bd.ByteWidth = stride * count;
			bd.StructureByteStride = stride;
			bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
			bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
			bd.Usage = D3D11_USAGE_IMMUTABLE;
			D3D11_SUBRESOURCE_DATA init{ data, 0, 0 };
			return SUCCEEDED(g_device->CreateBuffer(&bd, &init, &b.buf)) && SUCCEEDED(g_device->CreateShaderResourceView(b.buf, nullptr, &b.srv));
		}

		// Triangle grid for mesh collision (see TriBinShaders.h): built each frame from the
		// freshly skinned meshes, then read by the simulation.
		constexpr UINT        kTriHashSize = 1u << 17;
		constexpr float       kTriCell = 4.0f;
		ID3D11ComputeShader*  g_csTriClear{ nullptr };
		ID3D11ComputeShader*  g_csTriBin{ nullptr };
		ID3D11Buffer*         g_triCb{ nullptr };
		Buffer                g_triHead, g_triNext;
		UINT                  g_triNextCap{ 0 };
		UINT                  g_triCount{ 0 };
		bool                  g_triTried{ false };

		bool InitTriBin()
		{
			if (g_triTried) return g_csTriClear && g_csTriBin && g_triCb;
			g_triTried = true;
			const char* names[2]{ "CSTriClear", "CSTriBin" };
			ID3D11ComputeShader** outs[2]{ &g_csTriClear, &g_csTriBin };
			for (int k = 0; k < 2; ++k) {
				ID3DBlob* blob = nullptr;
				ID3DBlob* err = nullptr;
				if (FAILED(D3DCompile(TriBinShaders::kSource, std::strlen(TriBinShaders::kSource), "OCumFluidTriBin", nullptr, nullptr, names[k], "cs_5_0",
						D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err))) {
					logs::error("GpuSim: compiling {} failed: {}", names[k], err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
					SafeRelease(err);
					return false;
				}
				SafeRelease(err);
				g_device->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, outs[k]);
				blob->Release();
			}
			D3D11_BUFFER_DESC cbd{};
			cbd.ByteWidth = 32;
			cbd.Usage = D3D11_USAGE_DYNAMIC;
			cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
			cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
			g_device->CreateBuffer(&cbd, nullptr, &g_triCb);
			if (!MakeStructured(g_triHead, 4, kTriHashSize, true, false)) return false;
			return g_csTriClear && g_csTriBin && g_triCb;
		}

		// Builds the grid; returns false if mesh collision isn't available this frame.
		bool BuildTriGrid(bool a_enabled)
		{
			g_triCount = 0;
			if (!a_enabled || g_meshBodyCount == 0 || !g_meshSkinned.srv || !g_meshTris.srv || !InitTriBin()) return false;
			const auto tris = static_cast<UINT>(BodyMesh::Triangles().size() / 4);
			if (tris == 0) return false;
			if (tris > g_triNextCap) {
				g_triNext.Release();
				g_triNextCap = tris + 4096;
				if (!MakeStructured(g_triNext, 4, g_triNextCap, true, false)) {
					g_triNextCap = 0;
					return false;
				}
			}
			struct
			{
				float         cell[4];
				std::uint32_t counts[4];
			} cb{ { kTriCell, 0, 0, 0 }, { kTriHashSize - 1, tris, 0, 0 } };
			Upload(g_triCb, &cb, 1);

			ID3D11ShaderResourceView*  srvs[2]{ g_meshSkinned.srv, g_meshTris.srv };
			ID3D11UnorderedAccessView* uavs[2]{ g_triHead.uav, g_triNext.uav };
			g_ctx->CSSetConstantBuffers(0, 1, &g_triCb);
			g_ctx->CSSetShaderResources(0, 2, srvs);
			g_ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
			g_ctx->CSSetShader(g_csTriClear, nullptr, 0);
			g_ctx->Dispatch(kTriHashSize / 256, 1, 1);
			g_ctx->CSSetShader(g_csTriBin, nullptr, 0);
			g_ctx->Dispatch((tris + 255) / 256, 1, 1);
			ID3D11UnorderedAccessView* noUav[2]{};
			ID3D11ShaderResourceView*  noSrv[2]{};
			g_ctx->CSSetUnorderedAccessViews(0, 2, noUav, nullptr);
			g_ctx->CSSetShaderResources(0, 2, noSrv);
			g_triCount = tris;
			return true;
		}

		// Returns true if the mesh set changed this frame (attached film must be re-placed).
		bool UploadMeshes(bool a_enabled)
		{
			const auto& bodies = BodyMesh::Bodies();
			g_meshBodyCount = a_enabled ? static_cast<UINT>(std::min<std::size_t>(bodies.size(), BodyMesh::kMaxBodies)) : 0;
			bool changed = false;
			if (BodyMesh::Generation() != g_meshGeneration) {
				g_meshGeneration = BodyMesh::Generation();
				changed = true;
				const auto& tris = BodyMesh::Triangles();
				const auto& adjStart = BodyMesh::AdjStart();
				const auto& adjList = BodyMesh::AdjList();
				if (!MakeImmutable(g_meshTris, 16, tris.data(), static_cast<UINT>(tris.size() / 4)) ||
					!MakeImmutable(g_meshAdjStart, 4, adjStart.data(), static_cast<UINT>(adjStart.size())) ||
					!MakeImmutable(g_meshAdjList, 4, adjList.data(), static_cast<UINT>(adjList.size()))) {
					logs::error("GpuSim: failed to upload body meshes");
					g_meshBodyCount = 0;
				}
				if (!g_meshBodies.buf && !MakeStructured(g_meshBodies, sizeof(BodyMesh::BodyInfo), BodyMesh::kMaxBodies, false, true)) g_meshBodyCount = 0;
			}
			const auto& skinned = BodyMesh::Skinned();
			if (skinned.size() > g_meshSkinnedCap) {
				g_meshSkinned.Release();
				g_meshSkinnedCap = static_cast<UINT>(skinned.size() + 4096);
				if (!MakeStructured(g_meshSkinned, 16, g_meshSkinnedCap, false, true)) {
					g_meshSkinnedCap = 0;
					g_meshBodyCount = 0;
				}
			}
			if (g_meshBodyCount > 0 && !skinned.empty() && g_meshSkinned.buf) {
				Upload(g_meshSkinned.buf, skinned.data(), skinned.size());
				BodyMesh::BodyInfo table[BodyMesh::kMaxBodies]{};
				for (UINT i = 0; i < g_meshBodyCount; ++i) table[i] = bodies[i];
				Upload(g_meshBodies.buf, table, BodyMesh::kMaxBodies);
			} else {
				g_meshBodyCount = 0;
			}
			if (!g_meshTris.srv || !g_meshAdjStart.srv || !g_meshAdjList.srv) g_meshBodyCount = 0;
			return changed;
		}
	}

	bool Step(const Settings::Data& s, StepInput& in)
	{
		if (g_failed) return false;
		if (!g_ready) {
			g_ready = Init();
			g_failed = !g_ready;
			if (g_failed) {
				g_status = "GPU: failed to start (see log)";
				return false;
			}
		}
		if (!EnsureCapacity(static_cast<std::uint32_t>(s.gpuCapacity))) return false;
		if (g_clearRequested.exchange(false)) g_needsClear = true;

		// Slots for new particles: a ring, so when full the oldest residue makes way.
		auto& spawns = *in.spawns;
		if (spawns.size() > kMaxSpawns) spawns.resize(kMaxSpawns);
		for (auto& sp : spawns) {
			sp.slot = g_cursor;
			g_cursor = (g_cursor + 1) % g_capacity;
		}
		g_recentSpawnFrames = spawns.empty() ? std::max(0, g_recentSpawnFrames - 1) : 4;
		g_clock += in.dt;
		if (!spawns.empty()) g_lastSpawn = g_clock;
		g_maxLife = std::max(static_cast<double>(s.residueLifetime), 8.0) + 1.0;

		GpuProfile profiles[kMaxProfiles]{};
		for (std::size_t i = 0; i < s.profiles.size() && i < kMaxProfiles; ++i) {
			const auto& pr = s.profiles[i];
			profiles[i] = { pr.viscosity, pr.cohesion, pr.adhesion, (1.0f - pr.viscosity) * 0.6f, PackColor(pr), pr.opacity, pr.milkiness,
				pr.elasticity, s.stringPlasticity, 0.0f, 0.0f, 0.0f };
		}

		const float radius = std::max(s.gpuParticleRadius, 0.05f);
		const auto  k = MakeKernel(radius);
		const int   sub = std::max(1, s.substeps);
		const float dt = in.dt / static_cast<float>(sub);

		SimCB cb{};
		cb.step[1] = -686.0f * s.gravity;
		cb.step[2] = std::clamp(1.0f - s.airDrag * dt * 10.0f, 0.0f, 1.0f);
		cb.kernel[0] = k.h;
		cb.kernel[1] = k.h * k.h;
		cb.kernel[2] = k.poly6;
		cb.kernel[3] = k.spiky;
		cb.pbf[0] = k.rho0;
		cb.pbf[1] = 1.0f / k.rho0;
		// Stiffness maps to constraint relaxation: soft = large epsilon (partial correction per iteration).
		const float stiff = std::clamp(s.gpuStiffness, 0.0f, 1.0f);
		cb.pbf[2] = k.eps * std::lerp(20.0f, 0.05f, stiff);
		cb.pbf[3] = s.surfaceTension;
		cb.pbf2[0] = std::max(k.wdq, 1e-20f);
		cb.pbf2[1] = radius;
		cb.pbf2[2] = in.floorZ;
		cb.pbf2[3] = s.surfaceTension;
		cb.counts[0] = g_capacity;
		cb.counts[1] = g_hashSize - 1;
		cb.counts[2] = static_cast<std::uint32_t>(std::clamp(in.colliderCount, 0, kMaxColliders));
		cb.counts[3] = static_cast<std::uint32_t>(spawns.size());
		cb.life[0] = s.residueLifetime;
		cb.life[1] = 8.0f;
		cb.life[2] = radius * s.renderRadiusScale;
		cb.life[3] = std::clamp(s.groundGrip, 0.0f, 2.0f);  // static friction on the world
		for (int i = 0; i < 3; ++i) {
			cb.camPos[i] = in.camPos[i];
			cb.camRight[i] = in.camRight[i];
			cb.camUp[i] = in.camUp[i];
			cb.camFwd[i] = in.camFwd[i];
		}

		cb.limits[0] = std::max(s.emitSpeed * 1.5f, 100.0f);
		cb.limits[1] = radius * 0.5f;
		cb.limits[2] = s.surfaceTension * 2.0f;
		cb.limits[3] = std::max(s.emitClearance, 0.0f);
		const bool depthOn = s.depthCollision && g_depth.srv && g_depth.width > 0 && g_depth.b != 0.0f;
		cb.depth[0] = g_depth.a;
		cb.depth[1] = g_depth.b;
		cb.depth[2] = g_depth.tanX;
		cb.depth[3] = g_depth.tanY;
		cb.depth2[0] = g_depth.width;
		cb.depth2[1] = g_depth.height;
		cb.depth2[2] = depthOn ? 1.0f : 0.0f;
		cb.depth2[3] = s.surfaceThickness;
		cb.jitter[0] = g_depth.jitterU;
		cb.jitter[1] = g_depth.jitterV;
		cb.film[0] = s.capsuleScale;
		cb.film[1] = s.filmMobility;
		cb.film[2] = s.dripRate;
		cb.film[3] = radius * s.surfaceOffset;
		cb.aniso[0] = std::clamp(s.stretchAmount, 0.0f, 1.0f);
		cb.aniso[1] = std::max(s.maxStretch, 1.0f);
		cb.aniso[2] = std::max(s.motionStretch, 0.0f);
		cb.aniso[3] = std::max(s.filmSpread, 0.0f);
		cb.spring[0] = std::max(s.stringLength, radius * 2.0f);
		cb.spring[1] = std::clamp(s.stringStiffness, 0.0f, 1.0f);
		cb.spring[2] = 0.15f;
		cb.spring[3] = std::max(s.strandThickness, 0.0f);
		// Fling when the bone's acceleration away from the surface exceeds ~3 g (scaled by adhesion).
		cb.motion[0] = s.flingSensitivity > 0.01f ? 3.0f * 686.0f / s.flingSensitivity : 1e9f;
		cb.motion[1] = std::max(s.transferRate, 0.0f);
		cb.stable[0] = 1.0f - 0.85f * std::clamp(s.filmStability, 0.0f, 1.0f);
		cb.stable[1] = 1.0f - std::clamp(s.temporalSmoothing, 0.0f, 0.95f);  // weight of the new frame
		cb.stable[2] = s.debugDraw ? 1.0f : 0.0f;
		cb.stable[3] = std::clamp(s.surfaceTracking, 0.0f, 1.0f);
		const bool meshChanged = UploadMeshes(s.meshAttach);
		cb.mesh[0] = static_cast<float>(g_meshBodyCount);
		cb.mesh[1] = s.meshAttach && g_meshBodyCount > 0 ? 1.0f : 0.0f;
		cb.mesh[2] = std::max(s.meshAttachDistance, 0.5f);
		cb.mesh[3] = meshChanged ? 1.0f : 0.0f;
		cb.mesh2[0] = kTriCell;
		cb.mesh2[2] = s.depthWorldOnly ? 1.0f : 0.0f;
		cb.mesh2[3] = std::max(s.actorMargin, 0.0f);
		cb.mesh3[0] = kTriHashSize - 1;

		Upload(g_colliders.buf, in.colliders, kMaxColliders);
		Upload(g_profiles.buf, profiles, kMaxProfiles);
		if (!spawns.empty()) Upload(g_spawns.buf, spawns.data(), spawns.size());

		D3DState::Scope scope(g_ctx);
		CSBackup        backup;
		if (!scope.Active()) backup.Save();

		const bool meshCollide = BuildTriGrid(s.meshCollision && s.meshAttach);
		cb.mesh2[1] = meshCollide ? 1.0f : 0.0f;
		cb.mesh3[1] = meshCollide ? g_triCount : 0u;
		const bool                 meshOn = g_meshBodyCount > 0;
		ID3D11ShaderResourceView*  srvs[11]{ g_colliders.srv, g_profiles.srv, g_spawns.srv, depthOn ? g_depth.srv : nullptr,
            meshOn ? g_meshSkinned.srv : nullptr, meshOn ? g_meshTris.srv : nullptr, meshOn ? g_meshAdjStart.srv : nullptr,
            meshOn ? g_meshAdjList.srv : nullptr, meshOn ? g_meshBodies.srv : nullptr, meshCollide ? g_triHead.srv : nullptr,
            meshCollide ? g_triNext.srv : nullptr };
		ID3D11UnorderedAccessView* uavs[8]{ g_particles.uav, g_cellHead.uav, g_next.uav, g_scratch.uav, g_splats.uav, g_counters.uav, g_springs.uav, g_history.uav };
		g_ctx->CSSetShaderResources(0, 11, srvs);
		g_ctx->CSSetUnorderedAccessViews(0, 8, uavs, nullptr);
		g_ctx->CSSetConstantBuffers(0, 1, &g_cb);

		auto setStep = [&](float stepDt) {
			cb.step[0] = stepDt;
			cb.step[3] = static_cast<float>(g_seed++ & 0xFFFFFF);
			Upload(g_cb, &cb, 1);
		};

		setStep(dt);
		if (g_needsClear) {
			Dispatch(kClear, g_capacity);
			g_needsClear = false;
		}
		Dispatch(kSpawn, static_cast<std::uint32_t>(spawns.size()), 64);

		if (dt > 0.0f) {
			for (int i = 0; i < sub; ++i) {
				if (i > 0) {
					cb.mesh[3] = 0.0f;  // stale-mesh re-placement only on the first substep
					setStep(dt);
				}
				Dispatch(kPredict, g_capacity);
				Dispatch(kGridClear, g_hashSize);
				Dispatch(kGridBuild, g_capacity);
				Dispatch(kSpringUpdate, g_capacity);
				for (int it = 0; it < std::max(1, s.solverIterations); ++it) {
					Dispatch(kLambda, g_capacity);
					Dispatch(kDelta, g_capacity);
					Dispatch(kApply, g_capacity);
					Dispatch(kSpringSolve, g_capacity);
					Dispatch(kApply, g_capacity);
				}
				Dispatch(kVelocity, g_capacity);
				Dispatch(kMeshResolve, g_capacity, 64);
				Dispatch(kViscosity, g_capacity);
				Dispatch(kApplyVelocity, g_capacity);
			}
		} else {
			// Paused or no time: keep the grid valid for the splat pass.
			Dispatch(kGridClear, g_hashSize);
			Dispatch(kGridBuild, g_capacity);
		}

		const UINT zero[4]{};
		g_ctx->ClearUnorderedAccessViewUint(g_counters.uav, zero);
		Dispatch(kAniso, g_capacity);
		Dispatch(kStrands, g_capacity * kSpringsPerParticle);

		// Counts come back a couple of frames late; never stall the GPU for them.
		g_ctx->CopyResource(g_staging[g_frame % 3], g_counters.buf);
		D3D11_MAPPED_SUBRESOURCE map{};
		if (g_frame >= 2 && SUCCEEDED(g_ctx->Map(g_staging[(g_frame + 1) % 3], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &map))) {
			const auto* c = static_cast<const std::uint32_t*>(map.pData);
			g_free = static_cast<int>(c[0]);
			g_stuck = static_cast<int>(c[1]);
			g_ctx->Unmap(g_staging[(g_frame + 1) % 3], 0);
		}
		++g_frame;

		ID3D11UnorderedAccessView* noUav[8]{};
		ID3D11ShaderResourceView*  noSrv[11]{};
		g_ctx->CSSetUnorderedAccessViews(0, 8, noUav, nullptr);
		g_ctx->CSSetShaderResources(0, 11, noSrv);
		if (!scope.Active()) backup.Restore();

		g_status = fmt::format("GPU: {} airborne, {} stuck of {} (radius {:.2f} u)", g_free, g_stuck, g_capacity, radius);
		return true;
	}

	void SetSceneDepth(const SceneDepth& a_depth) { g_depth = a_depth; }

	void Clear()
	{
		g_clearRequested = true;
		g_free = g_stuck = 0;
		g_recentSpawnFrames = 0;
		g_lastSpawn = -1e9;
	}

	ID3D11ShaderResourceView* SplatSRV() { return g_ready ? g_splats.srv : nullptr; }
	std::uint32_t             Capacity() { return g_capacity; }
	std::uint32_t             SplatCount() { return g_capacity * (1 + kSpringsPerParticle * 2); }
	bool                      HasParticles() { return g_ready && g_clock - g_lastSpawn < g_maxLife; }

	void Counts(int& a_free, int& a_stuck)
	{
		a_free = g_free;
		a_stuck = g_stuck;
	}

	const char* Status() { return g_status.c_str(); }
}
