#include "Renderer.h"

#include "D3DState.h"
#include "FluidShaders.h"
#include "GpuSim.h"
#include "Settings.h"
#include "Simulation.h"

#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi.h>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "d3dcompiler.lib")

namespace Renderer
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

		struct LineVertex
		{
			float         x, y;  // NDC
			std::uint32_t col;
		};

		constexpr int kMaxLights = 8;

		struct alignas(16) FrameCB
		{
			float screen[4];
			float proj[4];
			float tan[4];
			float params[4];
			float params2[4];
			float misc[4];
			// Lighting, all in view space.
			float sunDir[4];               // direction toward the sun; w = sun present
			float sunColor[4];             // rgb; w = screen-space shadows on
			float ambient[3][4];           // directional ambient: colour.c = dot(row_c.xyz, n) + row_c.w
			float lightPos[kMaxLights][4]; // xyz, w = radius
			float lightColor[kMaxLights][4];
			float lighting[4];             // light count, mode (0 estimate, 1 game), unused, unused
			float smooth[4];               // thickness blur scale
			float camPos[4], camRight[4], camUp[4], camFwd[4];      // this frame's camera (world)
			float prevPos[4], prevRight[4], prevUp[4], prevFwd[4];  // last frame's
			float temporal[4];             // history weight, history valid, depth tolerance, hole fill
			float jitter[4];               // TAA/upscaler jitter in UV, film depth slack, drawing jittered
			float res[4];                  // rendered fraction of the targets, last frame's jitter
			float curVP[16];               // the game's un-jittered view-projection (motion vectors)
			float prevVP[16];
		};

		struct Target
		{
			ID3D11Texture2D*          tex{ nullptr };
			ID3D11RenderTargetView*   rtv{ nullptr };
			ID3D11ShaderResourceView* srv{ nullptr };

			void Release()
			{
				SafeRelease(srv);
				SafeRelease(rtv);
				SafeRelease(tex);
			}
		};

		constexpr UINT kSplatSlot = 5;
		constexpr UINT kPSSlots = 9;

		ID3D11Device*        g_device{ nullptr };
		ID3D11DeviceContext* g_ctx{ nullptr };
		IDXGISwapChain*      g_swap{ nullptr };

		ID3D11VertexShader* g_vsSplat{ nullptr };
		ID3D11VertexShader* g_vsFull{ nullptr };
		ID3D11VertexShader* g_vsLine{ nullptr };
		ID3D11PixelShader*  g_psDepth{ nullptr };
		ID3D11PixelShader*  g_psThick{ nullptr };
		ID3D11PixelShader*  g_psAtrousDepth{ nullptr };
		ID3D11PixelShader*  g_psAtrousThick{ nullptr };
		ID3D11PixelShader*  g_psMinDepth{ nullptr };
		ID3D11PixelShader*  g_psTemporal{ nullptr };
		ID3D11PixelShader*  g_psComposite{ nullptr };
		ID3D11PixelShader*  g_psSplatShade{ nullptr };
		ID3D11PixelShader*  g_psLine{ nullptr };
		ID3D11InputLayout*  g_lineLayout{ nullptr };

		ID3D11Buffer*             g_splatBuf{ nullptr };
		ID3D11ShaderResourceView* g_splatSrv{ nullptr };
		UINT                      g_splatCapacity{ 0 };
		ID3D11ShaderResourceView* g_activeSrv{ nullptr };  // CPU upload or GPU simulation output
		UINT                      g_activeCount{ 0 };
		ID3D11Buffer*             g_lineVb{ nullptr };
		UINT                      g_lineCapacity{ 0 };
		ID3D11Buffer*             g_cb{ nullptr };

		ID3D11BlendState*        g_blendAlpha{ nullptr };
		ID3D11BlendState*        g_blendAdd{ nullptr };
		ID3D11BlendState*        g_blendNone{ nullptr };
		ID3D11BlendState*        g_blendAlphaMV{ nullptr };  // RT0 alpha blended, RT1 motion vectors replaced
		ID3D11RasterizerState*   g_raster{ nullptr };
		ID3D11DepthStencilState* g_depthOff{ nullptr };
		ID3D11DepthStencilState* g_depthLess{ nullptr };
		ID3D11SamplerState*      g_sampPoint{ nullptr };
		ID3D11SamplerState*      g_sampLinear{ nullptr };

		// Size-dependent targets, rebuilt when the destination changes size or format.
		UINT                    g_width{ 0 }, g_height{ 0 };
		DXGI_FORMAT             g_colorFormat{ DXGI_FORMAT_UNKNOWN };
		Target                  g_depthA, g_depthB, g_thick, g_milk, g_thickB, g_milkB, g_background;
		// Temporal history: two sets, ping-ponged (one read as last frame, one written).
		Target                  g_histDepth[2], g_histThick[2], g_histMilk[2];
		int                     g_histRead{ 0 };
		bool                    g_histValid{ false };
		std::uint64_t           g_frameIndex{ 0 };
		std::uint64_t           g_lastFluidFrame{ ~0ull };
		Simulation::FrameInfo   g_prevCamera;
		bool                    g_hasBackground{ false };
		ID3D11Texture2D*        g_zTex{ nullptr };
		ID3D11DepthStencilView* g_zDsv{ nullptr };

		bool g_ready{ false };
		bool g_failed{ false };
		bool g_loggedDepth{ false };

		// Per-frame coordination between the in-scene (HDR) hook and the present hook.
		bool g_tickedThisFrame{ false };

		std::vector<Simulation::DrawPoint> g_points;
		std::vector<Simulation::DrawLine>  g_lines;
		std::vector<LineVertex>            g_lineVerts;

		ID3DBlob* Compile(const char* entry, const char* target)
		{
			ID3DBlob* blob = nullptr;
			ID3DBlob* err = nullptr;
			const auto hr = D3DCompile(FluidShaders::kSource, std::strlen(FluidShaders::kSource), "OCumFluid", nullptr, nullptr,
				entry, target, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err);
			if (FAILED(hr)) {
				logs::error("Renderer: compiling {} failed: {}", entry, err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
				SafeRelease(err);
				return nullptr;
			}
			SafeRelease(err);
			return blob;
		}

		bool CreatePS(const char* entry, ID3D11PixelShader** out)
		{
			auto* b = Compile(entry, "ps_5_0");
			if (!b) return false;
			g_device->CreatePixelShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, out);
			b->Release();
			return *out != nullptr;
		}

		bool CreateVS(const char* entry, ID3D11VertexShader** out, ID3DBlob** keep = nullptr)
		{
			auto* b = Compile(entry, "vs_5_0");
			if (!b) return false;
			g_device->CreateVertexShader(b->GetBufferPointer(), b->GetBufferSize(), nullptr, out);
			if (keep) {
				*keep = b;
			} else {
				b->Release();
			}
			return *out != nullptr;
		}

		bool Init()
		{
			auto* window = RE::BSGraphics::Renderer::GetCurrentRenderWindow();
			auto& rd = RE::BSGraphics::Renderer::GetSingleton()->GetRuntimeData();
			if (!window || !window->swapChain || !rd.forwarder || !rd.context) return false;
			g_swap = reinterpret_cast<IDXGISwapChain*>(window->swapChain);
			g_device = reinterpret_cast<ID3D11Device*>(rd.forwarder);
			g_ctx = reinterpret_cast<ID3D11DeviceContext*>(rd.context);

			ID3DBlob* lineBlob = nullptr;
			if (!CreateVS("VSSplat", &g_vsSplat) || !CreateVS("VSFull", &g_vsFull) || !CreateVS("VSLine", &g_vsLine, &lineBlob)) {
				SafeRelease(lineBlob);
				return false;
			}
			const D3D11_INPUT_ELEMENT_DESC layout[] = {
				{ "POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
				{ "COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0, 8, D3D11_INPUT_PER_VERTEX_DATA, 0 },
			};
			g_device->CreateInputLayout(layout, 2, lineBlob->GetBufferPointer(), lineBlob->GetBufferSize(), &g_lineLayout);
			lineBlob->Release();

			if (!CreatePS("PSDepth", &g_psDepth) || !CreatePS("PSThick", &g_psThick) || !CreatePS("PSAtrousDepth", &g_psAtrousDepth) || !CreatePS("PSAtrousThick", &g_psAtrousThick) || !CreatePS("PSMinDepth", &g_psMinDepth) || !CreatePS("PSTemporal", &g_psTemporal) ||
				!CreatePS("PSComposite", &g_psComposite) || !CreatePS("PSSplatShade", &g_psSplatShade) || !CreatePS("PSLine", &g_psLine)) {
				return false;
			}

			D3D11_BUFFER_DESC cbd{};
			cbd.ByteWidth = sizeof(FrameCB);
			cbd.Usage = D3D11_USAGE_DYNAMIC;
			cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
			cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
			g_device->CreateBuffer(&cbd, nullptr, &g_cb);

			D3D11_BLEND_DESC bd{};
			auto&            rt = bd.RenderTarget[0];
			rt.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
			g_device->CreateBlendState(&bd, &g_blendNone);
			rt.BlendEnable = TRUE;
			rt.SrcBlend = D3D11_BLEND_SRC_ALPHA;
			rt.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
			rt.BlendOp = D3D11_BLEND_OP_ADD;
			rt.SrcBlendAlpha = D3D11_BLEND_ONE;
			rt.DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
			rt.BlendOpAlpha = D3D11_BLEND_OP_ADD;
			g_device->CreateBlendState(&bd, &g_blendAlpha);
			{
				D3D11_BLEND_DESC mv = bd;
				mv.IndependentBlendEnable = TRUE;
				mv.RenderTarget[1].BlendEnable = FALSE;
				mv.RenderTarget[1].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED | D3D11_COLOR_WRITE_ENABLE_GREEN;
				g_device->CreateBlendState(&mv, &g_blendAlphaMV);
			}
			rt.SrcBlend = rt.DestBlend = rt.SrcBlendAlpha = rt.DestBlendAlpha = D3D11_BLEND_ONE;
			g_device->CreateBlendState(&bd, &g_blendAdd);  // IndependentBlendEnable off: applies to both MRT targets

			D3D11_RASTERIZER_DESC rs{};
			rs.FillMode = D3D11_FILL_SOLID;
			rs.CullMode = D3D11_CULL_NONE;
			rs.DepthClipEnable = TRUE;
			g_device->CreateRasterizerState(&rs, &g_raster);

			D3D11_DEPTH_STENCIL_DESC ds{};
			g_device->CreateDepthStencilState(&ds, &g_depthOff);
			ds.DepthEnable = TRUE;
			ds.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
			ds.DepthFunc = D3D11_COMPARISON_LESS;
			g_device->CreateDepthStencilState(&ds, &g_depthLess);

			D3D11_SAMPLER_DESC sd{};
			sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
			sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
			sd.MaxLOD = D3D11_FLOAT32_MAX;
			g_device->CreateSamplerState(&sd, &g_sampPoint);
			sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
			g_device->CreateSamplerState(&sd, &g_sampLinear);

			if (!g_lineLayout || !g_cb || !g_blendNone || !g_blendAlpha || !g_blendAdd || !g_raster || !g_depthOff || !g_depthLess ||
				!g_sampPoint || !g_sampLinear) {
				logs::error("Renderer: failed to create D3D11 resources");
				return false;
			}
			logs::info("Renderer: initialized");
			return true;
		}

		bool Ready()
		{
			if (g_failed) return false;
			if (!g_ready) {
				g_ready = Init();
				g_failed = !g_ready;
			}
			return g_ready;
		}

		bool MakeTarget(Target& t, UINT w, UINT h, DXGI_FORMAT fmt, bool renderTarget)
		{
			D3D11_TEXTURE2D_DESC td{};
			td.Width = w;
			td.Height = h;
			td.MipLevels = 1;
			td.ArraySize = 1;
			td.Format = fmt;
			td.SampleDesc.Count = 1;
			td.Usage = D3D11_USAGE_DEFAULT;
			td.BindFlags = D3D11_BIND_SHADER_RESOURCE | (renderTarget ? D3D11_BIND_RENDER_TARGET : 0);
			if (FAILED(g_device->CreateTexture2D(&td, nullptr, &t.tex))) return false;
			if (renderTarget && FAILED(g_device->CreateRenderTargetView(t.tex, nullptr, &t.rtv))) return false;
			return SUCCEEDED(g_device->CreateShaderResourceView(t.tex, nullptr, &t.srv));
		}

		void ReleaseTargets()
		{
			g_depthA.Release();
			g_depthB.Release();
			g_thick.Release();
			g_milk.Release();
			g_thickB.Release();
			for (int k = 0; k < 2; ++k) {
				g_histDepth[k].Release();
				g_histThick[k].Release();
				g_histMilk[k].Release();
			}
			g_histValid = false;
			g_milkB.Release();
			g_background.Release();
			SafeRelease(g_zDsv);
			SafeRelease(g_zTex);
			g_width = g_height = 0;
		}

		bool EnsureTargets(const D3D11_TEXTURE2D_DESC& dst)
		{
			if (dst.Width == g_width && dst.Height == g_height && dst.Format == g_colorFormat) return true;
			ReleaseTargets();
			if (!MakeTarget(g_depthA, dst.Width, dst.Height, DXGI_FORMAT_R32_FLOAT, true) ||
				!MakeTarget(g_depthB, dst.Width, dst.Height, DXGI_FORMAT_R32_FLOAT, true) ||
				!MakeTarget(g_thick, dst.Width, dst.Height, DXGI_FORMAT_R16G16B16A16_FLOAT, true) ||
				!MakeTarget(g_milk, dst.Width, dst.Height, DXGI_FORMAT_R16_FLOAT, true) ||
				!MakeTarget(g_thickB, dst.Width, dst.Height, DXGI_FORMAT_R16G16B16A16_FLOAT, true) ||
				!MakeTarget(g_milkB, dst.Width, dst.Height, DXGI_FORMAT_R16_FLOAT, true) ||
				!MakeTarget(g_histDepth[0], dst.Width, dst.Height, DXGI_FORMAT_R32_FLOAT, true) ||
				!MakeTarget(g_histDepth[1], dst.Width, dst.Height, DXGI_FORMAT_R32_FLOAT, true) ||
				!MakeTarget(g_histThick[0], dst.Width, dst.Height, DXGI_FORMAT_R16G16B16A16_FLOAT, true) ||
				!MakeTarget(g_histThick[1], dst.Width, dst.Height, DXGI_FORMAT_R16G16B16A16_FLOAT, true) ||
				!MakeTarget(g_histMilk[0], dst.Width, dst.Height, DXGI_FORMAT_R16_FLOAT, true) ||
				!MakeTarget(g_histMilk[1], dst.Width, dst.Height, DXGI_FORMAT_R16_FLOAT, true)) {
				logs::error("Renderer: failed to create {}x{} fluid targets", dst.Width, dst.Height);
				ReleaseTargets();
				return false;
			}
			// Copy of the scene for refraction/reflection. Optional: without it we alpha-blend instead.
			g_hasBackground = MakeTarget(g_background, dst.Width, dst.Height, dst.Format, false);
			if (!g_hasBackground) g_background.Release();

			D3D11_TEXTURE2D_DESC zd{};
			zd.Width = dst.Width;
			zd.Height = dst.Height;
			zd.MipLevels = 1;
			zd.ArraySize = 1;
			zd.Format = DXGI_FORMAT_D32_FLOAT;
			zd.SampleDesc.Count = 1;
			zd.BindFlags = D3D11_BIND_DEPTH_STENCIL;
			if (FAILED(g_device->CreateTexture2D(&zd, nullptr, &g_zTex)) || FAILED(g_device->CreateDepthStencilView(g_zTex, nullptr, &g_zDsv))) {
				logs::error("Renderer: failed to create fluid depth buffer");
				ReleaseTargets();
				return false;
			}
			g_width = dst.Width;
			g_height = dst.Height;
			g_colorFormat = dst.Format;
			logs::info("Renderer: targets {}x{} (colour format {}, refraction {})", g_width, g_height,
				static_cast<int>(g_colorFormat), g_hasBackground ? "on" : "off");
			return true;
		}

		ID3D11ShaderResourceView* RawSceneDepthSRV()
		{
			auto& depth = RE::BSGraphics::Renderer::GetSingleton()->GetDepthStencilData();
			auto* srv = reinterpret_cast<ID3D11ShaderResourceView*>(depth.depthStencils[RE::RENDER_TARGET_DEPTHSTENCIL::kMAIN].depthSRV);
			if (!g_loggedDepth) {
				g_loggedDepth = true;
				logs::info("Renderer: scene depth {}", srv ? "found" : "missing (occlusion disabled)");
			}
			return srv;
		}

		// Stabilised scene depth (see PSMinDepth), rebuilt once per frame before the simulation.
		Target                    g_minA, g_minB;
		UINT                      g_minWidth{ 0 }, g_minHeight{ 0 };
		ID3D11ShaderResourceView* g_stableDepth{ nullptr };  // valid for the current frame only

		ID3D11ShaderResourceView* SceneDepthSRV() { return g_stableDepth ? g_stableDepth : RawSceneDepthSRV(); }

		// The projection the game actually renders with. Its z terms convert the depth buffer to
		// view-space depth without needing near/far (works for standard and reversed depth), and
		// its diagonal gives the true field-of-view tangents.
		struct Projection
		{
			float a{ 0 }, b{ 0 };  // view depth = b / (ndcDepth - a)
			float tanX{ 1 }, tanY{ 1 };
			float jitterU{ 0 }, jitterV{ 0 };  // this frame's TAA/upscaler sub-pixel camera offset, in UV
			bool  valid{ false };
		};

		// The camera this frame was rendered with: the main world camera's entry in the renderer's
		// camera cache, where its matrices and its eye (posAdjust, the origin of camera-relative
		// space) were stored together when the frame was set up. Reading them from the live shadow
		// state or the NiCamera node instead can pair a matrix with an eye from a different moment,
		// which shows up as fluid drifting with camera motion and jittering on surfaces.
		struct CachedCamera
		{
			bool                     valid{ false };
			float                    eyeOffset{ 0.0f };  // diagnostic: view-matrix offset from posAdjust
			RE::NiPoint3             eye;
			RE::BSGraphics::ViewData view{};
		};
		CachedCamera g_cam;

		CachedCamera ReadCachedCamera()
		{
			CachedCamera c;
			auto*        state = RE::BSGraphics::State::GetSingleton();
			auto*        worldCam = RE::Main::WorldRootCamera();
			if (!state || !worldCam) return c;
			// members read directly: CommonLib's GetCameraStateRuntimeData() offset ignores the
			// 16-byte alignment padding before camViewData
			RE::BSGraphics::CameraStateData* jittered = nullptr;
			RE::BSGraphics::CameraStateData* any = nullptr;
			auto&                            cache = state->GetRuntimeData().cameraDataCacheA;
			for (std::uint32_t i = 0; i < cache.size(); ++i) {
				auto& e = cache[i];
				if (e.referenceCamera != worldCam) continue;
				any = &e;
				if (std::memcmp(&e.camViewData.viewProjMat, &e.camViewData.viewProjMatrixUnjittered, sizeof(e.camViewData.viewProjMat)) != 0)
					jittered = &e;  // the main pass renders (and writes depth) jittered
			}
			if (auto* e = jittered ? jittered : any) {
				c.valid = true;
				c.view = e->camViewData;
				// posAdjust is the origin of camera-relative space; the view matrix can still carry a
				// translation from it to the actual eye. The simulation builds its rays from the eye
				// and the basis alone, so fold that offset in (row-vector layout: eye = -t * R^T).
				float m[16];
				std::memcpy(m, &c.view.viewMat, sizeof(m));
				const float t[3]{ m[12], m[13], m[14] };
				RE::NiPoint3 off{ -(t[0] * m[0] + t[1] * m[1] + t[2] * m[2]),
					-(t[0] * m[4] + t[1] * m[5] + t[2] * m[6]),
					-(t[0] * m[8] + t[1] * m[9] + t[2] * m[10]) };
				if (!std::isfinite(off.x) || off.Length() > 100.0f) off = {};
				c.eyeOffset = off.Length();
				c.eye = e->posAdjust + off;
			}
			return c;
		}

		// Per-10s diagnostics while fluid exists (see ReportDraws).
		std::atomic<int> g_cntDrawn{ 0 }, g_cntProjReused{ 0 }, g_cntNoProj{ 0 }, g_cntNoSplats{ 0 }, g_cntNoFrame{ 0 };
		float            g_drawReportTimer{ 0.0f };

		Projection ReadProjection();

		// The renderer's shared camera state is read at the end of the frame, after other passes
		// (cubemaps, mod effects, ...) may have left their own camera in it. The main view always
		// has the screen's aspect ratio; anything else is someone else's camera, so keep using the
		// last projection that was the main one instead of drawing the fluid with it.
		Projection GameProjection()
		{
			static Projection lastGood;
			const Projection  p = ReadProjection();
			float             screenAspect = 0.0f;
			if (g_swap) {
				DXGI_SWAP_CHAIN_DESC sd{};
				if (SUCCEEDED(g_swap->GetDesc(&sd)) && sd.BufferDesc.Height > 0)
					screenAspect = static_cast<float>(sd.BufferDesc.Width) / static_cast<float>(sd.BufferDesc.Height);
			}
			const float aspect = p.valid && p.tanY > 0.0f ? p.tanX / p.tanY : 0.0f;
			const bool  mainView = p.valid && (screenAspect <= 0.0f || std::abs(aspect / screenAspect - 1.0f) < 0.03f) && p.tanY > 0.05f && p.tanY < 5.0f;
			if (mainView) {
				lastGood = p;
				return p;
			}
			if (lastGood.valid) {
				++g_cntProjReused;
				return lastGood;
			}
			++g_cntNoProj;
			return Projection{};
		}

		Projection ReadProjection()
		{
			Projection p;
			if (auto* state = RE::BSGraphics::RendererShadowState::GetSingleton()) {
				const auto  view = g_cam.valid ? g_cam.view : state->GetRuntimeData().cameraData.getEye();
				const auto& m = view.projMatrixUnjittered.m;
				const auto& j = view.projMat.m;  // jittered: what the scene (and its depth) was rendered with
				float       jx = 0.0f, jy = 0.0f;
				if (std::abs(m[2][3] - 1.0f) < 0.01f) {
					p.b = m[3][2];  // row-vector layout
					jx = j[2][0] - m[2][0];
					jy = j[2][1] - m[2][1];
				} else if (std::abs(m[3][2] - 1.0f) < 0.01f) {
					p.b = m[2][3];  // column-vector layout
					jx = j[0][2] - m[0][2];
					jy = j[1][2] - m[1][2];
				}
				// The scene sits shifted by the jitter; sample its depth there so fluid and scene line up.
				if (std::isfinite(jx) && std::isfinite(jy) && std::abs(jx) < 0.05f && std::abs(jy) < 0.05f) {
					p.jitterU = jx * 0.5f;
					p.jitterV = -jy * 0.5f;
				}
				p.a = m[2][2];
				p.valid = p.b != 0.0f && m[0][0] > 0.0f && m[1][1] > 0.0f;
				if (p.valid) {
					p.tanX = 1.0f / m[0][0];
					p.tanY = 1.0f / m[1][1];
				}
				static bool logged = false;
				if (!logged) {
					logged = true;
					logs::info("Renderer: game projection [{:.4f} {:.4f} {:.4f} {:.4f} | {:.4f} {:.4f} {:.4f} {:.4f} | {:.4f} {:.4f} {:.4f} {:.4f} | {:.4f} {:.4f} {:.4f} {:.4f}] -> {}",
						m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3],
						m[2][0], m[2][1], m[2][2], m[2][3], m[3][0], m[3][1], m[3][2], m[3][3], p.valid ? "ok" : "unusable");
				}
			}
			return p;
		}

		// Debug: read back the scene depth at screen centre and log it as view depth, to check
		// the depth buffer is valid at our injection point and the projection decodes it.
		ID3D11Texture2D* g_probe{ nullptr };
		bool             g_probePending{ false };
		float            g_probeTimer{ 0.0f };

		void ProbeDepth(const Projection& a_proj, float a_dt)
		{
			auto& ds = RE::BSGraphics::Renderer::GetSingleton()->GetDepthStencilData().depthStencils[RE::RENDER_TARGET_DEPTHSTENCIL::kMAIN];
			auto* tex = reinterpret_cast<ID3D11Texture2D*>(ds.texture);
			if (!tex) return;
			D3D11_TEXTURE2D_DESC td{};
			tex->GetDesc(&td);

			if (g_probePending && g_probe) {
				D3D11_MAPPED_SUBRESOURCE map{};
				if (SUCCEEDED(g_ctx->Map(g_probe, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &map))) {
					const auto raw = *static_cast<const std::uint32_t*>(map.pData);
					g_ctx->Unmap(g_probe, 0);
					g_probePending = false;
					float d = 0.0f;
					if (td.Format == DXGI_FORMAT_R32_TYPELESS || td.Format == DXGI_FORMAT_D32_FLOAT || td.Format == DXGI_FORMAT_R32_FLOAT) {
						std::memcpy(&d, &raw, 4);
					} else {
						d = static_cast<float>(raw & 0xFFFFFF) / 16777215.0f;
					}
					logs::info("Renderer probe: depth format {} {}x{}, centre raw {:.6f} -> view depth {:.1f} units",
						static_cast<int>(td.Format), td.Width, td.Height, d, a_proj.b / (d - a_proj.a));
				}
				return;
			}

			g_probeTimer -= a_dt;
			if (g_probeTimer > 0.0f) return;
			g_probeTimer = 3.0f;
			if (!g_probe) {
				D3D11_TEXTURE2D_DESC sd{};
				sd.Width = sd.Height = 1;
				sd.MipLevels = sd.ArraySize = 1;
				sd.Format = td.Format;
				sd.SampleDesc.Count = 1;
				sd.Usage = D3D11_USAGE_STAGING;
				sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
				if (FAILED(g_device->CreateTexture2D(&sd, nullptr, &g_probe))) return;
			}
			const D3D11_BOX box{ td.Width / 2, td.Height / 2, 0, td.Width / 2 + 1, td.Height / 2 + 1, 1 };
			g_ctx->CopySubresourceRegion(g_probe, 0, 0, 0, 0, tex, 0, &box);
			g_probePending = true;
		}

		// The game's lighting for this frame, converted into the camera space the shader uses.
		struct SceneLighting
		{
			bool        hasSun{ false };
			int         lights{ 0 };
			std::string status{ "not gathered yet" };
		};
		SceneLighting g_lighting;
		std::mutex    g_statusLock;
		std::string   g_statusText{ "Lighting: waiting for a frame with fluid" };

		RE::NiPoint3 ToView(const Simulation::FrameInfo& f, const RE::NiPoint3& v)
		{
			return { v.x * f.right[0] + v.y * f.right[1] + v.z * f.right[2],
				v.x * f.up[0] + v.y * f.up[1] + v.z * f.up[2],
				v.x * f.fwd[0] + v.y * f.fwd[1] + v.z * f.fwd[2] };
		}

		void GatherLighting(const Settings::Data& s, const Simulation::FrameInfo& f, FrameCB& cb)
		{
			cb.lighting[1] = static_cast<float>(s.lightingMode);
			if (s.lightingMode != 1) {
				std::scoped_lock l(g_statusLock);
				g_statusText = "Lighting: estimated from the screen";
				return;
			}

			auto& state = RE::BSShaderManager::State::GetSingleton();

			// Directional ambient: per colour channel, a linear function of the world normal.
			// Re-express it against the view-space normal: n_world = right*n.x + up*n.y + fwd*n.z.
			const auto& amb = state.directionalAmbientTransform;
			for (int c = 0; c < 3; ++c) {
				const RE::NiPoint3 row{ amb.rotate.entry[c][0], amb.rotate.entry[c][1], amb.rotate.entry[c][2] };
				const RE::NiPoint3 v = ToView(f, row) * (amb.scale * s.ambientIntensity);
				cb.ambient[c][0] = v.x;
				cb.ambient[c][1] = v.y;
				cb.ambient[c][2] = v.z;
				const float t = c == 0 ? amb.translate.x : (c == 1 ? amb.translate.y : amb.translate.z);
				cb.ambient[c][3] = t * s.ambientIntensity;
			}

			auto*        ssn = state.shadowSceneNode[0];
			bool         hasSun = false;
			int          count = 0;
			RE::BSLight* sun = ssn ? ssn->GetRuntimeData().sunLight : nullptr;
			if (sun && sun->light) {
				if (auto* dl = netimmerse_cast<RE::NiDirectionalLight*>(sun->light.get())) {
					const auto&        ld = dl->GetLightRuntimeData();
					const RE::NiPoint3 dir = ToView(f, dl->GetDirectionalLightRuntimeData().worldDir * -1.0f);
					const float        len = dir.Length();
					if (len > 1e-4f) {
						hasSun = true;
						cb.sunDir[0] = dir.x / len;
						cb.sunDir[1] = dir.y / len;
						cb.sunDir[2] = dir.z / len;
						cb.sunDir[3] = 1.0f;
						const float k = ld.fade * s.lightIntensity;
						cb.sunColor[0] = ld.diffuse.red * k;
						cb.sunColor[1] = ld.diffuse.green * k;
						cb.sunColor[2] = ld.diffuse.blue * k;
					}
				}
			}
			cb.sunColor[3] = s.sunShadows ? 1.0f : 0.0f;

			// Nearby point lights, ranked by how strongly they reach the fluid's centre.
			if (ssn && s.maxLights > 0) {
				const RE::NiPoint3 centre = ToView(f, { f.focus[0] - f.pos[0], f.focus[1] - f.pos[1], f.focus[2] - f.pos[2] });

				struct Candidate
				{
					float        score;
					RE::NiPoint3 pos;
					float        radius;
					RE::NiColor  color;
				};
				std::vector<Candidate> found;
				for (auto& bsl : ssn->GetRuntimeData().activeLights) {
					if (!bsl || bsl.get() == sun || !bsl->light) continue;
					auto* nl = bsl->light.get();
					if (netimmerse_cast<RE::NiDirectionalLight*>(nl)) continue;
					const auto& ld = nl->GetLightRuntimeData();
					const float radius = ld.radius.x;
					if (radius <= 1.0f || ld.fade <= 0.0f) continue;
					const RE::NiPoint3 rel{ nl->world.translate.x - f.pos[0], nl->world.translate.y - f.pos[1], nl->world.translate.z - f.pos[2] };
					const RE::NiPoint3 vpos = ToView(f, rel);
					const float        d = vpos.GetDistance(centre);
					if (d >= radius) continue;
					const float q = 1.0f - (d * d) / (radius * radius);
					const float lum = (ld.diffuse.red + ld.diffuse.green + ld.diffuse.blue) * ld.fade;
					found.push_back({ q * q * lum, vpos, radius, ld.diffuse * (ld.fade * s.lightIntensity) });
				}
				std::sort(found.begin(), found.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
				count = std::min<int>({ static_cast<int>(found.size()), s.maxLights, kMaxLights });
				for (int i = 0; i < count; ++i) {
					cb.lightPos[i][0] = found[i].pos.x;
					cb.lightPos[i][1] = found[i].pos.y;
					cb.lightPos[i][2] = found[i].pos.z;
					cb.lightPos[i][3] = found[i].radius;
					cb.lightColor[i][0] = found[i].color.red;
					cb.lightColor[i][1] = found[i].color.green;
					cb.lightColor[i][2] = found[i].color.blue;
				}
			}
			cb.lighting[0] = static_cast<float>(count);

			std::scoped_lock l(g_statusLock);
			g_statusText = fmt::format("Lighting: game ({}, {} nearby light{}, {})", hasSun ? "sun found" : "no sun",
				count, count == 1 ? "" : "s", state.interior ? "interior" : "exterior");
		}

		bool g_frameGpu{ false };

		bool UploadSplats()
		{
			if (g_frameGpu) {
				g_activeSrv = GpuSim::SplatSRV();
				g_activeCount = GpuSim::SplatCount();
				return g_activeSrv && g_activeCount > 0 && GpuSim::HasParticles();
			}
			const UINT count = static_cast<UINT>(g_points.size());
			g_activeSrv = g_splatSrv;
			g_activeCount = count;
			if (count == 0) return false;
			if (count > g_splatCapacity) {
				SafeRelease(g_splatSrv);
				SafeRelease(g_splatBuf);
				g_splatCapacity = std::max<UINT>(count, 2048);
				D3D11_BUFFER_DESC bd{};
				bd.ByteWidth = g_splatCapacity * sizeof(Simulation::DrawPoint);
				bd.Usage = D3D11_USAGE_DYNAMIC;
				bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
				bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
				bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
				bd.StructureByteStride = sizeof(Simulation::DrawPoint);
				D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
				sv.Format = DXGI_FORMAT_UNKNOWN;
				sv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
				sv.Buffer.NumElements = g_splatCapacity;
				if (FAILED(g_device->CreateBuffer(&bd, nullptr, &g_splatBuf)) ||
					FAILED(g_device->CreateShaderResourceView(g_splatBuf, &sv, &g_splatSrv))) {
					SafeRelease(g_splatBuf);
					g_splatCapacity = 0;
					return false;
				}
			}
			D3D11_MAPPED_SUBRESOURCE map{};
			if (FAILED(g_ctx->Map(g_splatBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) return false;
			std::memcpy(map.pData, g_points.data(), count * sizeof(Simulation::DrawPoint));
			g_ctx->Unmap(g_splatBuf, 0);
			g_activeSrv = g_splatSrv;
			return true;
		}

		bool UploadLines(float w, float h)
		{
			g_lineVerts.clear();
			for (const auto& l : g_lines) {
				const float x0 = l.x0 * 2 - 1, y0 = l.y0 * 2 - 1, x1 = l.x1 * 2 - 1, y1 = l.y1 * 2 - 1;
				float       nx = -(y1 - y0) * h, ny = (x1 - x0) * w;
				const float len = std::sqrt(nx * nx + ny * ny);
				if (len < 1e-4f) continue;
				nx = nx / len * (1.5f / w);
				ny = ny / len * (1.5f / h);
				constexpr std::uint32_t col = 0x90FFC800u;
				const LineVertex a{ x0 - nx, y0 - ny, col }, b{ x0 + nx, y0 + ny, col }, c{ x1 - nx, y1 - ny, col }, d{ x1 + nx, y1 + ny, col };
				g_lineVerts.insert(g_lineVerts.end(), { a, b, c, b, d, c });
			}
			if (g_lineVerts.empty()) return false;
			const UINT count = static_cast<UINT>(g_lineVerts.size());
			if (count > g_lineCapacity) {
				SafeRelease(g_lineVb);
				g_lineCapacity = std::max<UINT>(count, 1024);
				D3D11_BUFFER_DESC bd{};
				bd.ByteWidth = g_lineCapacity * sizeof(LineVertex);
				bd.Usage = D3D11_USAGE_DYNAMIC;
				bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
				bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
				if (FAILED(g_device->CreateBuffer(&bd, nullptr, &g_lineVb))) {
					g_lineCapacity = 0;
					return false;
				}
			}
			D3D11_MAPPED_SUBRESOURCE map{};
			if (FAILED(g_ctx->Map(g_lineVb, 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) return false;
			std::memcpy(map.pData, g_lineVerts.data(), count * sizeof(LineVertex));
			g_ctx->Unmap(g_lineVb, 0);
			return true;
		}

		void UpdateCB(const FrameCB& cb)
		{
			D3D11_MAPPED_SUBRESOURCE map{};
			if (SUCCEEDED(g_ctx->Map(g_cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) {
				std::memcpy(map.pData, &cb, sizeof(cb));
				g_ctx->Unmap(g_cb, 0);
			}
		}

		// Saves and restores the pipeline state we touch, so nothing leaks into the game's own
		// rendering (we run mid-frame) or into whatever draws after us.
		struct StateBackup
		{
			ID3D11RenderTargetView*   rtv[2]{};
			ID3D11DepthStencilView*   dsv{ nullptr };
			ID3D11BlendState*         blend{ nullptr };
			FLOAT                     blendFactor[4]{};
			UINT                      sampleMask{ 0 };
			ID3D11RasterizerState*    raster{ nullptr };
			ID3D11DepthStencilState*  depth{ nullptr };
			UINT                      stencilRef{ 0 };
			ID3D11VertexShader*       vs{ nullptr };
			ID3D11PixelShader*        ps{ nullptr };
			ID3D11GeometryShader*     gs{ nullptr };
			ID3D11HullShader*         hs{ nullptr };
			ID3D11DomainShader*       ds{ nullptr };
			ID3D11InputLayout*        layout{ nullptr };
			D3D11_PRIMITIVE_TOPOLOGY  topo{};
			ID3D11Buffer*             vb{ nullptr };
			UINT                      stride{ 0 }, offset{ 0 };
			ID3D11Buffer*             vsCB{ nullptr };
			ID3D11Buffer*             psCB{ nullptr };
			ID3D11ShaderResourceView* vsSrv{ nullptr };
			ID3D11ShaderResourceView* psSrvs[kPSSlots]{};
			ID3D11SamplerState*       samplers[2]{};
			UINT                      numVp{ D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE };
			D3D11_VIEWPORT            vp[D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE]{};

			void Save(ID3D11DeviceContext* c)
			{
				c->OMGetRenderTargets(2, rtv, &dsv);
				c->OMGetBlendState(&blend, blendFactor, &sampleMask);
				c->RSGetState(&raster);
				c->OMGetDepthStencilState(&depth, &stencilRef);
				c->VSGetShader(&vs, nullptr, nullptr);
				c->PSGetShader(&ps, nullptr, nullptr);
				c->GSGetShader(&gs, nullptr, nullptr);
				c->HSGetShader(&hs, nullptr, nullptr);
				c->DSGetShader(&ds, nullptr, nullptr);
				c->IAGetInputLayout(&layout);
				c->IAGetPrimitiveTopology(&topo);
				c->IAGetVertexBuffers(0, 1, &vb, &stride, &offset);
				c->VSGetConstantBuffers(0, 1, &vsCB);
				c->PSGetConstantBuffers(0, 1, &psCB);
				c->VSGetShaderResources(kSplatSlot, 1, &vsSrv);
				c->PSGetShaderResources(0, kPSSlots, psSrvs);
				c->PSGetSamplers(0, 2, samplers);
				c->RSGetViewports(&numVp, vp);
			}

			void Restore(ID3D11DeviceContext* c)
			{
				c->OMSetRenderTargets(2, rtv, dsv);
				c->OMSetBlendState(blend, blendFactor, sampleMask);
				c->RSSetState(raster);
				c->OMSetDepthStencilState(depth, stencilRef);
				c->VSSetShader(vs, nullptr, 0);
				c->PSSetShader(ps, nullptr, 0);
				c->GSSetShader(gs, nullptr, 0);
				c->HSSetShader(hs, nullptr, 0);
				c->DSSetShader(ds, nullptr, 0);
				c->IASetInputLayout(layout);
				c->IASetPrimitiveTopology(topo);
				c->IASetVertexBuffers(0, 1, &vb, &stride, &offset);
				c->VSSetConstantBuffers(0, 1, &vsCB);
				c->PSSetConstantBuffers(0, 1, &psCB);
				c->VSSetShaderResources(kSplatSlot, 1, &vsSrv);
				c->PSSetShaderResources(0, kPSSlots, psSrvs);
				c->PSSetSamplers(0, 2, samplers);
				c->RSSetViewports(numVp, vp);
				for (auto*& r : rtv) SafeRelease(r);
				SafeRelease(dsv);
				SafeRelease(blend);
				SafeRelease(raster);
				SafeRelease(depth);
				SafeRelease(vs);
				SafeRelease(ps);
				SafeRelease(gs);
				SafeRelease(hs);
				SafeRelease(ds);
				SafeRelease(layout);
				SafeRelease(vb);
				SafeRelease(vsCB);
				SafeRelease(psCB);
				SafeRelease(vsSrv);
				for (auto*& s : psSrvs) SafeRelease(s);
				for (auto*& s : samplers) SafeRelease(s);
			}
		};

		void UnbindSRVs()
		{
			ID3D11ShaderResourceView* none[kPSSlots]{};
			g_ctx->PSSetShaderResources(0, kPSSlots, none);
			g_ctx->VSSetShaderResources(kSplatSlot, 1, none);
		}

		void Fullscreen()
		{
			g_ctx->IASetInputLayout(nullptr);
			g_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
			g_ctx->VSSetShader(g_vsFull, nullptr, 0);
			g_ctx->Draw(3, 0);
		}

		void BindSplats(ID3D11ShaderResourceView* sceneDepth)
		{
			g_ctx->IASetInputLayout(nullptr);
			g_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
			g_ctx->VSSetShader(g_vsSplat, nullptr, 0);
			g_ctx->VSSetShaderResources(kSplatSlot, 1, &g_activeSrv);
			g_ctx->PSSetShaderResources(kSplatSlot, 1, &g_activeSrv);
			g_ctx->PSSetShaderResources(0, 1, &sceneDepth);
		}

		// per-draw extras set by the stage that draws
		struct DrawExtras
		{
			float resX{ 1.0f }, resY{ 1.0f };
			bool  jittered{ false };
		};
		DrawExtras g_extras;
		float      g_prevJitter[2]{};
		float      g_prevVP[16]{};
		bool       g_hasPrevVP{ false };
		float      g_prevRes[2]{ 1.0f, 1.0f };

		FrameCB MakeCB(const Settings::Data& s, const Projection& proj, const Simulation::FrameInfo& frame, float w, float h, bool sceneDepth, bool hdr)
		{
			FrameCB cb{};
			cb.jitter[3] = g_extras.jittered ? 1.0f : 0.0f;
			cb.res[0] = g_extras.resX;
			cb.res[1] = g_extras.resY;
			cb.res[2] = g_prevJitter[0];
			cb.res[3] = g_prevJitter[1];
			{
				auto put3 = [](float* dst, const float* src) { dst[0] = src[0], dst[1] = src[1], dst[2] = src[2], dst[3] = 0.0f; };
				put3(cb.camPos, frame.pos);
				put3(cb.camRight, frame.right);
				put3(cb.camUp, frame.up);
				put3(cb.camFwd, frame.fwd);
				float cur[16];
				if (g_cam.valid) {
					std::memcpy(cur, &g_cam.view.viewProjMatrixUnjittered, sizeof(cur));
				} else {
					std::memset(cur, 0, sizeof(cur));
				}
				std::memcpy(cb.curVP, cur, sizeof(cur));
				std::memcpy(cb.prevVP, g_hasPrevVP ? g_prevVP : cur, sizeof(cur));
				if (g_cam.valid) {
					// the game keeps last frame's un-jittered matrix; prefer it when present
					float prev[16];
					std::memcpy(prev, &g_cam.view.previousViewProjMatrixUnjittered, sizeof(prev));
					bool any = false;
					for (float f : prev) any = any || f != 0.0f;
					if (any) std::memcpy(cb.prevVP, prev, sizeof(prev));
				}
			}
			GatherLighting(s, frame, cb);
			cb.screen[0] = w;
			cb.screen[1] = h;
			cb.screen[2] = 1.0f / w;
			cb.screen[3] = 1.0f / h;
			cb.proj[0] = proj.a;
			cb.proj[1] = proj.b;
			cb.proj[2] = 100000.0f;  // normalizes fluid depth into the D32 buffer
			cb.tan[0] = proj.tanX;
			cb.tan[1] = proj.tanY;
			cb.params[0] = sceneDepth ? 1.0f : 0.0f;
			cb.params[1] = s.depthBias;
			cb.params[2] = s.thicknessScale;
			cb.params[3] = s.refraction;
			cb.params2[0] = s.specular;
			cb.params2[1] = s.gloss;
			cb.params2[2] = s.smoothing * h * 0.5f / proj.tanY;  // blur radius in px = this / depth
			cb.params2[3] = std::max(s.depthThreshold, 0.01f);
			cb.misc[2] = g_hasBackground ? 1.0f : 0.0f;
			cb.misc[3] = hdr ? 1.0f : 0.0f;
			cb.jitter[0] = proj.jitterU;
			cb.jitter[1] = proj.jitterV;
			cb.jitter[2] = std::max(s.filmDepthSlack, 0.0f);
			cb.smooth[0] = std::max(s.thicknessSmoothing, 0.0f);
			cb.smooth[1] = std::max(s.minParticlePixels, 0.1f);
			// Thickness at which fluid counts as fully covering a pixel: about one drawn particle radius.
			const float drawnRadius = (s.simBackend == 1 ? s.gpuParticleRadius : (s.profiles.empty() ? 0.6f : s.profiles[0].particleRadius)) * s.renderRadiusScale;
			cb.smooth[2] = std::max(drawnRadius * 0.75f, 0.05f);
			cb.smooth[3] = std::max(s.edgeSoftness, 0.0f);
			cb.misc[1] = static_cast<float>(std::clamp(s.normalRadius, 0, 3));
			return cb;
		}

		void SetCommonState(float w, float h)
		{
			const D3D11_VIEWPORT vp{ 0, 0, w, h, 0, 1 };
			ID3D11SamplerState*  samplers[2]{ g_sampPoint, g_sampLinear };
			g_ctx->RSSetState(g_raster);
			g_ctx->RSSetViewports(1, &vp);
			g_ctx->GSSetShader(nullptr, nullptr, 0);
			g_ctx->HSSetShader(nullptr, nullptr, 0);
			g_ctx->DSSetShader(nullptr, nullptr, 0);
			g_ctx->VSSetConstantBuffers(0, 1, &g_cb);
			g_ctx->PSSetConstantBuffers(0, 1, &g_cb);
			g_ctx->PSSetSamplers(0, 2, samplers);
		}

		// Full screen-space fluid pipeline into a_rtv. a_colorTex is the texture behind a_rtv
		// (copied for refraction); a_hdr marks a linear HDR target (before tonemapping).
		void DrawFluid(const Settings::Data& s, const Projection& proj, const Simulation::FrameInfo& frame, ID3D11RenderTargetView* a_rtv, ID3D11Texture2D* a_colorTex, bool a_hdr,
			ID3D11RenderTargetView* a_motionVectors = nullptr)
		{
			D3D11_TEXTURE2D_DESC cd{};
			a_colorTex->GetDesc(&cd);
			if (!EnsureTargets(cd) || !UploadSplats()) return;
			if (g_hasBackground) g_ctx->CopyResource(g_background.tex, a_colorTex);

			// with dynamic resolution (DLSS/FSR) the frame fills only the top-left of the targets
			const float w = std::floor(static_cast<float>(cd.Width) * g_extras.resX + 0.5f);
			const float h = std::floor(static_cast<float>(cd.Height) * g_extras.resY + 0.5f);
			if (g_prevRes[0] != g_extras.resX || g_prevRes[1] != g_extras.resY) g_histValid = false;
			g_prevRes[0] = g_extras.resX;
			g_prevRes[1] = g_extras.resY;
			auto*       sceneDepth = s.sceneOcclusion ? SceneDepthSRV() : nullptr;
			FrameCB     cb = MakeCB(s, proj, frame, w, h, sceneDepth != nullptr, a_hdr);
			UpdateCB(cb);

			D3DState::Scope scope(g_ctx);
			StateBackup     backup;
			if (!scope.Active()) backup.Save(g_ctx);
			SetCommonState(w, h);
			UnbindSRVs();

			const FLOAT factor[4]{};
			const FLOAT zero[4]{};
			const UINT  splatVerts = g_activeCount * 6;

			// 1. Nearest ellipsoid depth.
			g_ctx->ClearRenderTargetView(g_depthA.rtv, zero);
			g_ctx->ClearRenderTargetView(g_thick.rtv, zero);
			g_ctx->ClearRenderTargetView(g_milk.rtv, zero);
			g_ctx->ClearDepthStencilView(g_zDsv, D3D11_CLEAR_DEPTH, 1.0f, 0);
			g_ctx->OMSetRenderTargets(1, &g_depthA.rtv, g_zDsv);
			g_ctx->OMSetBlendState(g_blendNone, factor, 0xFFFFFFFF);
			g_ctx->OMSetDepthStencilState(g_depthLess, 0);
			BindSplats(sceneDepth);
			g_ctx->PSSetShader(g_psDepth, nullptr, 0);
			g_ctx->Draw(splatVerts, 0);

			// 2. Thickness, colour and milkiness, additive (MRT).
			ID3D11RenderTargetView* mrt[2]{ g_thick.rtv, g_milk.rtv };
			g_ctx->OMSetRenderTargets(2, mrt, nullptr);
			g_ctx->OMSetBlendState(g_blendAdd, factor, 0xFFFFFFFF);
			g_ctx->OMSetDepthStencilState(g_depthOff, 0);
			g_ctx->PSSetShader(g_psThick, nullptr, 0);
			g_ctx->Draw(splatVerts, 0);

			// 3. Depth smoothing: a-trous passes with steps 1, 2, 4, 8, 16 px, repeated
			//    smoothIterations times, ping-ponging between the two depth targets.
			constexpr int kAtrousLevels = 5;
			g_ctx->OMSetBlendState(g_blendNone, factor, 0xFFFFFFFF);
			Target* depthSrc = &g_depthA;
			Target* depthDst = &g_depthB;
			if (s.smoothing > 0.0f) {
				g_ctx->PSSetShader(g_psAtrousDepth, nullptr, 0);
				for (int it = 0; it < std::max(1, s.smoothIterations); ++it) {
					for (int level = 0; level < kAtrousLevels; ++level) {
						cb.misc[0] = static_cast<float>(1 << level);
						UpdateCB(cb);
						UnbindSRVs();
						g_ctx->OMSetRenderTargets(1, &depthDst->rtv, nullptr);
						g_ctx->PSSetShaderResources(1, 1, &depthSrc->srv);
						Fullscreen();
						std::swap(depthSrc, depthDst);
					}
				}
			}
			ID3D11ShaderResourceView* smoothDepth = depthSrc->srv;

			// 3b. Thickness + milkiness, the same a-trous scheme guided by the smoothed depth.
			Target* thickSrc = &g_thick;
			Target* thickDst = &g_thickB;
			Target* milkSrc = &g_milk;
			Target* milkDst = &g_milkB;
			if (s.thicknessSmoothing > 0.0f) {
				g_ctx->PSSetShader(g_psAtrousThick, nullptr, 0);
				for (int level = 0; level < kAtrousLevels; ++level) {
					cb.misc[0] = static_cast<float>(1 << level);
					UpdateCB(cb);
					UnbindSRVs();
					ID3D11RenderTargetView* outs[2]{ thickDst->rtv, milkDst->rtv };
					g_ctx->OMSetRenderTargets(2, outs, nullptr);
					ID3D11ShaderResourceView* ins[4]{ smoothDepth, thickSrc->srv, nullptr, milkSrc->srv };
					g_ctx->PSSetShaderResources(1, 4, ins);  // t1 depth, t2 thick, t4 milk
					Fullscreen();
					std::swap(thickSrc, thickDst);
					std::swap(milkSrc, milkDst);
				}
			}

			// 3c. Temporal accumulation against last frame's resolved surface.
			ID3D11ShaderResourceView* finalDepth = smoothDepth;
			ID3D11ShaderResourceView* finalThick = thickSrc->srv;
			ID3D11ShaderResourceView* finalMilk = milkSrc->srv;
			if (s.temporalBlend > 0.0f && g_psTemporal) {
				const int  read = g_histRead, write = g_histRead ^ 1;
				const bool consecutive = g_lastFluidFrame + 1 == g_frameIndex;
				auto       put = [](float* dst, const float* src) { dst[0] = src[0], dst[1] = src[1], dst[2] = src[2], dst[3] = 0.0f; };
				put(cb.prevPos, g_prevCamera.pos);
				put(cb.prevRight, g_prevCamera.right);
				put(cb.prevUp, g_prevCamera.up);
				put(cb.prevFwd, g_prevCamera.fwd);
				cb.temporal[0] = std::clamp(s.temporalBlend, 0.0f, 0.95f);
				cb.temporal[1] = g_histValid && consecutive ? 1.0f : 0.0f;
				cb.temporal[2] = std::max(s.depthThreshold, 1.0f);
				cb.temporal[3] = 0.6f;
				UpdateCB(cb);
				UnbindSRVs();
				ID3D11RenderTargetView* outs[3]{ g_histDepth[write].rtv, g_histThick[write].rtv, g_histMilk[write].rtv };
				g_ctx->OMSetRenderTargets(3, outs, nullptr);
				ID3D11ShaderResourceView* ins[8]{ smoothDepth, thickSrc->srv, nullptr, milkSrc->srv, nullptr,
					g_histDepth[read].srv, g_histThick[read].srv, g_histMilk[read].srv };
				g_ctx->PSSetShaderResources(1, 8, ins);  // t1 depth, t2 thick, t4 milk, t6-t8 history
				g_ctx->PSSetShader(g_psTemporal, nullptr, 0);
				Fullscreen();
				finalDepth = g_histDepth[write].srv;
				finalThick = g_histThick[write].srv;
				finalMilk = g_histMilk[write].srv;
				g_histRead = write;
				g_histValid = true;
			} else {
				g_histValid = false;
			}
			g_lastFluidFrame = g_frameIndex;
			g_prevCamera = frame;

			// 4. Composite into the destination (before anti-aliasing: plus the motion vectors).
			UnbindSRVs();
			if (a_motionVectors && g_blendAlphaMV) {
				ID3D11RenderTargetView* outs[2]{ a_rtv, a_motionVectors };
				g_ctx->OMSetRenderTargets(2, outs, nullptr);
				g_ctx->OMSetBlendState(g_blendAlphaMV, factor, 0xFFFFFFFF);
			} else {
				g_ctx->OMSetRenderTargets(1, &a_rtv, nullptr);
				g_ctx->OMSetBlendState(g_blendAlpha, factor, 0xFFFFFFFF);
			}
			ID3D11ShaderResourceView* srvs[5]{ sceneDepth, finalDepth, finalThick, g_hasBackground ? g_background.srv : nullptr, finalMilk };
			g_ctx->PSSetShaderResources(0, 5, srvs);
			g_ctx->PSSetShader(g_psComposite, nullptr, 0);
			Fullscreen();

			UnbindSRVs();
			if (!scope.Active()) backup.Restore(g_ctx);
			g_prevJitter[0] = g_extras.jittered ? proj.jitterU : 0.0f;
			g_prevJitter[1] = g_extras.jittered ? proj.jitterV : 0.0f;
			if (g_cam.valid) {
				std::memcpy(g_prevVP, &g_cam.view.viewProjMatrixUnjittered, sizeof(g_prevVP));
				g_hasPrevVP = true;
			}
		}

		// Debug layers straight onto the back buffer: shaded splats (debug mode) and collider lines.
		void DrawOverlay(const Settings::Data& s, const Projection& proj, const Simulation::FrameInfo& frame, ID3D11RenderTargetView* a_rtv, float w, float h, bool a_splats)
		{
			const bool splats = a_splats && UploadSplats();
			const bool lines = UploadLines(w, h);
			if (!splats && !lines) return;

			auto*         sceneDepth = s.sceneOcclusion ? SceneDepthSRV() : nullptr;
			const FrameCB cb = MakeCB(s, proj, frame, w, h, sceneDepth != nullptr, false);
			UpdateCB(cb);

			D3DState::Scope scope(g_ctx);
			StateBackup     backup;
			if (!scope.Active()) backup.Save(g_ctx);
			SetCommonState(w, h);
			UnbindSRVs();
			const FLOAT factor[4]{};
			g_ctx->OMSetRenderTargets(1, &a_rtv, nullptr);
			g_ctx->OMSetBlendState(g_blendAlpha, factor, 0xFFFFFFFF);
			g_ctx->OMSetDepthStencilState(g_depthOff, 0);

			if (splats) {
				BindSplats(sceneDepth);
				g_ctx->PSSetShader(g_psSplatShade, nullptr, 0);
				g_ctx->Draw(g_activeCount * 6, 0);
			}
			if (lines) {
				const UINT stride = sizeof(LineVertex), offset = 0;
				g_ctx->IASetInputLayout(g_lineLayout);
				g_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
				g_ctx->IASetVertexBuffers(0, 1, &g_lineVb, &stride, &offset);
				g_ctx->VSSetShader(g_vsLine, nullptr, 0);
				g_ctx->PSSetShader(g_psLine, nullptr, 0);
				g_ctx->Draw(static_cast<UINT>(g_lineVerts.size()), 0);
			}

			UnbindSRVs();
			if (!scope.Active()) backup.Restore(g_ctx);
		}

		Settings::Data CopySettings()
		{
			std::scoped_lock l(Settings::Lock());
			return Settings::Get();
		}

		// Nearest-depth filter of the scene depth (two separable passes into R32F), so dithered
		// actors near the camera read as solid. Returns false if it couldn't be built.
		bool PrepareStableDepth(int a_radius, UINT a_width, UINT a_height, bool a_reversed, float a_resX = 1.0f, float a_resY = 1.0f)
		{
			auto* raw = RawSceneDepthSRV();
			if (a_radius <= 0 || !raw) return false;
			if (a_width != g_minWidth || a_height != g_minHeight) {
				g_minA.Release();
				g_minB.Release();
				g_minWidth = g_minHeight = 0;
				if (!MakeTarget(g_minA, a_width, a_height, DXGI_FORMAT_R32_FLOAT, true) ||
					!MakeTarget(g_minB, a_width, a_height, DXGI_FORMAT_R32_FLOAT, true)) {
					g_minA.Release();
					g_minB.Release();
					logs::error("Renderer: failed to create stabilised depth targets");
					return false;
				}
				g_minWidth = a_width;
				g_minHeight = a_height;
			}

			const float w = std::floor(static_cast<float>(a_width) * a_resX + 0.5f);
			const float h = std::floor(static_cast<float>(a_height) * a_resY + 0.5f);
			D3DState::Scope scope(g_ctx);
			StateBackup     backup;
			if (!scope.Active()) backup.Save(g_ctx);
			SetCommonState(w, h);
			UnbindSRVs();
			const FLOAT factor[4]{};
			g_ctx->OMSetBlendState(g_blendNone, factor, 0xFFFFFFFF);
			g_ctx->OMSetDepthStencilState(g_depthOff, 0);
			g_ctx->PSSetShader(g_psMinDepth, nullptr, 0);

			for (int pass = 0; pass < 2; ++pass) {
				FrameCB cb{};
				cb.screen[0] = w;
				cb.screen[1] = h;
				cb.screen[2] = 1.0f / w;
				cb.screen[3] = 1.0f / h;
				cb.misc[0] = pass == 0 ? 1.0f : 0.0f;
				cb.misc[1] = pass == 0 ? 0.0f : 1.0f;
				cb.misc[2] = static_cast<float>(a_radius);
				cb.misc[3] = a_reversed ? 1.0f : 0.0f;
				UpdateCB(cb);
				UnbindSRVs();
				ID3D11ShaderResourceView* src = pass == 0 ? raw : g_minA.srv;
				Target&                   dst = pass == 0 ? g_minA : g_minB;
				g_ctx->OMSetRenderTargets(1, &dst.rtv, nullptr);
				g_ctx->PSSetShaderResources(0, 1, &src);
				Fullscreen();
			}

			UnbindSRVs();
			if (!scope.Active()) backup.Restore(g_ctx);
			g_stableDepth = g_minB.srv;
			return true;
		}

		void TickOnce()
		{
			if (g_tickedThisFrame) return;
			g_tickedThisFrame = true;
			g_stableDepth = nullptr;
			const auto s = CopySettings();
			g_cam = ReadCachedCamera();
			if (g_cam.valid) {
				const auto& v = g_cam.view;
				const float pos[3]{ g_cam.eye.x, g_cam.eye.y, g_cam.eye.z };
				const float right[3]{ v.viewRight.x, v.viewRight.y, v.viewRight.z };
				const float up[3]{ v.viewUp.x, v.viewUp.y, v.viewUp.z };
				const float fwd[3]{ v.viewForward.x, v.viewForward.y, v.viewForward.z };
				Simulation::SetRenderCamera(pos, right, up, fwd);
			}
			// before anti-aliasing with DLSS/FSR the scene fills only the top-left of its targets
			float resX = 1.0f, resY = 1.0f;
			if (s.renderStage == 3) {
				auto& rs = RE::BSGraphics::State::GetSingleton()->GetRuntimeData();
				resX = std::clamp(rs.dynamicResolutionWidthRatio, 0.25f, 1.0f);
				resY = std::clamp(rs.dynamicResolutionHeightRatio, 0.25f, 1.0f);
			}
			g_extras.resX = resX;
			g_extras.resY = resY;

			// Scene depth + projection for the GPU simulation's surface collisions.
			GpuSim::SceneDepth sd;
			auto& ds = RE::BSGraphics::Renderer::GetSingleton()->GetDepthStencilData().depthStencils[RE::RENDER_TARGET_DEPTHSTENCIL::kMAIN];
			if (auto* tex = reinterpret_cast<ID3D11Texture2D*>(ds.texture); tex && ds.depthSRV) {
				D3D11_TEXTURE2D_DESC td{};
				tex->GetDesc(&td);
				const auto proj = GameProjection();
				if (proj.valid) {
					// Reversed depth stores near as 1: its projection maps nearer points to larger values.
					const bool reversed = s.depthConvention == 2 || (s.depthConvention == 0 && proj.b > 0.0f);
					if (s.enabled && Simulation::HasActivity()) PrepareStableDepth(s.depthStabilize, td.Width, td.Height, reversed, resX, resY);
					sd.srv = SceneDepthSRV();
					sd.a = proj.a;
					sd.b = proj.b;
					sd.tanX = proj.tanX;
					sd.tanY = proj.tanY;
					sd.width = std::floor(static_cast<float>(td.Width) * resX + 0.5f);
					sd.height = std::floor(static_cast<float>(td.Height) * resY + 0.5f);
					sd.jitterU = proj.jitterU;
					sd.jitterV = proj.jitterV;
				}
			}
			GpuSim::SetSceneDepth(sd);
			auto* ui = RE::UI::GetSingleton();
			if (ui && !ui->GameIsPaused()) {
				Simulation::Tick(RE::GetSecondsSinceLastFrame());
			}
		}

		Simulation::FrameInfo g_frame;

		bool FetchDrawData()
		{
			Simulation::GetDrawData(g_points, g_lines, g_frame);
			g_frameGpu = g_frame.gpu;
			return g_frame.valid;
		}

		bool HasSplats() { return g_frameGpu ? GpuSim::HasParticles() : !g_points.empty(); }

		// Which stage drew the fluid this frame / last frame (for the menu).
		enum class Stage
		{
			kNone,
			kBeforeUI,
			kOverlay,
			kBeforeTonemap,
			kBeforeTAA
		};
		constexpr const char* kStageNames[] = { "nothing", "before UI", "overlay", "before tonemapping", "before anti-aliasing" };

		// The game may render on another thread than the one running the main loop. Every bit of
		// our D3D work (simulation dispatch and drawing) goes through this lock so two of our hooks
		// can never use the immediate context at the same time.
		std::mutex g_gfxLock;

		Stage g_drewThisFrame{ Stage::kNone };
		Stage g_drewLastFrame{ Stage::kNone };
		bool  g_uiHookSeen{ false };
		bool  g_tonemapHookSeen{ false };
		bool  g_tonemapHookInstalled{ false };
		bool  g_uiHookInstalled{ false };
		bool  g_taaHookSeen{ false };
		bool  g_taaHookInstalled{ false };

		void NoteHook(bool& a_seen, const char* a_name)
		{
			if (!a_seen) {
				a_seen = true;
				logs::info("Renderer: {} hook is firing", a_name);
			}
		}

		// Draws the fluid into the finished frame (after tonemapping and all post-processing).
		void DrawToBackBuffer(const Settings::Data& s, Stage a_stage)
		{
			if (!FetchDrawData()) {
				++g_cntNoFrame;
				return;
			}
			if (!HasSplats()) {
				++g_cntNoSplats;
				return;
			}
			const auto       proj = GameProjection();
			ID3D11Texture2D* back = nullptr;
			if (!proj.valid || FAILED(g_swap->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&back))) || !back) return;
			ID3D11RenderTargetView* rtv = nullptr;
			g_device->CreateRenderTargetView(back, nullptr, &rtv);
			if (rtv) {
				DrawFluid(s, proj, g_frame, rtv, back, false);
				++g_cntDrawn;
				g_drewThisFrame = a_stage;
				rtv->Release();
			}
			back->Release();
		}

		// Before UI (default): after all of the game's rendering and post-processing, under the HUD
		// and menus. The only part of the frame we touch is where the fluid is drawn.
		void DrawBeforeUI()
		{
			std::scoped_lock lock(g_gfxLock);
			if (g_drewThisFrame != Stage::kNone || !Ready()) return;
			const auto s = CopySettings();
			if (s.renderStage != 0 || s.renderMode != 1) return;  // another stage is selected
			TickOnce();
			DrawToBackBuffer(s, Stage::kBeforeUI);
		}

		// Present: tick if the UI hook didn't, draw the overlay fallback, then debug layers.
		void DrawAtPresent()
		{
			std::scoped_lock lock(g_gfxLock);
			if (!Ready()) return;
			TickOnce();
			const auto s = CopySettings();
			const bool fluid = s.renderMode == 1;

			// The overlay draws on top of the UI, so it is only a fallback for a selected stage whose
			// hook never fires at all; a frame where that stage simply had nothing to draw (or was
			// skipped) must not fall through to drawing over the HUD and menus.
			const bool stageUnavailable = (s.renderStage == 0 && !g_uiHookSeen) || (s.renderStage == 2 && !g_tonemapHookSeen) ||
			                              (s.renderStage == 3 && !g_taaHookSeen);
			if (fluid && g_drewThisFrame == Stage::kNone && (s.renderStage == 1 || stageUnavailable)) DrawToBackBuffer(s, Stage::kOverlay);

			if (FetchDrawData() && ((!fluid && HasSplats()) || !g_lines.empty() || s.debugDraw)) {
				const auto       proj = GameProjection();
				ID3D11Texture2D* back = nullptr;
				if (proj.valid && SUCCEEDED(g_swap->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&back))) && back) {
					D3D11_TEXTURE2D_DESC bd{};
					back->GetDesc(&bd);
					ID3D11RenderTargetView* rtv = nullptr;
					g_device->CreateRenderTargetView(back, nullptr, &rtv);
					if (rtv) {
						DrawOverlay(s, proj, g_frame, rtv, static_cast<float>(bd.Width), static_cast<float>(bd.Height), !fluid);
						if (s.debugDraw) ProbeDepth(proj, RE::GetSecondsSinceLastFrame());
						rtv->Release();
					}
					back->Release();
				}
			}

			if (g_drewThisFrame != g_drewLastFrame) {
				logs::info("Renderer: fluid now drawn {}", kStageNames[static_cast<int>(g_drewThisFrame)]);
			}
			// Every 10 s while fluid exists: how many frames drew it, and why the others didn't.
			g_drawReportTimer += RE::GetSecondsSinceLastFrame();
			if (g_drawReportTimer >= 10.0f) {
				const int drawn = g_cntDrawn.exchange(0), reused = g_cntProjReused.exchange(0), noProj = g_cntNoProj.exchange(0);
				const int noSplats = g_cntNoSplats.exchange(0), noFrame = g_cntNoFrame.exchange(0);
				if (drawn + reused + noProj + noFrame > 0)
				{
					logs::info("Draws ({:.0f}s): drawn {} | wrong camera in renderer state (used last good) {} | no usable camera {} | no camera frame {} | no particles {} | camera orientation disagreements {}",
						g_drawReportTimer, drawn, reused, noProj, noFrame, noSplats, Simulation::TakeCameraDisagreements());
					float nd = -1.0f;
					if (auto* nc = RE::Main::WorldRootCamera(); nc && g_cam.valid) nd = nc->world.translate.GetDistance(g_cam.eye);
					const auto pj = GameProjection();
					logs::info("Camera: cache {} | view-matrix eye offset {:.3f} u | cache eye vs camera node {:.3f} u | jitter uv {:.5f} {:.5f} | resolution {:.2f} x {:.2f}",
						g_cam.valid ? "ok" : "missing", g_cam.eyeOffset, nd, pj.jitterU, pj.jitterV, g_extras.resX, g_extras.resY);
				}
				g_drawReportTimer = 0.0f;
			}
			g_drewLastFrame = g_drewThisFrame;
			g_drewThisFrame = Stage::kNone;
			++g_frameIndex;
			g_tickedThisFrame = false;
			g_stableDepth = nullptr;
		}

		// Before tonemapping (opt-in): into the HDR scene target handed to the tonemap pass, so the
		// game's (or Community Shaders' / Effects 11's) tonemapping, exposure, bloom and grading
		// all apply to the fluid.
		void DrawBeforeTonemap(std::uint32_t a_input)
		{
			std::scoped_lock lock(g_gfxLock);
			if (g_drewThisFrame != Stage::kNone || !Ready()) return;
			const auto s = CopySettings();
			if (s.renderStage != 2 || s.renderMode != 1) return;
			auto* ui = RE::UI::GetSingleton();
			if (ui && (ui->IsMenuOpen(RE::MainMenu::MENU_NAME) || ui->IsMenuOpen(RE::LoadingMenu::MENU_NAME))) return;
			TickOnce();
			if (!FetchDrawData()) {
				++g_cntNoFrame;
				return;
			}
			if (!HasSplats()) {
				++g_cntNoSplats;
				return;
			}
			if (a_input >= static_cast<std::uint32_t>(RE::RENDER_TARGET::kTOTAL)) return;
			auto& target = RE::BSGraphics::Renderer::GetSingleton()->GetRuntimeData().renderTargets[a_input];
			auto* tex = reinterpret_cast<ID3D11Texture2D*>(target.texture);
			auto* rtv = reinterpret_cast<ID3D11RenderTargetView*>(target.RTV);
			if (!tex || !rtv) return;
			const auto proj = GameProjection();
			if (!proj.valid) return;
			DrawFluid(s, proj, g_frame, rtv, tex, true);
			++g_cntDrawn;
			g_drewThisFrame = Stage::kBeforeTonemap;
		}

		// Before anti-aliasing (default): into the HDR scene target right before the post-processing
		// chain, where vanilla TAA and Community Shaders' DLSS/FSR run. Drawn with the game's camera
		// jitter and with motion vectors, so the anti-aliasing resolves the fluid like the scene.
		void DrawBeforeTAA()
		{
			std::scoped_lock lock(g_gfxLock);
			if (g_drewThisFrame != Stage::kNone || !Ready()) return;
			const auto s = CopySettings();
			if (s.renderStage != 3 || s.renderMode != 1) return;
			auto* ui = RE::UI::GetSingleton();
			if (ui && (ui->IsMenuOpen(RE::MainMenu::MENU_NAME) || ui->IsMenuOpen(RE::LoadingMenu::MENU_NAME))) return;
			TickOnce();
			if (!FetchDrawData()) {
				++g_cntNoFrame;
				return;
			}
			if (!HasSplats()) {
				++g_cntNoSplats;
				return;
			}
			auto& rt = RE::BSGraphics::Renderer::GetSingleton()->GetRuntimeData().renderTargets;
			auto& main = rt[RE::RENDER_TARGET::kMAIN];
			auto* tex = reinterpret_cast<ID3D11Texture2D*>(main.texture);
			auto* rtv = reinterpret_cast<ID3D11RenderTargetView*>(main.RTV);
			auto* mv = reinterpret_cast<ID3D11RenderTargetView*>(rt[RE::RENDER_TARGET::kMOTION_VECTOR].RTV);
			if (!tex || !rtv) return;
			const auto proj = GameProjection();
			if (!proj.valid) return;
			g_extras.jittered = true;
			DrawFluid(s, proj, g_frame, rtv, tex, true, mv);
			g_extras.jittered = false;
			++g_cntDrawn;
			g_drewThisFrame = Stage::kBeforeTAA;
		}

		// The call into the post-processing chain (Main_PostProcessing; AE 107148 + 0x1E7).
		// Community Shaders hooks this same call at kPostPostLoad; we install at kDataLoaded, so
		// we wrap its thunk and run first.
		struct PostProcessing
		{
			static void thunk(void* a_this, std::uint32_t a3, std::uint32_t a_target, void* a4, bool a5)
			{
				NoteHook(g_taaHookSeen, "post-processing (before anti-aliasing)");
				DrawBeforeTAA();
				func(a_this, a3, a_target, a4, a5);
			}
			static inline REL::Relocation<decltype(thunk)> func;
		};

		// ImageSpaceManager's call into the HDR tonemap pass (AE 105674 + 0x178). Bottled Shaders /
		// Community Shaders hook this same call to run Effects 11 instead of the vanilla tonemapper;
		// write_call chains, so ours runs first and both paths receive the fluid.
		struct TonemapCall
		{
			static void thunk(void* a_manager, void* a_effect, std::uint32_t a_input, std::uint32_t a_output, void* a_param)
			{
				NoteHook(g_tonemapHookSeen, "tonemap call (before tonemapping)");
				DrawBeforeTonemap(a_input);
				func(a_manager, a_effect, a_input, a_output, a_param);
			}
			static inline REL::Relocation<decltype(thunk)> func;
		};

		// The game's UI render call (the same call SKSE Menu Framework hooks; write_call chains
		// with it whichever installs first).
		struct RenderUI
		{
			static std::int64_t thunk(std::int64_t a1)
			{
				NoteHook(g_uiHookSeen, "UI (before UI)");
				DrawBeforeUI();
				return func(a1);
			}
			static inline REL::Relocation<decltype(thunk)> func;
		};

		struct Present
		{
			static void thunk(std::uint32_t a_timer)
			{
				DrawAtPresent();
				func(a_timer);
			}
			static inline REL::Relocation<decltype(thunk)> func;
		};
	}

	const char* ActiveStage()
	{
		switch (g_drewLastFrame) {
		case Stage::kBeforeTonemap:
			return "before tonemapping";
		case Stage::kBeforeTAA:
			return "before anti-aliasing";
		case Stage::kBeforeUI:
			return g_tonemapHookSeen || !g_tonemapHookInstalled ? "before UI" : "before UI (tonemap pass not reached)";
		case Stage::kOverlay:
			return g_uiHookInstalled ? "overlay" : "overlay (UI hook unavailable)";
		default:
			return "idle (no fluid)";
		}
	}

	const char* LightingStatus()
	{
		static std::string copy;
		std::scoped_lock   l(g_statusLock);
		copy = g_statusText;
		return copy.c_str();
	}

	void Install()
	{
		SKSE::AllocTrampoline(128);
		REL::Relocation<std::uintptr_t> target{ REL::ID(77246), 0x9 };  // BSGraphics present -> DXGI Present call
		Present::func = SKSE::GetTrampoline().write_call<5>(target.address(), Present::thunk);

		// UI render call inside the main loop (1.6.1170: 36555 + 0x371). Only patch it if the
		// bytes there really are a near call, so a different game build can't be corrupted.
		REL::Relocation<std::uintptr_t> ui{ REL::ID(36555), 0x371 };
		if (*reinterpret_cast<const std::uint8_t*>(ui.address()) == 0xE8) {
			RenderUI::func = SKSE::GetTrampoline().write_call<5>(ui.address(), RenderUI::thunk);
			g_uiHookInstalled = true;
		} else {
			logs::warn("Renderer: UI call site not found, drawing as an overlay instead");
		}
		// Tonemap call, for the opt-in before-tonemapping stage. Same safety check.
		REL::Relocation<std::uintptr_t> tonemap{ REL::ID(105674), 0x178 };
		if (*reinterpret_cast<const std::uint8_t*>(tonemap.address()) == 0xE8) {
			TonemapCall::func = SKSE::GetTrampoline().write_call<5>(tonemap.address(), TonemapCall::thunk);
			g_tonemapHookInstalled = true;
		} else {
			logs::warn("Renderer: tonemap call site not found, before-tonemapping stage unavailable");
		}
		// Post-processing call, for the default before-anti-aliasing stage. Same safety check.
		REL::Relocation<std::uintptr_t> post{ REL::ID(107148), 0x1E7 };
		if (*reinterpret_cast<const std::uint8_t*>(post.address()) == 0xE8) {
			PostProcessing::func = SKSE::GetTrampoline().write_call<5>(post.address(), PostProcessing::thunk);
			g_taaHookInstalled = true;
		} else {
			logs::warn("Renderer: post-processing call site not found, before-anti-aliasing stage unavailable");
		}
		logs::info("Renderer: present{}{}{} hooks installed", g_uiHookInstalled ? ", UI" : "", g_tonemapHookInstalled ? ", tonemap" : "",
			g_taaHookInstalled ? ", post-processing" : "");
	}
}
