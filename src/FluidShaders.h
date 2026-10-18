#pragma once

// HLSL for the fluid renderer, compiled at startup with D3DCompile.
//
// Particles arrive as camera-space ellipsoids (see Simulation::DrawPoint). Each one is drawn
// as a screen quad and ray-traced exactly in the pixel shader.
//
// Passes (see Renderer.cpp):
//   VSSplat + PSDepth       nearest ellipsoid surface per pixel, linear depth into R32F
//   VSSplat + PSThick       additive thickness (a), thickness-weighted colour (rgb) and milkiness
//   VSFull  + PSAtrous*     edge-aware a-trous smoothing of fluid depth, then thickness
//   VSFull  + PSComposite   normals from smoothed depth, scattering, refraction, reflection
//   VSSplat + PSSplatShade  debug mode: individually shaded ellipsoids
//   VSLine  + PSLine        debug collider lines
namespace FluidShaders
{
	inline constexpr const char* kSource = R"(
cbuffer Frame : register(b0)
{
	float4 gScreen;   // width, height, 1/width, 1/height
	float4 gProj;     // a, b (view depth = b / (ndcDepth - a)), fluid depth normalizer, unused
	float4 gTan;      // tan half-fov x, y, unused, unused
	float4 gParams;   // occlusion on, depth slack, absorption, refraction
	float4 gParams2;  // specular, gloss, blur radius scale (px * depth), edge-preserve depth
	float4 gMisc;     // blur texel step x, y, background available, HDR target
	// Lighting, view space.
	float4 gSunDir;          // toward the sun; w = sun present
	float4 gSunColor;        // rgb; w = screen-space shadows on
	float4 gAmbient[3];      // directional ambient rows: colour.c = dot(row.xyz, n) + row.w
	float4 gLightPos[8];     // xyz, w = radius
	float4 gLightColor[8];
	float4 gLighting;        // light count, mode (0 = estimate from screen, 1 = game lights)
	float4 gSmooth;          // thickness blur scale, min particle radius (px), full-coverage thickness, unused
	// Temporal accumulation: this frame's and last frame's camera (world space).
	float4 gCamPos;
	float4 gCamRight;
	float4 gCamUp;
	float4 gCamFwd;
	float4 gPrevPos;
	float4 gPrevRight;
	float4 gPrevUp;
	float4 gPrevFwd;
	float4 gTemporal;        // history weight, history valid, depth tolerance (units), hole-fill strength
	float4 gJitter;          // TAA/upscaler jitter in UV xy, film depth slack, w = drawing jittered (before anti-aliasing)
	float4 gRes;             // rendered fraction of the targets xy (DLSS/FSR draw into the top-left), last frame's jitter zw
	float4x4 gCurVP;         // the game's un-jittered view-projection, this frame and last (motion vectors)
	float4x4 gPrevVP;
};

// Screen uv (0..1 over the rendered region) -> texture uv. With dynamic resolution (DLSS/FSR) the
// frame only fills the top-left gRes of every full-size target; clamp half a texel inside it.
float2 TexUV(float2 uv)
{
	float2 t = gScreen.zw * gRes.xy * 0.5;
	return clamp(uv * gRes.xy, t, gRes.xy - t);
}

struct Splat
{
	float3 c;  float bound;
	float3 i0; uint  col;
	float3 i1; float milk;
	float3 i2; float pad;
};

StructuredBuffer<Splat> tSplats : register(t5);  // bound to VS and PS

Texture2D<float>  tSceneDepth : register(t0);
Texture2D<float>  tFluidDepth : register(t1);
Texture2D<float4> tThick      : register(t2);
Texture2D<float4> tBackground : register(t3);
Texture2D<float>  tMilk       : register(t4);
Texture2D<float>  tHistDepth  : register(t6);  // last frame's resolved fluid surface
Texture2D<float4> tHistThick  : register(t7);
Texture2D<float>  tHistMilk   : register(t8);
SamplerState      sPoint      : register(s0);
SamplerState      sLinear     : register(s1);

struct SplatPS { float4 pos : SV_Position; nointerpolation uint idx : TEXCOORD0; nointerpolation float grow : TEXCOORD1; };
struct FSIn    { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
struct LineIn  { float2 pos : POSITION; float4 col : COLOR0; };
struct LinePS  { float4 pos : SV_Position; float4 col : COLOR0; };

float4 Unpack(uint c)
{
	return float4(c & 255, (c >> 8) & 255, (c >> 16) & 255, c >> 24) / 255.0;
}

SplatPS VSSplat(uint vid : SV_VertexID)
{
	static const float2 corners[6] = { float2(-1, 1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(1, -1), float2(-1, -1) };
	SplatPS o;
	o.idx = vid / 6;
	o.grow = 1.0;
	Splat s = tSplats[o.idx];
	if (s.bound <= 0) {  // dead or culled particle slot (GPU pool)
		o.pos = float4(2, 2, 2, 1);
		return o;
	}
	float z = s.c.z;
	// Sub-pixel particles alias and crawl as they move. Draw them at least gSmooth.y pixels in
	// radius instead; the thickness pass makes them proportionally fainter (see PSThick).
	float pxRadius = s.bound / (z * gTan.y) * gScreen.y * 0.5;
	o.grow = max(1.0, gSmooth.y / max(pxRadius, 1e-3));
	// Conservative screen bounds of the bounding sphere (exact tangent cone, padded for off-axis stretch).
	float R = s.bound * 1.1 * o.grow;
	float k = R / sqrt(max(z * z - R * R, 1e-4));
	float2 ndc = float2(s.c.x / (z * gTan.x), s.c.y / (z * gTan.y));
	float2 ext = float2(k / gTan.x, k / gTan.y) * (1.0 + length(ndc) * 0.25);
	ext = min(ext, 4.0);  // camera inside or at a particle: cover the screen, don't blow up
	o.pos = float4(ndc + corners[vid % 6] * ext + gJitter.xy * gJitter.w * float2(2, -2), 0.5, 1);
	return o;
}

FSIn VSFull(uint id : SV_VertexID)
{
	FSIn o;
	o.uv = float2((id << 1) & 2, id & 2);
	o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
	return o;
}

LinePS VSLine(LineIn i)
{
	LinePS o;
	o.pos = float4(i.pos, 0, 1);
	o.col = i.col;
	return o;
}

float4 PSLine(LinePS i) : SV_Target { return i.col; }

float3 ViewRay(float2 uv)
{
	uv -= gJitter.xy * gJitter.w;  // drawn jittered: undo it to get this pixel's true ray
	return float3(lerp(-gTan.x, gTan.x, uv.x), lerp(gTan.y, -gTan.y, uv.y), 1.0);
}

// Exact ray/ellipsoid hit (ellipsoid scaled up by grow). Depths are view-space z (ray z = 1).
bool Trace(float4 svpos, Splat s, float grow, out float tNear, out float tFar, out float3 n)
{
	float3 d = ViewRay(svpos.xy * gScreen.zw);
	float3 o = -float3(dot(s.i0, s.c), dot(s.i1, s.c), dot(s.i2, s.c)) / grow;
	float3 ld = float3(dot(s.i0, d), dot(s.i1, d), dot(s.i2, d)) / grow;
	float a = dot(ld, ld);
	float b = dot(o, ld);
	float c = dot(o, o) - 1.0;
	float disc = b * b - a * c;
	tNear = 0; tFar = 0; n = float3(0, 0, -1);
	if (disc < 0) return false;
	float sq = sqrt(disc);
	tNear = (-b - sq) / a;
	tFar = (-b + sq) / a;
	float3 l = o + ld * tNear;
	n = normalize(s.i0 * l.x + s.i1 * l.y + s.i2 * l.z);
	return tNear > 0;
}

// Depth buffer -> view-space depth using the game's own projection terms. The scene was rendered
// with this frame's sub-pixel TAA/upscaler jitter and the fluid without it, so look the scene up
// where the same point landed in it; otherwise curved surfaces (bodies, their outlines) compare a
// slightly different spot every frame and fluid on or near them flickers.
float SceneLinear(float2 uv)
{
	float d = tSceneDepth.SampleLevel(sPoint, TexUV(uv + gJitter.xy * (1.0 - gJitter.w)), 0);
	return gProj.y / (d - gProj.x);
}

// Fluid lying on skin sits within a hair of the skin's own depth; give it extra slack so it isn't
// hidden by the very surface it rests on (genuine occluders in front are still far nearer).
float OcclusionSlack(bool film) { return gParams.y + (film ? gJitter.z : 0.0); }

bool Occluded(float4 svpos, float depth, bool film)
{
	if (gParams.x < 0.5) return false;
	return depth > SceneLinear(svpos.xy * gScreen.zw) + OcclusionSlack(film);
}

struct DepthOut { float d : SV_Target; float z : SV_Depth; };
DepthOut PSDepth(SplatPS i)
{
	float t0, t1; float3 n;
	if (!Trace(i.pos, tSplats[i.idx], i.grow, t0, t1, n) || Occluded(i.pos, t0, tSplats[i.idx].pad > 0.5)) discard;
	DepthOut o;
	o.d = t0;
	o.z = saturate(t0 / gProj.z);
	return o;
}

struct ThickOut { float4 thick : SV_Target0; float milk : SV_Target1; };
ThickOut PSThick(SplatPS i)
{
	Splat  s = tSplats[i.idx];
	float  t0, t1; float3 n;
	if (!Trace(i.pos, s, i.grow, t0, t1, n)) discard;
	// Soft occlusion: fade thickness out across the slack band instead of switching it off, so
	// fluid lying on skin doesn't shimmer as the two depths cross frame to frame.
	float vis = 1.0;
	if (gParams.x > 0.5) {
		float scene = SceneLinear(i.pos.xy * gScreen.zw);
		float slack = OcclusionSlack(s.pad > 0.5);
		vis = saturate((scene + slack - t0) / max(slack, 0.25));
		if (vis <= 0) discard;
	}
	float4 col = Unpack(s.col);
	float  len = length(ViewRay(i.pos.xy * gScreen.zw));
	// A grown (sub-pixel) particle keeps the same total amount: chord x area scale as grow^3.
	float  t = (t1 - t0) * len * col.a * vis / (i.grow * i.grow * i.grow);
	ThickOut o;
	o.thick = float4(col.rgb * t, t);
	o.milk = s.milk * t;
	return o;
}

// Depth stabilisation: nearest depth within gMisc.z pixels along gMisc.xy. Run horizontally then
// vertically. Fills the moving checkerboard holes Skyrim dithers into actors near the camera,
// which otherwise make fluid flicker behind them and jitter on their surface.
float PSMinDepth(FSIn i) : SV_Target
{
	int2  p = int2(i.pos.xy);
	int2  dir = int2(gMisc.xy);
	int   r = (int)gMisc.z;
	int2  hi = int2(gScreen.xy) - 1;
	// Nearest depth: smallest value normally, largest with reversed depth (gMisc.w).
	bool  reversed = gMisc.w > 0.5;
	float m = reversed ? 0.0 : 1.0;
	for (int k = -r; k <= r; ++k) {
		float d = tSceneDepth.Load(int3(clamp(p + dir * k, int2(0, 0), hi), 0));
		m = reversed ? max(m, d) : min(m, d);
	}
	return m;
}

float4 PSSplatShade(SplatPS i) : SV_Target
{
	Splat  s = tSplats[i.idx];
	float  t0, t1; float3 n;
	if (!Trace(i.pos, s, i.grow, t0, t1, n) || Occluded(i.pos, t0, s.pad > 0.5)) discard;
	float4 col = Unpack(s.col);
	float3 L = normalize(float3(-0.4, 0.6, -0.7));
	float3 V = -normalize(ViewRay(i.pos.xy * gScreen.zw));
	float  diff = 0.45 + 0.55 * saturate(dot(n, L));
	float  spec = pow(saturate(dot(n, normalize(L + V))), 48.0) * 0.6;
	return float4(col.rgb * diff + spec, col.a);
}

)"
R"(// Smoothing: edge-aware a-trous filtering (as in SVGF). Each pass is a full 2D 5x5 B-spline
// kernel with its taps gStep pixels apart; passes run with steps 1, 2, 4, 8, 16 px, so the
// reach grows to ~60 px with every scale densely covered. Unlike a horizontal-then-vertical
// split (which an edge-aware filter doesn't survive), there are no axis-aligned streaks, and
// unlike sparse wide taps, no grain. Each pixel stops once the step passes its own radius.
// gMisc.x = step in pixels.
static const float kAtrous[3] = { 0.375, 0.25, 0.0625 };

// Depth: narrow-range rule (Truong & Yuksel 2018). Neighbours far behind belong to another
// layer and are skipped; nearer ones are clamped into a band around the centre, which flattens
// the bumps between particles without plateaus or halos.
float PSAtrousDepth(FSIn i) : SV_Target
{
	float c = tFluidDepth.SampleLevel(sPoint, TexUV(i.uv), 0);
	if (c <= 0) return 0;
	float radius = min(gParams2.z / c, 64.0);
	float step = gMisc.x;
	// Fade each scale in as the radius grows (2x to 4x its step) rather than switching it on at
	// a threshold: pixels sitting at a hard cutoff flipped this pass on and off frame to frame
	// as their depth wobbled, which flickered at particular viewing distances.
	float level = saturate(radius / (2.0 * step) - 1.0);
	if (level <= 0) return c;
	float mu = gParams2.w;
	float sum = 0, wsum = 0;
	[unroll] for (int y = -2; y <= 2; ++y) {
		[unroll] for (int x = -2; x <= 2; ++x) {
			float w = kAtrous[abs(x)] * kAtrous[abs(y)];
			float d = tFluidDepth.SampleLevel(sPoint, TexUV(i.uv + float2(x, y) * step * gScreen.zw), 0);
			if (d <= 0 || d > c + mu) continue;
			sum += max(d, c - mu) * w;
			wsum += w;
		}
	}
	return lerp(c, wsum > 0 ? sum / wsum : c, level);
}

// Thickness (rgb = colour * t, a = t) and milkiness, guided by the smoothed depth so separate
// layers don't bleed. Empty neighbours count as zero thickness, softening silhouettes.
struct ThickBlurOut { float4 thick : SV_Target0; float milk : SV_Target1; };
ThickBlurOut PSAtrousThick(FSIn i)
{
	float c = tFluidDepth.SampleLevel(sPoint, TexUV(i.uv), 0);
	float radius = c > 0 ? min(gParams2.z / c * gSmooth.x, 64.0) : 4.0 * gSmooth.x;
	ThickBlurOut o;
	o.thick = tThick.SampleLevel(sPoint, TexUV(i.uv), 0);
	o.milk = tMilk.SampleLevel(sPoint, TexUV(i.uv), 0);
	float step = gMisc.x;
	float level = saturate(radius / (2.0 * step) - 1.0);  // gradual, as for depth above
	if (level <= 0) return o;
	float  mu = gParams2.w * 2.0;
	float4 tsum = 0;
	float  msum = 0, wsum = 0;
	[unroll] for (int y = -2; y <= 2; ++y) {
		[unroll] for (int x = -2; x <= 2; ++x) {
			float2 uv = i.uv + float2(x, y) * step * gScreen.zw;
			float  w = kAtrous[abs(x)] * kAtrous[abs(y)];
			float  d = tFluidDepth.SampleLevel(sPoint, TexUV(uv), 0);
			if (c > 0 && d > 0) {
				float dz = (d - c) / mu;
				w *= exp(-dz * dz);
			}
			tsum += tThick.SampleLevel(sPoint, TexUV(uv), 0) * w;
			msum += tMilk.SampleLevel(sPoint, TexUV(uv), 0) * w;
			wsum += w;
		}
	}
	o.thick = lerp(o.thick, tsum / wsum, level);
	o.milk = lerp(o.milk, msum / wsum, level);
	return o;
}

float3 ViewPos(float2 uv, float d) { return ViewRay(uv) * d; }

// Temporal accumulation of the fluid surface (TAA-style), between smoothing and shading.
// Each fluid pixel is reprojected to where that point was last frame using both cameras; if
// last frame's surface there is at the matching depth, depth/thickness/milkiness are blended
// with it. History thickness is clamped to the current 3x3 neighbourhood (against ghosting),
// and a pixel that loses its fluid for a frame while its neighbours keep theirs is briefly
// filled from history, so nothing blinks on and off.
struct TemporalOut { float d : SV_Target0; float4 thick : SV_Target1; float milk : SV_Target2; };
TemporalOut PSTemporal(FSIn i)
{
	TemporalOut o;
	o.d = tFluidDepth.SampleLevel(sPoint, TexUV(i.uv), 0);
	o.thick = tThick.SampleLevel(sPoint, TexUV(i.uv), 0);
	o.milk = tMilk.SampleLevel(sPoint, TexUV(i.uv), 0);
	if (gTemporal.y < 0.5 || gTemporal.x <= 0) return o;

	float4 tmin = o.thick, tmax = o.thick;
	bool   anyFluid = false;
	[unroll] for (int y = -1; y <= 1; ++y) {
		[unroll] for (int x = -1; x <= 1; ++x) {
			float2 uv = i.uv + float2(x, y) * gScreen.zw;
			float4 t = tThick.SampleLevel(sPoint, TexUV(uv), 0);
			tmin = min(tmin, t);
			tmax = max(tmax, t);
			anyFluid = anyFluid || tFluidDepth.SampleLevel(sPoint, TexUV(uv), 0) > 0;
		}
	}

	float a = gTemporal.x;
	if (o.d > 0) {
		float3 v = ViewPos(i.uv, o.d);
		float3 w = gCamPos.xyz + gCamRight.xyz * v.x + gCamUp.xyz * v.y + gCamFwd.xyz * v.z;
		float3 r = w - gPrevPos.xyz;
		float3 pv = float3(dot(r, gPrevRight.xyz), dot(r, gPrevUp.xyz), dot(r, gPrevFwd.xyz));
		if (pv.z > 1.0) {
			float2 puv = float2(pv.x / (pv.z * gTan.x), pv.y / (pv.z * gTan.y)) * float2(0.5, -0.5) + 0.5 + gRes.zw * gJitter.w;
			if (all(puv > 0) && all(puv < 1)) {
				float hd = tHistDepth.SampleLevel(sPoint, TexUV(puv), 0);
				if (hd > 0 && abs(hd - pv.z) < max(gTemporal.z, pv.z * 0.02)) {
					float4 ht = clamp(tHistThick.SampleLevel(sLinear, TexUV(puv), 0), tmin, tmax);
					o.d += (hd - pv.z) * a;
					o.thick = lerp(o.thick, ht, a);
					o.milk = lerp(o.milk, tHistMilk.SampleLevel(sLinear, TexUV(puv), 0), a);
				}
			}
		}
	} else if (anyFluid && gTemporal.w > 0) {
		float hd = tHistDepth.SampleLevel(sPoint, TexUV(i.uv), 0);
		if (hd > 0) {
			o.d = hd;
			o.thick = tHistThick.SampleLevel(sPoint, TexUV(i.uv), 0) * gTemporal.w;
			o.milk = tHistMilk.SampleLevel(sPoint, TexUV(i.uv), 0) * gTemporal.w;
		}
	}
	return o;
}

// Pick the smaller one-sided difference so normals don't smear across silhouettes.
float3 Edge(float2 uv, float3 p, float2 step)
{
	float  dp = tFluidDepth.SampleLevel(sPoint, TexUV(uv + step), 0);
	float  dn = tFluidDepth.SampleLevel(sPoint, TexUV(uv - step), 0);
	float3 fwd = dp > 0 ? ViewPos(uv + step, dp) - p : 0;
	float3 bwd = dn > 0 ? p - ViewPos(uv - step, dn) : 0;
	if (dp <= 0) return bwd;
	if (dn <= 0) return fwd;
	return abs(fwd.z) < abs(bwd.z) ? fwd : bwd;
}

float Luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

float3 Background(float2 uv) { return tBackground.SampleLevel(sLinear, TexUV(saturate(uv)), 0).rgb; }

// Soft screen-space environment: a small blurred footprint around the reflected direction.
float3 Environment(float2 uv)
{
	const float r = 0.012;
	return (Background(uv) * 2.0 + Background(uv + float2(r, 0)) + Background(uv - float2(r, 0)) +
	        Background(uv + float2(0, r)) + Background(uv - float2(0, r))) / 6.0;
}

)"
R"(// Contact/sun shadow: march the scene depth from the surface toward the sun.
float SunShadow(float3 p, float3 L)
{
	if (gSunColor.w < 0.5 || gParams.x < 0.5) return 1.0;
	const int steps = 24;
	float     maxDist = 40.0;  // game units
	float     shadow = 1.0;
	[loop] for (int k = 1; k <= steps; ++k) {
		float  t = maxDist * (k / (float)steps) * (k / (float)steps);  // denser near the surface
		float3 q = p + L * (t + 0.5);
		if (q.z <= 1.0) break;
		float2 uv = float2(q.x / (q.z * gTan.x), q.y / (q.z * gTan.y)) * float2(0.5, -0.5) + 0.5 + gJitter.xy * gJitter.w;
		if (any(uv < 0) || any(uv > 1)) break;
		float scene = SceneLinear(uv);
		float diff = q.z - scene;
		// Occluded when something on screen sits in front of the ray, but not far in front
		// (a thick wall of foreground shouldn't shadow everything behind it).
		if (diff > 0.3 && diff < 25.0) {
			shadow = 0.0;
			break;
		}
	}
	return shadow;
}

struct Lit
{
	float3 diffuse;      // irradiance for the scattering body
	float3 specular;
	float3 translucent;  // light arriving from behind the fluid
};

Lit GameLighting(float3 p, float3 n, float3 V, float NdotV, float gloss)
{
	Lit r;
	r.diffuse = max(float3(dot(gAmbient[0].xyz, n) + gAmbient[0].w,
	                       dot(gAmbient[1].xyz, n) + gAmbient[1].w,
	                       dot(gAmbient[2].xyz, n) + gAmbient[2].w), 0.0);
	r.specular = 0;
	r.translucent = 0;

	if (gSunDir.w > 0.5) {
		float3 L = gSunDir.xyz;
		float  sh = SunShadow(p, L);
		float  NdotL = dot(n, L);
		float3 H = normalize(L + V);
		r.diffuse += gSunColor.rgb * saturate((NdotL + 0.5) / 1.5) * sh;
		r.specular += gSunColor.rgb * (pow(saturate(dot(n, H)), gloss) + 0.06 * pow(saturate(dot(n, H)), gloss * 0.125)) * sh * saturate(NdotL * 4.0);
		r.translucent += gSunColor.rgb * pow(saturate(dot(-V, L)), 3.0);
	}
	int count = (int)gLighting.x;
	[loop] for (int k = 0; k < count; ++k) {
		float3 toL = gLightPos[k].xyz - p;
		float  dist = length(toL);
		float  radius = gLightPos[k].w;
		if (dist >= radius) continue;
		float3 L = toL / dist;
		float  q = 1.0 - (dist * dist) / (radius * radius);
		float3 c = gLightColor[k].rgb * q * q;
		float  NdotL = dot(n, L);
		float3 H = normalize(L + V);
		r.diffuse += c * saturate((NdotL + 0.5) / 1.5);
		r.specular += c * pow(saturate(dot(n, H)), gloss) * saturate(NdotL * 4.0);
		r.translucent += c * pow(saturate(dot(-V, L)), 3.0);
	}
	r.specular *= gParams2.x;
	return r;
}

// Fallback: fixed key light scaled by the brightness of the surroundings.
Lit EstimatedLighting(float2 uv, float3 n, float3 V, bool hasBg, bool hdr, float gloss)
{
	float  lum = hasBg ? Luma(Environment(uv) + Background(uv + float2(0.04, 0.04)) + Background(uv - float2(0.04, 0.04))) / 3.0 : 0.5;
	float  light = hdr ? clamp(lum * 1.4, 0.02, 16.0) : clamp(lum * 1.6, 0.1, 1.2);
	float3 L = normalize(float3(-0.4, 0.6, -0.7));
	float3 H = normalize(L + V);
	float  NdotH = saturate(dot(n, H));
	Lit    r;
	r.diffuse = light * (0.3 + 0.7 * saturate((dot(n, L) + 0.5) / 1.5));
	r.specular = (pow(NdotH, gloss) + 0.06 * pow(NdotH, gloss * 0.125)) * gParams2.x * light * (hdr ? 2.0 : 1.0);
	r.translucent = light * pow(saturate(dot(-V, L)), 3.0);
	return r;
}

float4 ShadeComposite(FSIn i)
{
	float d = tFluidDepth.SampleLevel(sPoint, TexUV(i.uv), 0);
	if (d <= 0) discard;
	float4 th = tThick.SampleLevel(sPoint, TexUV(i.uv), 0);
	float  T = th.a;
	if (T <= 1e-4) discard;
	float3 albedo = th.rgb / T;
	float  milk = saturate(tMilk.SampleLevel(sPoint, TexUV(i.uv), 0) / T);
	bool   hdr = gMisc.w > 0.5;
	bool   hasBg = gMisc.z > 0.5;
	if (hdr || gLighting.y > 0.5) albedo = pow(albedo, 2.2);  // lighting maths in linear space

	float3 p = ViewPos(i.uv, d);
	float3 n = 0;
	int    R = (int)gMisc.y;
	if (R > 0) {
		// Least-squares plane through the surface around this pixel (depth = d + a*dx + b*dy) from
		// every neighbour within R px on the same layer. Far steadier than two one-sided
		// differences, so highlights, milkiness and cartoon bands don't sparkle or crawl.
		float sxd = 0, syd = 0, sxx = 0, syy = 0;
		float mu = gParams2.w;
		[loop] for (int y = -R; y <= R; ++y) {
			[loop] for (int x = -R; x <= R; ++x) {
				if (x == 0 && y == 0) continue;
				float dz = tFluidDepth.SampleLevel(sPoint, TexUV(i.uv + float2(x, y) * gScreen.zw), 0) - d;
				if (dz + d <= 0 || abs(dz) > mu * (1.0 + 0.5 * length(float2(x, y)))) continue;
				float w = exp(-(x * x + y * y) / (float)(R * R));
				sxd += w * x * dz;
				syd += w * y * dz;
				sxx += w * x * x;
				syy += w * y * y;
			}
		}
		if (sxx > 1e-3 && syy > 1e-3) {
			float3 px = ViewPos(i.uv + float2(gScreen.z, 0), d + sxd / sxx);
			float3 py = ViewPos(i.uv + float2(0, gScreen.w), d + syd / syy);
			n = cross(py - p, px - p);
		}
	}
	if (dot(n, n) <= 1e-12)
		n = cross(Edge(i.uv, p, float2(0, gScreen.w * 2.0)), Edge(i.uv, p, float2(gScreen.z * 2.0, 0)));
	n = dot(n, n) > 1e-12 ? normalize(n) : float3(0, 0, -1);
	// Soft outline: coverage fades out with thickness over the last bit of the silhouette instead of
	// a hard one-pixel step, so edges don't shimmer and TAA can resolve them.
	float  cover0 = gSmooth.w > 0.001 ? smoothstep(0.0, gSmooth.z * gSmooth.w, T) : 1.0;
	if (n.z > 0) n = -n;  // face the camera (view space: +z forward, +y up)

	float3 V = normalize(-p);
	float  NdotV = saturate(dot(n, V));
	// Specular anti-aliasing: where the normal swings a lot within a pixel, a sharp highlight
	// would sparkle as it moves, so widen it (Toksvig-style gloss reduction).
	float3 dn = abs(ddx(n)) + abs(ddy(n));
	float  gloss = gParams2.y / (1.0 + gParams2.y * dot(dn, dn) * 0.5);
	// Thin edges (particle rims, stray droplets) get no reflection or highlight: at a silhouette
	// the fresnel term peaks, and on pixel-sized drops that is what flashes on and off.
	float  cover = saturate(T / max(gSmooth.z, 1e-3));
	Lit    lit;
	if (gLighting.y > 0.5) {
		lit = GameLighting(p, n, V, NdotV, gloss);
	} else {
		lit = EstimatedLighting(i.uv, n, V, hasBg, hdr, gloss);
	}
	// Overlay (after tonemapping): bring linear game lighting back into display range.
	if (!hdr && gLighting.y > 0.5) {
		lit.diffuse = pow(lit.diffuse / (1.0 + lit.diffuse), 1.0 / 2.2) * 1.2;
		lit.specular = lit.specular / (1.0 + lit.specular);
		lit.translucent = pow(lit.translucent / (1.0 + lit.translucent), 1.0 / 2.2);
		albedo = pow(albedo, 1.0 / 2.2);
	}

	// Participating medium: milkiness raises scattering, clear fluid mostly transmits.
	float  sigma = gParams.z * lerp(0.08, 1.6, milk);
	float  tau = exp(-sigma * T);  // transmittance through the fluid
	float3 scatter = albedo * lit.diffuse * (1.0 - tau) * lerp(0.2, 1.0, milk);
	float3 translucent = albedo * lit.translucent * (1.0 - tau) * tau * 2.0 * milk;
	float  fres = (0.02 + 0.98 * pow(1.0 - NdotV, 5.0)) * cover;
	lit.specular *= cover;

	if (!hasBg) {
		float3 rgb = scatter + translucent + lit.specular + fres * 0.3 * lit.diffuse;
		return float4(rgb, saturate(1.0 - tau + fres + Luma(lit.specular)) * cover0);
	}

	float2 ruv = i.uv + n.xy * float2(1, -1) * gParams.w * 0.02 * saturate(T * 0.15 + 0.2);
	float3 transmit = Background(ruv) * tau * lerp(1.0.xxx, albedo, (1.0 - tau) * 0.6);
	float3 refl = reflect(-V, n);
	float3 env = Environment(i.uv + refl.xy * float2(1, -1) * 0.08);
	float3 body = transmit + scatter + translucent;
	return float4(lerp(body, env, fres) + lit.specular, cover0);
}

// Before anti-aliasing the composite also writes the game's motion vectors where there is fluid,
// so TAA / DLSS / FSR reproject it like the rest of the scene instead of smearing or rejecting it.
struct CompositeOut { float4 color : SV_Target0; float2 motion : SV_Target1; };
CompositeOut PSComposite(FSIn i)
{
	CompositeOut o;
	o.color = ShadeComposite(i);
	float  d = tFluidDepth.SampleLevel(sPoint, TexUV(i.uv), 0);
	float3 v = ViewPos(i.uv, d);
	float3 rel = gCamRight.xyz * v.x + gCamUp.xyz * v.y + gCamFwd.xyz * v.z;  // camera-relative world
	float4 cur = mul(gCurVP, float4(rel, 1));
	float4 prev = mul(gPrevVP, float4(rel, 1));
	o.motion = float2(-0.5, 0.5) * (cur.xy / max(cur.w, 1e-4) - prev.xy / max(prev.w, 1e-4));
	return o;
}
)";
}
