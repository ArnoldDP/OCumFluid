#include "BodyMesh.h"

#include <array>
#include <cmath>
#include <cstring>

namespace BodyMesh
{
	namespace
	{
		using RE::NiPoint3;

		// Dismember slots of skin meshes: body, hands, forearms, feet, calves.
		constexpr std::uint16_t kSkinSlots[] = { 32, 33, 34, 37, 38 };
		constexpr int           kMaxPartsPerActor = 6;
		constexpr int           kStaleFrames = 120;

		struct Body
		{
			RE::FormID                    actor{ 0 };
			RE::NiPointer<RE::BSGeometry> geometry;
			const std::uint8_t*           raw{ nullptr };
			std::uint32_t                 sourceVertices{ 0 };
			int                           lastSeen{ 0 };
			bool                          dynamic{ false };  // face: positions live in the dynamic buffer
			std::string                   label;
			std::string                   node;  // geometry node name, to recognise a rebuilt copy
			std::uint32_t                 refreshes{ 0 };

			std::vector<NiPoint3>                     bind;     // skin-space positions
			std::vector<std::array<std::uint16_t, 4>> bones;    // skin-instance bone indices
			std::vector<std::array<float, 4>>         weights;
			std::vector<std::array<std::uint32_t, 3>> tris;     // local vertex indices
			std::vector<std::uint32_t>                adjStart; // local CSR
			std::vector<std::uint32_t>                adjList;  // local triangle indices
			std::uint32_t                             numBones{ 0 };
		};

		std::vector<Body>          g_bodies;

		// Meshes that failed to load or validate, so they aren't retried (and re-logged) every frame.
		struct Rejected
		{
			const void*         geometry;
			const std::uint8_t* raw;
			std::uint32_t       count;
		};
		std::vector<Rejected> g_rejected;
		int                        g_frame{ 0 };
		std::uint64_t              g_generation{ 1 };
		std::vector<Float4>        g_skinned;
		std::vector<std::uint32_t> g_tris, g_adjStart, g_adjList;
		std::vector<BodyInfo>      g_info;
		std::string                g_status{ "Mesh: no bodies" };

		float HalfToFloat(std::uint16_t h)
		{
			const std::uint32_t sign = (h & 0x8000u) << 16;
			std::uint32_t       exp = (h >> 10) & 0x1Fu;
			std::uint32_t       mant = h & 0x3FFu;
			std::uint32_t       bits;
			if (exp == 0) {
				if (mant == 0) {
					bits = sign;
				} else {  // subnormal
					exp = 127 - 15 + 1;
					while (!(mant & 0x400u)) {
						mant <<= 1;
						--exp;
					}
					mant &= 0x3FFu;
					bits = sign | (exp << 23) | (mant << 13);
				}
			} else if (exp == 31) {
				bits = sign | 0x7F800000u | (mant << 13);
			} else {
				bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
			}
			float f;
			std::memcpy(&f, &bits, 4);
			return f;
		}

		RE::BSShaderMaterial::Feature MaterialFeature(RE::BSGeometry* a_geo)
		{
			auto* prop = a_geo->GetGeometryRuntimeData().shaderProperty.get();
			auto* mat = prop ? prop->GetBaseMaterial() : nullptr;
			return mat ? mat->GetFeature() : RE::BSShaderMaterial::Feature::kDefault;
		}

		// Skin: body, hands and feet are drawn with the skin-tint material, the face with FaceGen.
		// Clothing and armour share the body's dismember slots but use other materials, as do hair,
		// eyes and brows, so the material is what identifies actual skin.
		bool IsSkinShape(RE::BSGeometry* a_geo)
		{
			if (!a_geo->GetGeometryRuntimeData().skinInstance) return false;
			const auto f = MaterialFeature(a_geo);
			return f == RE::BSShaderMaterial::Feature::kFaceGenRGBTint || f == RE::BSShaderMaterial::Feature::kFaceGen;
		}

		// RaceMenu/SKEE overlays ("Body [Ovl0]", "Face [SOvl3]", ...) are full duplicate copies of
		// the skin meshes for tattoos and paint. Using them would multiply the work and they are
		// not the surface we want.
		bool IsOverlay(RE::BSGeometry* a_geo)
		{
			const char* name = a_geo->name.c_str();
			return name && (std::strstr(name, "[Ovl") || std::strstr(name, "[SOvl"));
		}

		// Genital meshes (3BA_Vagina, 3BA_Anus, SOS/TNG) use the skin material too, but they will be
		// handled by the dedicated orifice system, and fluid shouldn't collide with them for now.
		bool IsGenital(RE::BSGeometry* a_geo)
		{
			const char* raw = a_geo->name.c_str();
			if (!raw) return false;
			std::string name(raw);
			std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
			for (const char* key : { "vagina", "anus", "genital", "schlong", "penis", "tng", "sos" })
				if (name.find(key) != std::string::npos) return true;
			return false;
		}

		// All skin meshes of an actor: body, hands, forearms, feet, calves and face.
		std::vector<RE::BSGeometry*> FindSkinShapes(RE::NiAVObject* a_root)
		{
			std::vector<RE::BSGeometry*> found;
			RE::BSVisit::TraverseScenegraphGeometries(a_root, [&](RE::BSGeometry* a_geo) {
				if (!a_geo->GetAppCulled() && !IsOverlay(a_geo) && !IsGenital(a_geo) && IsSkinShape(a_geo)) found.push_back(a_geo);
				return static_cast<int>(found.size()) < kMaxPartsPerActor ? RE::BSVisit::BSVisitControl::kContinue : RE::BSVisit::BSVisitControl::kStop;
			});
			return found;
		}

		// Face positions come from the dynamic buffer (rewritten by expressions and phonemes).
		bool ReadDynamicPositions(RE::BSGeometry* a_geo, std::vector<NiPoint3>& a_out)
		{
			auto* dyn = netimmerse_cast<RE::BSDynamicTriShape*>(a_geo);
			if (!dyn) return false;
			auto& d = dyn->GetDynamicTrishapeRuntimeData();
			RE::BSSpinLockGuard guard(d.lock);
			if (!d.dynamicData || d.dataSize / 16 < a_out.size()) return false;
			const auto* src = static_cast<const float*>(d.dynamicData);
			for (std::size_t v = 0; v < a_out.size(); ++v) a_out[v] = { src[v * 4], src[v * 4 + 1], src[v * 4 + 2] };
			return true;
		}

		// Current skinning matrices (bone world * skin-to-bone) for a skin instance.
		void BoneMatrices(RE::NiSkinInstance* a_skin, std::uint32_t a_count, std::vector<RE::NiTransform>& a_out, std::vector<bool>& a_valid)
		{
			a_out.resize(a_count);
			a_valid.assign(a_count, false);
			auto* data = a_skin->skinData.get();
			for (std::uint32_t i = 0; i < a_count; ++i) {
				auto* bone = a_skin->bones ? a_skin->bones[i] : nullptr;
				if (!bone) continue;
				a_out[i] = bone->world * data->GetBoneDataSkinToBone(i);
				a_valid[i] = true;
			}
		}

		bool Load(Body& b, RE::BSGeometry* a_geo, const char* a_name, bool a_quiet = false)
		{
			auto* skin = a_geo->GetGeometryRuntimeData().skinInstance.get();
			auto* data = skin ? skin->skinData.get() : nullptr;
			auto* partition = skin ? skin->skinPartition.get() : nullptr;
			if (!data || !partition || partition->numPartitions == 0 || !skin->bones) return false;
			auto& part0 = partition->partitions[0];
			if (!part0.buffData || !part0.buffData->rawVertexData) {
				logs::warn("Mesh: {} body has no CPU vertex data", a_name);
				return false;
			}
			auto           desc = part0.buffData->vertexDesc;
			std::uint64_t  descBits = 0;  // low 4 bits: vertex size in dwords (GetSize() assumes full precision)
			std::memcpy(&descBits, &desc, sizeof(descBits));
			const auto     stride = static_cast<std::uint32_t>(descBits & 0xF) * 4;
			if (stride == 0) return false;
			// Position size from the layout itself: the next attribute starts right after it (16 bytes
			// = full floats, 8 = halves). Skinned partition data is stored full precision even when
			// the precision flag says otherwise, so the flag can't be trusted here.
			std::uint32_t posSize = static_cast<std::uint32_t>(descBits & 0xF) * 4;
			for (int a = RE::BSGraphics::Vertex::VA_TEXCOORD0; a < RE::BSGraphics::Vertex::VA_COUNT; ++a) {
				const auto attr = static_cast<RE::BSGraphics::Vertex::Attribute>(a);
				if (!desc.HasFlag(static_cast<RE::BSGraphics::Vertex::Flags>(1 << a))) continue;
				const auto off = desc.GetAttributeOffset(attr);
				if (off > 0) posSize = std::min(posSize, off);
			}
			const bool     fullPrec = posSize >= 16;
			const bool     skinned = desc.HasFlag(RE::BSGraphics::Vertex::VF_SKINNED);
			const auto     skinOffset = desc.GetAttributeOffset(RE::BSGraphics::Vertex::VA_SKINNING);
			const auto     count = partition->vertexCount;
			const std::uint8_t* raw = part0.buffData->rawVertexData;
			std::uint64_t  geoDescBits = 0, partDescBits = 0;
			std::memcpy(&geoDescBits, &a_geo->GetGeometryRuntimeData().vertexDesc, sizeof(geoDescBits));
			std::memcpy(&partDescBits, &part0.vertexDesc, sizeof(partDescBits));
			if (!skinned || stride == 0 || count == 0) {
				logs::warn("Mesh: {} body vertex format unsupported (stride {}, skinned {})", a_name, stride, skinned);
				return false;
			}

			b.dynamic = netimmerse_cast<RE::BSDynamicTriShape*>(a_geo) != nullptr;
			b.label = a_name;
			b.numBones = data->GetBoneCount();
			b.bind.resize(count);
			b.bones.assign(count, { 0, 0, 0, 0 });
			b.weights.assign(count, { 0, 0, 0, 0 });
			std::vector<std::array<std::uint8_t, 4>> local(count);
			for (std::uint32_t v = 0; v < count; ++v) {
				const std::uint8_t* vx = raw + static_cast<std::size_t>(v) * stride;
				if (fullPrec) {
					float p[3];
					std::memcpy(p, vx, sizeof(p));
					b.bind[v] = { p[0], p[1], p[2] };
				} else {
					std::uint16_t hp[3];
					std::memcpy(hp, vx, sizeof(hp));
					b.bind[v] = { HalfToFloat(hp[0]), HalfToFloat(hp[1]), HalfToFloat(hp[2]) };
				}
				std::uint16_t hw[4];
				std::memcpy(hw, vx + skinOffset, sizeof(hw));
				std::memcpy(local[v].data(), vx + skinOffset + 8, 4);
				float sum = 0.0f;
				for (int k = 0; k < 4; ++k) {
					const float w = HalfToFloat(hw[k]);
					b.weights[v][k] = std::isfinite(w) && w > 0.0f ? w : 0.0f;
					sum += b.weights[v][k];
				}
				if (sum > 1e-5f)
					for (float& w : b.weights[v]) w /= sum;
			}

			// Triangles, and which partition each vertex belongs to (for its bone palette).
			b.tris.clear();
			std::vector<std::int32_t> partOf(count, -1);
			for (std::uint32_t p = 0; p < partition->numPartitions; ++p) {
				const auto& part = partition->partitions[p];
				if (!part.triList) continue;
				for (std::uint32_t t = 0; t < part.triangles; ++t) {
					std::array<std::uint32_t, 3> tri{ part.triList[t * 3], part.triList[t * 3 + 1], part.triList[t * 3 + 2] };
					if (tri[0] >= count || tri[1] >= count || tri[2] >= count) continue;
					b.tris.push_back(tri);
					for (auto i : tri)
						if (partOf[i] < 0) partOf[i] = static_cast<std::int32_t>(p);
				}
			}
			if (b.tris.empty()) return false;
			if (b.dynamic && !ReadDynamicPositions(a_geo, b.bind)) {
				logs::warn("Mesh: {} dynamic positions unavailable, using the static ones", a_name);
				b.dynamic = false;
			}

			// Vertex bone indices may index the partition's bone palette (SSE draws each partition
			// with its own palette) or the skin instance directly. Decide from the data: with the
			// right mapping, vertices bound almost entirely to one bone sit close to that bone.
			std::vector<RE::NiTransform> mats;
			std::vector<bool>            valid;
			BoneMatrices(skin, b.numBones, mats, valid);
			auto mapped = [&](std::uint32_t v, int k, bool palette) -> std::int32_t {
				std::uint32_t idx = local[v][k];
				if (palette) {
					if (partOf[v] < 0) return -1;
					const auto& part = partition->partitions[partOf[v]];
					if (idx >= part.numBones || !part.bones) return -1;
					idx = part.bones[idx];
				}
				return idx < b.numBones ? static_cast<std::int32_t>(idx) : -1;
			};
			double errPalette = 0.0, errDirect = 0.0;
			int    samples = 0;
			for (std::uint32_t v = 0; v < count && samples < 4000; v += 3) {
				int dominant = 0;
				for (int k = 1; k < 4; ++k)
					if (b.weights[v][k] > b.weights[v][dominant]) dominant = k;
				if (b.weights[v][dominant] < 0.95f) continue;
				const auto bp = mapped(v, dominant, true);
				const auto bd = mapped(v, dominant, false);
				if (bp < 0 || bd < 0 || !valid[bp] || !valid[bd]) continue;
				errPalette += (mats[bp] * b.bind[v]).GetDistance(skin->bones[bp]->world.translate);
				errDirect += (mats[bd] * b.bind[v]).GetDistance(skin->bones[bd]->world.translate);
				++samples;
			}
			const bool usePalette = samples == 0 || errPalette <= errDirect;
			for (std::uint32_t v = 0; v < count; ++v) {
				for (int k = 0; k < 4; ++k) {
					const auto g = mapped(v, k, usePalette);
					if (g < 0) {
						b.weights[v][k] = 0.0f;
					} else {
						b.bones[v][k] = static_cast<std::uint16_t>(g);
					}
				}
			}

			// Decode check: invalid numbers anywhere mean the vertex layout was misread. Never use
			// such a mesh (it would scatter fluid); log enough to find out why.
			int badPos = 0, badWeight = 0, badBone = 0;
			for (std::uint32_t v = 0; v < count; ++v) {
				const auto& p = b.bind[v];
				if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || std::abs(p.x) > 1e5f || std::abs(p.y) > 1e5f || std::abs(p.z) > 1e5f) ++badPos;
				float sum = 0.0f;
				for (int k = 0; k < 4; ++k) {
					if (!std::isfinite(b.weights[v][k])) ++badWeight;
					sum += b.weights[v][k];
				}
				if (std::isfinite(sum) && sum < 0.5f) ++badWeight;
			}
			for (std::uint32_t i = 0; i < b.numBones; ++i) {
				if (!valid[i]) continue;
				const auto& m = mats[i];
				if (!std::isfinite(m.translate.x) || !std::isfinite(m.translate.y) || !std::isfinite(m.translate.z) || !std::isfinite(m.scale)) ++badBone;
			}
			{
				auto describe = [&](std::uint32_t v) {
					const std::uint8_t* vx = raw + static_cast<std::size_t>(v) * stride;
					std::string bytes;
					for (std::uint32_t k = 0; k < stride; ++k) bytes += fmt::format("{:02X}", vx[k]);
					return fmt::format("v{} pos ({:.2f}, {:.2f}, {:.2f}) w ({:.2f} {:.2f} {:.2f} {:.2f}) idx ({} {} {} {}) raw {}", v, b.bind[v].x, b.bind[v].y,
						b.bind[v].z, b.weights[v][0], b.weights[v][1], b.weights[v][2], b.weights[v][3], local[v][0], local[v][1], local[v][2], local[v][3], bytes);
				};
				if (!a_quiet) logs::info("Mesh: {} layout: geometry desc {:016X}, partition desc {:016X}, buffer desc {:016X}, stride {}, skin offset {}, {} precision",
					a_name, geoDescBits, partDescBits, descBits, stride, skinOffset, fullPrec ? "full" : "half");
				if (!a_quiet) logs::info("Mesh: {} sample {}", a_name, describe(0));
				if (!a_quiet) logs::info("Mesh: {} sample {}", a_name, describe(count / 2));
				if (!a_quiet) logs::info("Mesh: {} invalid: {} positions, {} weights, {} bone transforms (of {} / {} / {})", a_name, badPos, badWeight, badBone, count,
					count * 4, b.numBones);
			}
			const double meanErr = samples ? std::min(errPalette, errDirect) / samples : 0.0;
			if (badPos > 0 || badBone > 0 || badWeight > static_cast<int>(count / 20) || !std::isfinite(meanErr) || meanErr > 40.0) {
				logs::warn("Mesh: {} rejected (decoded data doesn't match its skeleton; mean vertex-bone distance {:.1f}); using bone attachment for it",
					a_name, meanErr);
				return false;
			}

			// Vertex -> triangle adjacency (CSR), for walking film across the surface.
			b.adjStart.assign(count + 1, 0);
			for (const auto& t : b.tris)
				for (auto i : t) ++b.adjStart[i + 1];
			for (std::uint32_t v = 0; v < count; ++v) b.adjStart[v + 1] += b.adjStart[v];
			b.adjList.assign(b.adjStart[count], 0);
			std::vector<std::uint32_t> fill(b.adjStart.begin(), b.adjStart.end() - 1);
			for (std::uint32_t t = 0; t < b.tris.size(); ++t)
				for (auto i : b.tris[t]) b.adjList[fill[i]++] = t;

			b.geometry.reset(a_geo);
			b.raw = raw;
			b.sourceVertices = count;
			if (!a_quiet) logs::info("Mesh: loaded {} body: {} vertices, {} triangles, {} partitions, {} bones, {} precision, stride {}, "
				"bone indices {} (bone-distance check: palette {:.1f} vs direct {:.1f} over {} vertices)",
				a_name, count, b.tris.size(), partition->numPartitions, b.numBones, fullPrec ? "full" : "half", stride,
				usePalette ? "per-partition" : "direct", samples ? errPalette / samples : 0.0, samples ? errDirect / samples : 0.0, samples);
			return true;
		}

		void Skin(Body& b, std::vector<Float4>& out)
		{
			if (b.dynamic && b.geometry) ReadDynamicPositions(b.geometry.get(), b.bind);
			auto* skin = b.geometry ? b.geometry->GetGeometryRuntimeData().skinInstance.get() : nullptr;
			const auto base = out.size();
			out.resize(base + b.bind.size());
			if (!skin) return;
			std::vector<RE::NiTransform> mats;
			std::vector<bool>            valid;
			BoneMatrices(skin, b.numBones, mats, valid);
			for (std::size_t v = 0; v < b.bind.size(); ++v) {
				NiPoint3 p{};
				float    wsum = 0.0f;
				for (int k = 0; k < 4; ++k) {
					const float w = b.weights[v][k];
					if (w <= 0.0f) continue;
					const auto bone = b.bones[v][k];
					if (!valid[bone]) continue;
					p += (mats[bone] * b.bind[v]) * w;
					wsum += w;
				}
				if (wsum > 1e-5f) p = p / wsum;
				out[base + v] = { p.x, p.y, p.z, 1.0f };
			}
		}

		void RebuildStatic()
		{
			++g_generation;
			g_tris.clear();
			g_adjStart.clear();
			g_adjList.clear();
			std::uint32_t vOff = 0, tOff = 0;
			for (const auto& b : g_bodies) {
				for (const auto& t : b.tris) g_tris.insert(g_tris.end(), { t[0] + vOff, t[1] + vOff, t[2] + vOff, 0u });
				const auto listBase = static_cast<std::uint32_t>(g_adjList.size());
				for (std::size_t v = 0; v < b.bind.size(); ++v) g_adjStart.push_back(b.adjStart[v] + listBase);
				for (auto t : b.adjList) g_adjList.push_back(t + tOff);
				vOff += static_cast<std::uint32_t>(b.bind.size());
				tOff += static_cast<std::uint32_t>(b.tris.size());
			}
			g_adjStart.push_back(static_cast<std::uint32_t>(g_adjList.size()));
		}
	}

	void Update(const std::vector<RE::FormID>& a_actors)
	{
		++g_frame;
		bool changed = false;

		for (auto id : a_actors) {
			auto* actor = RE::TESForm::LookupByID<RE::Actor>(id);
			auto* root = actor ? actor->Get3D(false) : nullptr;
			if (!root) continue;
			for (auto* geo : FindSkinShapes(root)) {
				auto*       skin = geo->GetGeometryRuntimeData().skinInstance.get();
				auto*       part = skin ? skin->skinPartition.get() : nullptr;
				const auto* raw = part && part->numPartitions && part->partitions[0].buffData ? part->partitions[0].buffData->rawVertexData : nullptr;
				const auto  count = part ? part->vertexCount : 0u;

				const std::string node = geo->name.c_str() ? geo->name.c_str() : "";
				// Same object, or a rebuilt copy of it (same actor and node name).
				auto it = std::find_if(g_bodies.begin(), g_bodies.end(), [&](const Body& b) { return b.geometry.get() == geo; });
				if (it == g_bodies.end())
					it = std::find_if(g_bodies.begin(), g_bodies.end(), [&](const Body& b) { return b.actor == id && b.node == node; });

				if (it != g_bodies.end() && it->geometry.get() == geo && it->actor == id && it->raw == raw && it->sourceVertices == count) {
					it->lastSeen = g_frame;
					continue;
				}
				if (it == g_bodies.end() && static_cast<int>(g_bodies.size()) >= kMaxBodies) continue;
				const bool knownBad = std::any_of(g_rejected.begin(), g_rejected.end(),
					[&](const Rejected& r) { return r.geometry == geo && r.raw == raw && r.count == count; });
				if (knownBad) continue;

				// Morph and physics mods rebuild a body's vertex data during scenes (often every second
				// or two). If the triangles are unchanged, refresh it in place: the triangle numbering
				// stays valid, so fluid attached to it doesn't have to be re-placed (which showed as
				// flicker). Only a genuinely different mesh changes the mesh set.
				const bool refresh = it != g_bodies.end();
				Body       fresh;
				fresh.actor = id;
				fresh.node = node;
				const auto name = fmt::format("{} '{}'", actor->GetName(), node.empty() ? "?" : node.c_str());
				if (!Load(fresh, geo, name.c_str(), refresh)) {
					if (g_rejected.size() > 256) g_rejected.erase(g_rejected.begin());
					g_rejected.push_back({ geo, raw, count });
					continue;
				}
				fresh.lastSeen = g_frame;
				if (!refresh) {
					g_bodies.push_back(std::move(fresh));
					changed = true;
					continue;
				}
				const bool sameLayout = fresh.bind.size() == it->bind.size() && fresh.tris == it->tris;
				fresh.refreshes = it->refreshes + 1;
				if (!sameLayout) {
					logs::info("Mesh: {} changed shape ({} -> {} vertices); re-placing fluid on it", name, it->bind.size(), fresh.bind.size());
					changed = true;
				} else if (fresh.refreshes == 1 || fresh.refreshes % 100 == 0) {
					logs::info("Mesh: {} rebuilt by the game {} time(s); updated in place", name, fresh.refreshes);
				}
				*it = std::move(fresh);
			}
		}

		const auto before = g_bodies.size();
		std::erase_if(g_bodies, [](const Body& b) { return g_frame - b.lastSeen > kStaleFrames; });
		changed = changed || g_bodies.size() != before;
		if (changed) RebuildStatic();

		g_skinned.clear();
		g_info.clear();
		std::uint32_t vOff = 0, tOff = 0;
		for (auto& b : g_bodies) {
			Skin(b, g_skinned);
			BodyInfo info{};
			info.vertexOffset = vOff;
			info.vertexCount = static_cast<std::uint32_t>(b.bind.size());
			info.triOffset = tOff;
			info.triCount = static_cast<std::uint32_t>(b.tris.size());
			const auto at = std::find(a_actors.begin(), a_actors.end(), b.actor);
			// Only bodies of actors with colliders this frame can be found by the simulation.
			info.actorIndex = (at != a_actors.end() && g_frame - b.lastSeen == 0) ? static_cast<std::int32_t>(at - a_actors.begin()) : -1;
			g_info.push_back(info);
			vOff += info.vertexCount;
			tOff += info.triCount;
		}
		g_status = fmt::format("Mesh: {} mesh{} ({} vertices)", g_bodies.size(), g_bodies.size() == 1 ? "" : "es", vOff);
	}

	void Clear()
	{
		if (g_bodies.empty()) return;
		g_bodies.clear();
		RebuildStatic();
		g_skinned.clear();
		g_info.clear();
	}

	const std::vector<Float4>&        Skinned() { return g_skinned; }
	const std::vector<std::uint32_t>& Triangles() { return g_tris; }
	const std::vector<std::uint32_t>& AdjStart() { return g_adjStart; }
	const std::vector<std::uint32_t>& AdjList() { return g_adjList; }
	const std::vector<BodyInfo>&      Bodies() { return g_info; }
	std::uint64_t                     Generation() { return g_generation; }
	const char*                       Status() { return g_status.c_str(); }

	void DebugEdges(std::vector<std::pair<NiPoint3, NiPoint3>>& a_out, int a_maxEdges)
	{
		if (g_tris.empty() || g_skinned.empty()) return;
		const std::size_t triCount = g_tris.size() / 4;
		const std::size_t step = std::max<std::size_t>(1, triCount / static_cast<std::size_t>(std::max(a_maxEdges, 1)));
		for (std::size_t t = 0; t < triCount; t += step) {
			const auto a = g_tris[t * 4], b = g_tris[t * 4 + 1];
			if (a >= g_skinned.size() || b >= g_skinned.size()) continue;
			a_out.push_back({ { g_skinned[a].x, g_skinned[a].y, g_skinned[a].z }, { g_skinned[b].x, g_skinned[b].y, g_skinned[b].z } });
		}
	}
}
