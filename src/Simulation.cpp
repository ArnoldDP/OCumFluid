#include "Simulation.h"

#include "BodyMesh.h"
#include "GpuSim.h"
#include "Settings.h"

#include <cmath>
#include <deque>
#include <numbers>
#include <random>
#include <unordered_map>

namespace Simulation
{
	namespace
	{
		using RE::NiPoint3;

		constexpr float kGameGravity = 686.0f;   // 9.81 m/s^2 in game units (1 u ~ 1.43 cm)
		constexpr float kFreeLifetime = 8.0f;    // airborne particles that never land expire
		constexpr float kActorRange = 400.0f;    // actors this close to an emitter or particle collide

		// Skeleton capsules: bone A -> bone B with a radius. An empty B makes a sphere at A.
		struct BoneCapsule
		{
			const char* a;
			const char* b;
			float       radius;
		};
		constexpr BoneCapsule kCapsules[] = {
			{ "NPC Pelvis [Pelv]", "NPC Spine [Spn0]", 9.0f },
			{ "NPC Spine [Spn0]", "NPC Spine1 [Spn1]", 8.5f },
			{ "NPC Spine1 [Spn1]", "NPC Spine2 [Spn2]", 8.5f },
			{ "NPC Spine2 [Spn2]", "NPC Neck [Neck]", 7.5f },
			{ "NPC Neck [Neck]", "NPC Head [Head]", 3.5f },
			{ "NPC Head [Head]", nullptr, 8.0f },
			{ "NPC L Thigh [LThg]", "NPC L Calf [LClf]", 6.0f },
			{ "NPC R Thigh [RThg]", "NPC R Calf [RClf]", 6.0f },
			{ "NPC L Calf [LClf]", "NPC L Foot [Lft ]", 4.0f },
			{ "NPC R Calf [RClf]", "NPC R Foot [Rft ]", 4.0f },
			{ "NPC L UpperArm [LUar]", "NPC L Forearm [LLar]", 3.5f },
			{ "NPC R UpperArm [RUar]", "NPC R Forearm [RLar]", 3.5f },
			{ "NPC L Forearm [LLar]", "NPC L Hand [LHnd]", 2.8f },
			{ "NPC R Forearm [RLar]", "NPC R Hand [RHnd]", 2.8f },
		};
		constexpr int kCapsuleCount = static_cast<int>(std::size(kCapsules));

		struct Collider
		{
			RE::FormID     actor{ 0 };
			int            slot{ 0 };
			NiPoint3       a, b;
			float          radius{ 0 };
			RE::NiTransform frame;  // world transform of bone A, for sticking
		};

		struct Particle
		{
			NiPoint3   pos, prev, vel;
			float      age{ 0 };
			int        profile{ 0 };
			bool       stuck{ false };
			RE::FormID stuckActor{ 0 };
			int        stuckSlot{ -1 };  // -1 with stuck = resting on the ground
			NiPoint3   local;            // offset in bone space while stuck
		};

		struct Emitter
		{
			RE::ObjectRefHandle actor;
			EmitKind            kind{ EmitKind::kMale };
			float               amount{ 1.0f };
			float               t{ 0 };
			float               carry{ 0 };  // fractional particles owed
			NiPoint3            lastOrigin;  // for the nozzle's own velocity
			bool                hasLast{ false };
		};

		struct Pending
		{
			RE::ObjectRefHandle actor;
			EmitKind            kind;
			float               amount;
		};

		std::mutex           g_pendingLock;
		std::vector<Pending> g_pending;
		std::atomic<bool>    g_clearRequested{ false };

		std::vector<Particle> g_particles;
		std::vector<Emitter>  g_emitters;
		std::vector<Collider> g_colliders;
		std::mt19937          g_rng{ 0xC0FFEEu };

		// GPU backend: spawns for this frame, stable collider slots (so stuck particles keep
		// following the same bone), and recent emission points for choosing nearby actors.
		std::vector<GpuSim::SpawnIn> g_spawns;
		struct ColliderSlot
		{
			RE::FormID actor{ 0 };
			int        capsule{ -1 };
			int        lastFrame{ -1000 };
		};
		std::array<ColliderSlot, GpuSim::kMaxColliders> g_slots;
		std::array<NiPoint3, GpuSim::kMaxColliders>     g_slotPos{};  // last frame's bone position
		std::array<NiPoint3, GpuSim::kMaxColliders>     g_slotVel{};
		GpuSim::Collider                                g_gpuColliders[GpuSim::kMaxColliders]{};
		int                                             g_slotFrame{ 0 };
		std::deque<std::pair<NiPoint3, float>>          g_activity;
		std::vector<RE::FormID>                         g_frameActors;  // collider actor index -> form
		float                                           g_clock{ 0.0f };

		std::mutex             g_snapLock;
		std::vector<DrawPoint> g_snapPoints;
		std::vector<DrawLine>  g_snapLines;
		FrameInfo              g_snapFrame;
		Stats                  g_stats;

		float Rand01() { return std::uniform_real_distribution<float>(0.0f, 1.0f)(g_rng); }

		NiPoint3 Column(const RE::NiMatrix3& m, int c) { return { m.entry[0][c], m.entry[1][c], m.entry[2][c] }; }

		NiPoint3 Normalized(NiPoint3 v)
		{
			const float len = v.Length();
			return len > 1e-6f ? v / len : NiPoint3{ 0, 0, 1 };
		}

		// Duration, total particles at amount 1, and profile for each emission kind.
		struct KindInfo
		{
			float duration;
			float particles;
			int   profile;
			const char* const* nodes;
		};
		constexpr const char* kMaleNodes[] = { "Urethra", "NPC Genitals06 [Gen06]", "NPC Pelvis [Pelv]", nullptr };
		constexpr const char* kFemaleNodes[] = { "NPC Genitals02 [Gen02]", "NPC Pelvis [Pelv]", nullptr };

		KindInfo Info(EmitKind k)
		{
			switch (k) {
			case EmitKind::kMale:        return { 2.4f, 320.0f, 0, kMaleNodes };
			case EmitKind::kSquirtSpurt: return { 0.6f, 120.0f, 1, kFemaleNodes };
			default:                     return { 1.8f, 140.0f, 1, kFemaleNodes };
			}
		}

		// 0..1 strength over the emission's life. Male: four decaying pulses.
		float Envelope(EmitKind k, float t, float duration)
		{
			if (t >= duration) return 0.0f;
			switch (k) {
			case EmitKind::kMale:
				{
					const float period = duration / 4.0f;
					const int   pulse = static_cast<int>(t / period);
					const float phase = std::fmod(t, period) / period;
					const float s = std::sin(std::numbers::pi_v<float> * std::min(phase / 0.45f, 1.0f));
					return (1.0f - 0.2f * pulse) * s * s;
				}
			case EmitKind::kSquirtSpurt:
				return 1.0f - t / duration;
			default:
				return 0.5f + 0.2f * std::sin(t * 9.0f);
			}
		}

		RE::NiAVObject* FindEmitNode(RE::NiAVObject* root, const char* const* names)
		{
			for (auto n = names; *n; ++n) {
				if (auto* obj = root->GetObjectByName(RE::BSFixedString(*n))) return obj;
			}
			return nullptr;
		}

		void BuildColliders(const std::vector<NiPoint3>& centres)
		{
			g_colliders.clear();
			std::vector<RE::Actor*> actors;
			auto consider = [&](RE::Actor* a) {
				if (!a || !a->Get3D()) return;
				const auto p = a->GetPosition();
				for (const auto& c : centres) {
					if (p.GetDistance(c) < kActorRange) {
						actors.push_back(a);
						return;
					}
				}
			};
			consider(RE::PlayerCharacter::GetSingleton());
			if (auto* pl = RE::ProcessLists::GetSingleton()) {
				for (auto& h : pl->highActorHandles) {
					if (auto a = h.get()) consider(a.get());
				}
			}
			for (auto* actor : actors) {
				auto* root = actor->Get3D();
				const float scale = actor->GetScale();
				for (int i = 0; i < kCapsuleCount; ++i) {
					auto* na = root->GetObjectByName(RE::BSFixedString(kCapsules[i].a));
					if (!na) continue;
					auto* nb = kCapsules[i].b ? root->GetObjectByName(RE::BSFixedString(kCapsules[i].b)) : nullptr;
					Collider c;
					c.actor = actor->GetFormID();
					c.slot = i;
					c.frame = na->world;
					c.a = na->world.translate;
					c.b = nb ? nb->world.translate : c.a;
					c.radius = kCapsules[i].radius * scale;
					g_colliders.push_back(c);
				}
			}
		}

		const Collider* FindCollider(RE::FormID actor, int slot)
		{
			for (const auto& c : g_colliders) {
				if (c.actor == actor && c.slot == slot) return &c;
			}
			return nullptr;
		}

		NiPoint3 ClosestOnSegment(const NiPoint3& p, const NiPoint3& a, const NiPoint3& b)
		{
			const NiPoint3 ab = b - a;
			const float    len2 = ab.SqrLength();
			const float    t = len2 > 1e-6f ? std::clamp((p - a).Dot(ab) / len2, 0.0f, 1.0f) : 0.0f;
			return a + ab * t;
		}

		void Stick(Particle& p, const Collider& c)
		{
			p.stuck = true;
			p.stuckActor = c.actor;
			p.stuckSlot = c.slot;
			const auto& f = c.frame;
			p.local = (f.rotate.Transpose() * (p.pos - f.translate)) / std::max(f.scale, 1e-4f);
			p.vel = {};
		}

		void Emit(const Settings::Data& s, float dt, bool gpu)
		{
			const int cap = gpu ? INT_MAX : s.maxParticles;
			for (auto it = g_emitters.begin(); it != g_emitters.end();) {
				auto&      e = *it;
				const auto info = Info(e.kind);
				auto       ref = e.actor.get();
				auto*      root = ref ? ref->Get3D() : nullptr;
				if (!root || e.t >= info.duration) {
					it = g_emitters.erase(it);
					continue;
				}
				auto* node = FindEmitNode(root, info.nodes);
				if (!node) {
					it = g_emitters.erase(it);
					continue;
				}
				const float env = Envelope(e.kind, e.t, info.duration);
				const int   profile = std::min(info.profile, static_cast<int>(s.profiles.size()) - 1);
				// Same fluid volume regardless of particle size: smaller GPU particles, more of them.
				float volume = 1.0f;
				if (gpu) {
					const float ratio = s.profiles[profile].particleRadius / std::max(s.gpuParticleRadius, 0.05f);
					volume = ratio * ratio * ratio;
				}
				const float rate = info.particles * volume * e.amount * s.pulseVolume / info.duration * 2.0f;
				e.carry += rate * env * dt;
				e.t += dt;

				const NiPoint3 origin = node->world.translate;
				if (env > 0.01f) g_activity.emplace_back(origin, g_clock);
				// The nozzle's own motion (thrusts, pull-outs) is carried by the fluid it releases.
				NiPoint3 nozzleVel{};
				if (e.hasLast && dt > 0.0f) {
					nozzleVel = (origin - e.lastOrigin) / dt;
					const float sp = nozzleVel.Length();
					if (sp > 1500.0f) nozzleVel = nozzleVel * (1500.0f / sp);  // teleports and snaps
				}
				e.lastOrigin = origin;
				e.hasLast = true;
				nozzleVel = nozzleVel * s.inheritVelocity;
				const NiPoint3 axis = Normalized(Column(node->world.rotate, 1));
				const NiPoint3 side = Normalized(axis.Cross(std::abs(axis.z) < 0.9f ? NiPoint3{ 0, 0, 1 } : NiPoint3{ 1, 0, 0 }));
				const NiPoint3 up = axis.Cross(side);
				const float    spread = s.emitSpread * std::numbers::pi_v<float> / 180.0f;

				// GPU: start new fluid near rest density. The stream's cross-section follows from the
				// volume flow (particles/s x particle volume) over the exit speed.
				float nozzle = 0.0f;
				if (gpu) {
					const float pr = std::max(s.gpuParticleRadius, 0.05f);
					const float flow = rate * env * 8.0f * pr * pr * pr;
					const float area = flow / std::max(s.emitSpeed * (0.55f + 0.45f * env), 1.0f);
					nozzle = std::clamp(std::sqrt(area / std::numbers::pi_v<float>), pr, pr * 6.0f);
				}

				while (e.carry >= 1.0f && static_cast<int>(g_particles.size()) < cap && g_spawns.size() < 16384) {
					e.carry -= 1.0f;
					const float ang = Rand01() * 2.0f * std::numbers::pi_v<float>;
					const float off = std::tan(spread) * std::sqrt(Rand01());
					const NiPoint3 dir = Normalized(axis + side * (std::cos(ang) * off) + up * (std::sin(ang) * off));
					const float speed = s.emitSpeed * (0.55f + 0.45f * env) * (0.95f + 0.1f * Rand01());

					NiPoint3 pos = origin + dir * (Rand01() * speed * dt);  // spread over the frame, no clumping
					if (gpu) {
						const float a2 = Rand01() * 2.0f * std::numbers::pi_v<float>;
						const float r2 = nozzle * std::sqrt(Rand01());
						pos += side * (std::cos(a2) * r2) + up * (std::sin(a2) * r2);
					}
					const NiPoint3 vel = dir * speed + nozzleVel;
					if (gpu) {
						g_spawns.push_back({ { pos.x, pos.y, pos.z }, static_cast<std::uint32_t>(profile), { vel.x, vel.y, vel.z }, 0 });
						continue;
					}
					Particle p;
					p.pos = pos;
					p.prev = pos;
					p.vel = vel;
					p.profile = profile;
					g_particles.push_back(p);
				}
				if (static_cast<int>(g_particles.size()) >= cap) e.carry = 0.0f;
				++it;
			}
		}

		std::int64_t CellKey(int x, int y, int z)
		{
			return (static_cast<std::int64_t>(x & 0x1FFFFF) << 42) | (static_cast<std::int64_t>(y & 0x1FFFFF) << 21) | (z & 0x1FFFFF);
		}

		void Step(const Settings::Data& s, float dt, float floorZ)
		{
			const auto& profiles = s.profiles;
			const NiPoint3 g{ 0, 0, -kGameGravity * s.gravity };
			const float drag = std::clamp(1.0f - s.airDrag * dt * 10.0f, 0.0f, 1.0f);

			// 1. Predict free particles; carry stuck ones along with their bone and let them creep.
			for (auto& p : g_particles) {
				const auto& pr = profiles[p.profile];
				p.prev = p.pos;
				if (p.stuck) {
					if (p.stuckSlot < 0) continue;
					const Collider* c = FindCollider(p.stuckActor, p.stuckSlot);
					if (!c) {
						p.stuck = false;  // actor out of range or unloaded: let it fall
						continue;
					}
					const auto& f = c->frame;
					p.pos = f.translate + (f.rotate * p.local) * f.scale;
					// Drip: thin fluid slides down the body, thick fluid stays put.
					const NiPoint3 slide = g * (dt * dt * (1.0f - pr.viscosity) * 0.6f);
					p.pos += slide;
					p.local = (f.rotate.Transpose() * (p.pos - f.translate)) / std::max(f.scale, 1e-4f);
					p.prev = p.pos;
					continue;
				}
				p.vel += g * dt;
				p.vel *= drag;
				p.pos += p.vel * dt;
			}

			// 2. Neighbour grid over free particles.
			float maxR = 0.0f;
			for (const auto& pr : profiles) maxR = std::max(maxR, pr.particleRadius);
			const float h = maxR * 4.0f;  // interaction radius
			const float inv = 1.0f / h;
			std::unordered_map<std::int64_t, std::vector<int>> grid;
			grid.reserve(g_particles.size());
			for (int i = 0; i < static_cast<int>(g_particles.size()); ++i) {
				const auto& p = g_particles[i];
				grid[CellKey(static_cast<int>(std::floor(p.pos.x * inv)), static_cast<int>(std::floor(p.pos.y * inv)),
					static_cast<int>(std::floor(p.pos.z * inv)))].push_back(i);
			}
			auto forNeighbours = [&](int i, auto&& fn) {
				const auto& p = g_particles[i];
				const int cx = static_cast<int>(std::floor(p.pos.x * inv));
				const int cy = static_cast<int>(std::floor(p.pos.y * inv));
				const int cz = static_cast<int>(std::floor(p.pos.z * inv));
				for (int dx = -1; dx <= 1; ++dx)
					for (int dy = -1; dy <= 1; ++dy)
						for (int dz = -1; dz <= 1; ++dz) {
							auto it = grid.find(CellKey(cx + dx, cy + dy, cz + dz));
							if (it == grid.end()) continue;
							for (int j : it->second)
								if (j != i) fn(j);
						}
			};

			// 3. Constraint iterations: separation, cohesion, collision.
			for (int iter = 0; iter < s.solverIterations; ++iter) {
				for (int i = 0; i < static_cast<int>(g_particles.size()); ++i) {
					auto& p = g_particles[i];
					if (p.stuck) continue;
					const auto& pr = profiles[p.profile];

					forNeighbours(i, [&](int j) {
						const auto& q = g_particles[j];
						const NiPoint3 d = p.pos - q.pos;
						const float dist = d.Length();
						const float rest = pr.particleRadius + profiles[q.profile].particleRadius;
						if (dist < 1e-5f || dist > h) return;
						const NiPoint3 n = d / dist;
						if (dist < rest) {
							// Overlap: push apart (stuck neighbours act as fixed).
							p.pos += n * ((rest - dist) * (q.stuck ? 1.0f : 0.5f));
						} else {
							// Cohesion: weak pull toward neighbours within h.
							const float w = 1.0f - (dist - rest) / (h - rest);
							p.pos -= n * ((dist - rest) * pr.cohesion * 0.08f * w);
						}
					});

					for (const auto& c : g_colliders) {
						const NiPoint3 cp = ClosestOnSegment(p.pos, c.a, c.b);
						const NiPoint3 d = p.pos - cp;
						const float dist = d.Length();
						const float minD = c.radius + pr.particleRadius;
						if (dist >= minD) continue;
						const NiPoint3 n = dist > 1e-5f ? d / dist : NiPoint3{ 0, 0, 1 };
						p.pos = cp + n * minD;
						// Adhesion: stick with a probability set by the profile, more likely when slow.
						const float speed = (p.pos - p.prev).Length() / dt;
						const float chance = pr.adhesion * std::clamp(1.2f - speed / 600.0f, 0.2f, 1.0f);
						if (Rand01() < chance) {
							Stick(p, c);
							break;
						}
					}

					if (!p.stuck && p.pos.z < floorZ + pr.particleRadius) {
						p.pos.z = floorZ + pr.particleRadius;
						if (Rand01() < 0.5f + 0.5f * pr.adhesion) {
							p.stuck = true;
							p.stuckSlot = -1;
							p.vel = {};
						}
					}
				}
			}

			// 4. Velocities from positions, then XSPH viscosity smoothing.
			for (auto& p : g_particles) {
				if (!p.stuck) p.vel = (p.pos - p.prev) / dt;
			}
			std::vector<NiPoint3> dv(g_particles.size());
			for (int i = 0; i < static_cast<int>(g_particles.size()); ++i) {
				auto& p = g_particles[i];
				if (p.stuck) continue;
				const float visc = profiles[p.profile].viscosity;
				NiPoint3 sum{};
				float    wsum = 0.0f;
				forNeighbours(i, [&](int j) {
					const auto& q = g_particles[j];
					const float dist = p.pos.GetDistance(q.pos);
					if (dist > h) return;
					const float w = 1.0f - dist / h;
					sum += (q.vel - p.vel) * w;
					wsum += w;
				});
				if (wsum > 0.0f) dv[i] = sum * (visc * 0.5f / wsum);
			}
			for (int i = 0; i < static_cast<int>(g_particles.size()); ++i) g_particles[i].vel += dv[i];
		}

		std::uint32_t PackColor(const Settings::FluidProfile& pr, float alphaScale)
		{
			auto b = [](float v) { return static_cast<std::uint32_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); };
			return b(pr.color[0]) | (b(pr.color[1]) << 8) | (b(pr.color[2]) << 16) | (b(pr.opacity * alphaScale) << 24);
		}

		// Maps this frame's capsules onto stable slots and fills the GPU collider table.
		int BuildGpuColliders(float dt)
		{
			++g_slotFrame;
			int                     highest = 0;
			auto& actors = g_frameActors;  // small per-frame index per actor, for transfer and meshes
			actors.clear();
			for (const auto& c : g_colliders) {
				int slot = -1, freeSlot = -1;
				for (int i = 0; i < GpuSim::kMaxColliders; ++i) {
					if (g_slots[i].actor == c.actor && g_slots[i].capsule == c.slot) {
						slot = i;
						break;
					}
					// Reuse only slots idle long enough that nothing can still be stuck to them.
					if (freeSlot < 0 && (g_slots[i].actor == 0 || g_slotFrame - g_slots[i].lastFrame > 30)) freeSlot = i;
				}
				if (slot < 0) slot = freeSlot;
				if (slot < 0) continue;
				const bool continuing = g_slots[slot].actor == c.actor && g_slots[slot].capsule == c.slot && g_slots[slot].lastFrame == g_slotFrame - 1;
				g_slots[slot] = { c.actor, c.slot, g_slotFrame };

				// Bone velocity and acceleration from frame to frame (for fling and momentum).
				const NiPoint3 pos = c.frame.translate;
				NiPoint3       vel{}, acc{};
				if (continuing && dt > 0.0f) {
					vel = (pos - g_slotPos[slot]) / dt;
					if (vel.Length() > 2000.0f) vel = {};  // teleport, not motion
					acc = (vel - g_slotVel[slot]) / dt;
					const float am = acc.Length();
					if (am > 40000.0f) acc = acc * (40000.0f / am);
				}
				g_slotPos[slot] = pos;
				g_slotVel[slot] = vel;
				auto actorIt = std::find(actors.begin(), actors.end(), c.actor);
				if (actorIt == actors.end()) actorIt = actors.insert(actors.end(), c.actor);

				auto& g = g_gpuColliders[slot];
				g.a[0] = c.a.x, g.a[1] = c.a.y, g.a[2] = c.a.z;
				g.b[0] = c.b.x, g.b[1] = c.b.y, g.b[2] = c.b.z;
				g.radius = c.radius;
				g.valid = 1.0f;
				float*      rows[3]{ g.r0, g.r1, g.r2 };
				const float velc[3]{ vel.x, vel.y, vel.z };
				for (int r = 0; r < 3; ++r) {
					for (int k = 0; k < 3; ++k) rows[r][k] = c.frame.rotate.entry[r][k];
					rows[r][3] = velc[r];
				}
				g.acc[0] = acc.x, g.acc[1] = acc.y, g.acc[2] = acc.z;
				g.acc[3] = static_cast<float>(actorIt - actors.begin());
				g.ts[0] = c.frame.translate.x, g.ts[1] = c.frame.translate.y, g.ts[2] = c.frame.translate.z;
				g.ts[3] = c.frame.scale;
			}
			for (int i = 0; i < GpuSim::kMaxColliders; ++i) {
				if (g_slots[i].lastFrame != g_slotFrame) g_gpuColliders[i].valid = 0.0f;
				if (g_slots[i].actor != 0) highest = i + 1;
			}
			return highest;
		}

		// Symmetric 3x3 eigen-decomposition (cyclic Jacobi). Columns of v are eigenvectors.
		void Eigen3(float a[3][3], float val[3], float v[3][3])
		{
			for (int i = 0; i < 3; ++i)
				for (int j = 0; j < 3; ++j) v[i][j] = i == j ? 1.0f : 0.0f;
			for (int sweep = 0; sweep < 8; ++sweep) {
				for (int p = 0; p < 2; ++p) {
					for (int q = p + 1; q < 3; ++q) {
						if (std::abs(a[p][q]) < 1e-9f) continue;
						const float theta = (a[q][q] - a[p][p]) / (2.0f * a[p][q]);
						const float t = (theta >= 0 ? 1.0f : -1.0f) / (std::abs(theta) + std::sqrt(theta * theta + 1.0f));
						const float c = 1.0f / std::sqrt(t * t + 1.0f), sn = t * c;
						for (int k = 0; k < 3; ++k) {
							const float akp = a[k][p], akq = a[k][q];
							a[k][p] = c * akp - sn * akq;
							a[k][q] = sn * akp + c * akq;
						}
						for (int k = 0; k < 3; ++k) {
							const float apk = a[p][k], aqk = a[q][k];
							a[p][k] = c * apk - sn * aqk;
							a[q][k] = sn * apk + c * aqk;
						}
						for (int k = 0; k < 3; ++k) {
							const float vkp = v[k][p], vkq = v[k][q];
							v[k][p] = c * vkp - sn * vkq;
							v[k][q] = sn * vkp + c * vkq;
						}
					}
				}
			}
			for (int i = 0; i < 3; ++i) val[i] = a[i][i];
		}

		// Camera basis in world space (right, up, forward), sign-checked against the engine's
		// own projection so view space matches what the renderer's projection expects.
		struct ViewBasis
		{
			NiPoint3 pos, right, up, fwd;
		};

		// Axis signs of the camera's world rotation, as kept. The sign check below compares the
		// camera's rotation with its projection matrix, two copies of its orientation that normally
		// agree. A scene camera that sets the rotation directly (OStim) can leave them briefly out of
		// step, and acting on a single disagreement mirrored the whole fluid for that frame (it
		// vanished). So a sign only changes after it has disagreed for many frames in a row.
		float          g_rightSign{ 1.0f }, g_upSign{ 1.0f };
		int            g_rightVotes{ 0 }, g_upVotes{ 0 };
		bool           g_signsKnown{ false };
		std::atomic_int g_signDisagreements{ 0 };
		std::uint64_t  g_signFrame{ ~0ull };
		std::uint64_t  g_tickCount{ 0 };

		ViewBasis g_renderCamera;
		bool      g_hasRenderCamera{ false };

		ViewBasis CameraBasis(RE::NiCamera* cam)
		{
			if (g_hasRenderCamera) return g_renderCamera;
			ViewBasis b;
			b.pos = cam->world.translate;
			b.fwd = Normalized(Column(cam->world.rotate, 0));
			const NiPoint3 up = Normalized(Column(cam->world.rotate, 1));
			const NiPoint3 right = Normalized(Column(cam->world.rotate, 2));

			if (g_signFrame != g_tickCount) {  // check once per frame
				g_signFrame = g_tickCount;
				float x, y, z;
				const bool  rOk = cam->WorldPtToScreenPt3(b.pos + b.fwd * 100.0f + right * 10.0f, x, y, z, 1e-5f);
				const float rSign = x < 0.5f ? -1.0f : 1.0f;
				const bool  uOk = cam->WorldPtToScreenPt3(b.pos + b.fwd * 100.0f + up * 10.0f, x, y, z, 1e-5f);
				const float uSign = y < 0.5f ? -1.0f : 1.0f;
				if (!g_signsKnown && rOk && uOk) {
					g_rightSign = rSign;
					g_upSign = uSign;
					g_signsKnown = true;
				} else if (g_signsKnown) {
					constexpr int kVotes = 30;
					if (rOk && rSign != g_rightSign) {
						++g_signDisagreements;
						if (++g_rightVotes >= kVotes) {
							g_rightSign = rSign;
							g_rightVotes = 0;
						}
					} else {
						g_rightVotes = 0;
					}
					if (uOk && uSign != g_upSign) {
						++g_signDisagreements;
						if (++g_upVotes >= kVotes) {
							g_upSign = uSign;
							g_upVotes = 0;
						}
					} else {
						g_upVotes = 0;
					}
				}
			}
			b.right = right * g_rightSign;
			b.up = up * g_upSign;
			return b;
		}

		// Anisotropic splats (Yu & Turk 2013): each particle becomes an ellipsoid shaped by the
		// weighted covariance of its neighbours, so streams render as strands and pools as sheets.
		void Snapshot(const Settings::Data& s)
		{
			std::vector<DrawPoint> pts;
			std::vector<DrawLine>  lines;
			Stats                  st;
			st.emitters = static_cast<int>(g_emitters.size());
			st.colliders = static_cast<int>(g_colliders.size());
			if (s.simBackend == 1) {
				GpuSim::Counts(st.free, st.stuck);
			} else {
				for (const auto& p : g_particles) (p.stuck ? st.stuck : st.free)++;
			}

			auto*     cam = RE::Main::WorldRootCamera();
			ViewBasis vb{};
			if (cam) vb = CameraBasis(cam);
			if (cam && !g_particles.empty()) {

				float maxR = 0.0f;
				for (const auto& pr : s.profiles) maxR = std::max(maxR, pr.particleRadius);
				const float h = maxR * 4.0f;
				const float inv = 1.0f / h;
				std::unordered_map<std::int64_t, std::vector<int>> grid;
				grid.reserve(g_particles.size());
				auto cellOf = [&](const NiPoint3& p, int& cx, int& cy, int& cz) {
					cx = static_cast<int>(std::floor(p.x * inv));
					cy = static_cast<int>(std::floor(p.y * inv));
					cz = static_cast<int>(std::floor(p.z * inv));
				};
				for (int i = 0; i < static_cast<int>(g_particles.size()); ++i) {
					int cx, cy, cz;
					cellOf(g_particles[i].pos, cx, cy, cz);
					grid[CellKey(cx, cy, cz)].push_back(i);
				}

				pts.reserve(g_particles.size());
				std::vector<std::pair<int, float>> nb;
				for (int i = 0; i < static_cast<int>(g_particles.size()); ++i) {
					const auto& p = g_particles[i];
					const auto& pr = s.profiles[p.profile];
					const float r = pr.particleRadius * s.renderRadiusScale;

					nb.clear();
					int cx, cy, cz;
					cellOf(p.pos, cx, cy, cz);
					for (int dx = -1; dx <= 1; ++dx)
						for (int dy = -1; dy <= 1; ++dy)
							for (int dz = -1; dz <= 1; ++dz) {
								auto it = grid.find(CellKey(cx + dx, cy + dy, cz + dz));
								if (it == grid.end()) continue;
								for (int j : it->second) {
									const float d = p.pos.GetDistance(g_particles[j].pos);
									if (d < h) {
										const float q = d / h;
										nb.emplace_back(j, 1.0f - q * q * q);
									}
								}
							}

					NiPoint3 mean{};
					float    wsum = 0.0f;
					for (auto [j, w] : nb) {
						mean += g_particles[j].pos * w;
						wsum += w;
					}
					mean = wsum > 0.0f ? mean / wsum : p.pos;
					const NiPoint3 centre = nb.size() > 2 ? p.pos * 0.1f + mean * 0.9f : p.pos;  // Laplacian smoothing

					NiPoint3 axis[3]{ { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
					float    scale[3]{ r, r, r };
					if (nb.size() >= 5) {
						float c[3][3]{};
						for (auto [j, w] : nb) {
							const NiPoint3 d = g_particles[j].pos - mean;
							const float    dv[3]{ d.x, d.y, d.z };
							for (int a = 0; a < 3; ++a)
								for (int b = 0; b < 3; ++b) c[a][b] += w * dv[a] * dv[b];
						}
						for (auto& row : c)
							for (float& e : row) e /= wsum;
						float val[3], vec[3][3];
						Eigen3(c, val, vec);
						float len[3];
						float top = 0.0f;
						for (int k = 0; k < 3; ++k) {
							len[k] = std::sqrt(std::max(val[k], 0.0f));
							top = std::max(top, len[k]);
						}
						if (top > 1e-5f) {
							// Volume-preserving stretch, capped at maxStretch : 1 and blended by stretchAmount.
							const float ratio = std::max(s.maxStretch, 1.0f);
							for (int k = 0; k < 3; ++k) len[k] = std::max(len[k], top / ratio);
							const float g = std::cbrt(len[0] * len[1] * len[2]);
							const float lo = r * std::pow(ratio, -1.0f / 3.0f) * 0.9f;
							const float hi = r * std::pow(ratio, 2.0f / 3.0f) * 1.1f;
							for (int k = 0; k < 3; ++k) {
								axis[k] = { vec[0][k], vec[1][k], vec[2][k] };
								const float shaped = std::clamp(r * len[k] / g, lo, hi);
								scale[k] = r + (shaped - r) * std::clamp(s.stretchAmount, 0.0f, 1.0f);
							}
						}
					} else if (!p.stuck) {
						// Sparse airborne droplet: stretch along velocity, preserving volume.
						const float speed = p.vel.Length();
						if (speed > 1.0f) {
							const float k = std::min(1.0f + speed * 0.003f * s.motionStretch, 1.0f + 1.5f * s.motionStretch);
							axis[0] = p.vel / speed;
							axis[1] = Normalized(axis[0].Cross(std::abs(axis[0].z) < 0.9f ? NiPoint3{ 0, 0, 1 } : NiPoint3{ 1, 0, 0 }));
							axis[2] = axis[0].Cross(axis[1]);
							scale[0] = r * k;
							scale[1] = scale[2] = r / std::sqrt(k);
						}
					}

					const NiPoint3 rel = centre - vb.pos;
					const float    vz = rel.Dot(vb.fwd);
					const float    bound = std::max({ scale[0], scale[1], scale[2] });
					if (vz <= 2.0f) continue;  // behind or at the near plane

					DrawPoint dp{};
					dp.c[0] = rel.Dot(vb.right);
					dp.c[1] = rel.Dot(vb.up);
					dp.c[2] = vz;
					dp.bound = bound;
					float* rows[3]{ dp.i0, dp.i1, dp.i2 };
					for (int k = 0; k < 3; ++k) {
						rows[k][0] = axis[k].Dot(vb.right) / scale[k];
						rows[k][1] = axis[k].Dot(vb.up) / scale[k];
						rows[k][2] = axis[k].Dot(vb.fwd) / scale[k];
					}
					float fade = 1.0f;
					if (p.stuck) fade = std::clamp((s.residueLifetime - p.age) / 3.0f, 0.0f, 1.0f);
					dp.col = PackColor(pr, fade);
					dp.milk = pr.milkiness;
					pts.push_back(dp);
				}
			}

			if (cam && s.debugDraw && s.simBackend == 1 && s.meshAttach) {
				// Body meshes as the simulation sees them: should hug the skin exactly.
				std::vector<std::pair<NiPoint3, NiPoint3>> edges;
				BodyMesh::DebugEdges(edges, 1500);
				for (const auto& [a, b] : edges) {
					float x0, y0, x1, y1, z0, z1;
					if (cam->WorldPtToScreenPt3(a, x0, y0, z0, 1e-5f) && z0 > 0 && cam->WorldPtToScreenPt3(b, x1, y1, z1, 1e-5f) && z1 > 0)
						lines.push_back({ x0, y0, x1, y1 });
				}
			}
			if (cam && s.debugDraw) {
				auto project = [&](const NiPoint3& w, float& x, float& y) {
					float z = 0.0f;
					return cam->WorldPtToScreenPt3(w, x, y, z, 1e-5f) && z > 0.0f;
				};
				for (const auto& c : g_colliders) {
					float x0, y0, x1, y1;
					if (project(c.a, x0, y0) && project(c.b, x1, y1)) lines.push_back({ x0, y0, x1, y1 });
				}
			}

			std::scoped_lock l(g_snapLock);
			g_snapPoints = std::move(pts);
			g_snapLines = std::move(lines);
			FrameInfo frame;
			frame.valid = cam != nullptr;
			frame.gpu = s.simBackend == 1;
			{
				NiPoint3 focus = vb.pos + vb.fwd * 100.0f;
				if (!g_particles.empty()) {
					NiPoint3 sum{};
					for (const auto& p : g_particles) sum += p.pos;
					focus = sum / static_cast<float>(g_particles.size());
				} else if (!g_activity.empty()) {
					focus = g_activity.back().first;
				}
				frame.focus[0] = focus.x;
				frame.focus[1] = focus.y;
				frame.focus[2] = focus.z;
			}
			const NiPoint3* basis[4]{ &vb.pos, &vb.right, &vb.up, &vb.fwd };
			float*          out[4]{ frame.pos, frame.right, frame.up, frame.fwd };
			for (int k = 0; k < 4; ++k) {
				out[k][0] = basis[k]->x;
				out[k][1] = basis[k]->y;
				out[k][2] = basis[k]->z;
			}
			g_snapFrame = frame;
			g_stats = st;
		}
	}

	void QueueEmission(RE::TESObjectREFR* a_actor, EmitKind a_kind, float a_amount)
	{
		if (!a_actor) return;
		std::scoped_lock l(g_pendingLock);
		g_pending.push_back({ a_actor->GetHandle(), a_kind, a_amount });
	}

	void TestEmit(EmitKind a_kind)
	{
		QueueEmission(RE::PlayerCharacter::GetSingleton(), a_kind, 1.0f);
	}

	void Clear()
	{
		g_clearRequested = true;
		GpuSim::Clear();
	}

	const char* GpuStatus() { return GpuSim::Status(); }
	const char* MeshStatus() { return BodyMesh::Status(); }

	bool HasActivity()
	{
		if (!g_particles.empty() || !g_emitters.empty() || GpuSim::HasParticles()) return true;
		std::scoped_lock l(g_pendingLock);
		return !g_pending.empty();
	}

	int TakeCameraDisagreements() { return g_signDisagreements.exchange(0); }

	void SetRenderCamera(const float a_pos[3], const float a_right[3], const float a_up[3], const float a_fwd[3])
	{
		g_renderCamera.pos = { a_pos[0], a_pos[1], a_pos[2] };
		g_renderCamera.right = { a_right[0], a_right[1], a_right[2] };
		g_renderCamera.up = { a_up[0], a_up[1], a_up[2] };
		g_renderCamera.fwd = { a_fwd[0], a_fwd[1], a_fwd[2] };
		g_hasRenderCamera = true;
	}

	void Tick(float a_delta)
	{
		++g_tickCount;
		Settings::Data s;
		{
			std::scoped_lock l(Settings::Lock());
			s = Settings::Get();
		}
		if (s.profiles.empty()) return;

		if (g_clearRequested.exchange(false) || !s.enabled) {
			g_particles.clear();
			g_emitters.clear();
		}
		{
			std::scoped_lock l(g_pendingLock);
			if (s.enabled) {
				for (auto& p : g_pending) g_emitters.push_back({ p.actor, p.kind, std::clamp(p.amount, std::clamp(s.minVolume, 0.05f, 1.0f), 2.0f) });
			}
			g_pending.clear();
		}

		// Paused (diagnostic): no time passes and nothing is emitted, but the GPU still rebuilds the
		// drawn shapes for the current camera every frame.
		const float frame = s.pauseSimulation ? 0.0f : std::min(a_delta, 1.0f / 20.0f);  // hitches shouldn't explode the sim
		g_clock += frame;
		const bool gpu = s.simBackend == 1;
		if (gpu && !g_particles.empty()) g_particles.clear();  // switched backends

		// Floor: lowest foot of any colliding actor (good enough until we raycast havok).
		auto floorFromColliders = [] {
			float lowest = FLT_MAX;
			for (const auto& c : g_colliders) lowest = std::min({ lowest, c.a.z - c.radius, c.b.z - c.radius });
			return lowest < FLT_MAX ? lowest : -FLT_MAX;
		};

		if (gpu) {
			// Actors near current emitters and anywhere fluid was emitted recently.
			while (!g_activity.empty() && g_clock - g_activity.front().second > s.residueLifetime + 5.0f) g_activity.pop_front();
			std::vector<NiPoint3> centres;
			for (auto& e : g_emitters)
				if (auto r = e.actor.get()) centres.push_back(r->GetPosition());
			for (std::size_t i = 0; i < g_activity.size(); i += 16) centres.push_back(g_activity[i].first);
			if (!g_activity.empty()) centres.push_back(g_activity.back().first);

			g_spawns.clear();
			if (frame > 0.0f && !centres.empty()) {
				BuildColliders(centres);
				Emit(s, frame, true);
			} else if (centres.empty()) {
				g_colliders.clear();
			}
			const int colliderCount = BuildGpuColliders(frame);
			if (s.meshAttach) {
				BodyMesh::Update(g_frameActors);
			} else {
				BodyMesh::Clear();
			}

			if (auto* cam = RE::Main::WorldRootCamera(); cam && (GpuSim::HasParticles() || !g_spawns.empty())) {
				const auto        vb = CameraBasis(cam);
				GpuSim::StepInput in;
				in.dt = frame;
				in.spawns = &g_spawns;
				in.colliders = g_gpuColliders;
				in.colliderCount = colliderCount;
				in.floorZ = floorFromColliders();
				const NiPoint3* basis[4]{ &vb.pos, &vb.right, &vb.up, &vb.fwd };
				float*          out[4]{ in.camPos, in.camRight, in.camUp, in.camFwd };
				for (int k = 0; k < 4; ++k) {
					out[k][0] = basis[k]->x;
					out[k][1] = basis[k]->y;
					out[k][2] = basis[k]->z;
				}
				GpuSim::Step(s, in);
			}
		} else if (frame > 0.0f && (!g_particles.empty() || !g_emitters.empty())) {
			// Colliders come from actors near emitters and live particles.
			std::vector<NiPoint3> centres;
			for (auto& e : g_emitters)
				if (auto r = e.actor.get()) centres.push_back(r->GetPosition());
			for (std::size_t i = 0; i < g_particles.size(); i += 64) centres.push_back(g_particles[i].pos);
			BuildColliders(centres);
			const float floorZ = floorFromColliders();

			const int   sub = std::max(1, s.substeps);
			const float dt = frame / sub;
			for (int i = 0; i < sub; ++i) {
				Emit(s, dt, false);
				Step(s, dt, floorZ);
			}

			std::erase_if(g_particles, [&](Particle& p) {
				p.age += frame;
				return p.stuck ? p.age > s.residueLifetime : p.age > kFreeLifetime;
			});
		}

		Snapshot(s);
		g_hasRenderCamera = false;
	}

	Stats GetStats()
	{
		std::scoped_lock l(g_snapLock);
		return g_stats;
	}

	void GetDrawData(std::vector<DrawPoint>& a_points, std::vector<DrawLine>& a_lines, FrameInfo& a_frame)
	{
		std::scoped_lock l(g_snapLock);
		a_frame = g_snapFrame;
		a_points = g_snapPoints;
		a_lines = g_snapLines;
	}
}
