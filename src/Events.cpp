#include "Events.h"

#include "Simulation.h"

namespace Events
{
	namespace
	{
		std::mutex g_statusLock;
		Status     g_status;

		void Note(std::string_view what, bool scene, bool emit)
		{
			std::scoped_lock l(g_statusLock);
			if (scene) ++g_status.scenesStarted;
			if (emit) ++g_status.emitEvents;
			g_status.lastEvent = std::string(what);
		}

		// SKSE ModEvent fan-in. Kept cheap: emissions are queued and consumed on the sim tick.
		class ModEventSink final : public RE::BSTEventSink<SKSE::ModCallbackEvent>
		{
		public:
			static ModEventSink* Get()
			{
				static ModEventSink instance;
				return &instance;
			}

			RE::BSEventNotifyControl ProcessEvent(const SKSE::ModCallbackEvent*              a_event,
			                                      RE::BSTEventSource<SKSE::ModCallbackEvent>*) override
			{
				if (!a_event) {
					return RE::BSEventNotifyControl::kContinue;
				}
				const std::string_view name = a_event->eventName.c_str() ? a_event->eventName.c_str() : "";

				if (name == "ostim_thread_start"sv) {
					Note(fmt::format("ostim_thread_start (thread {})", a_event->numArg), true, false);
					logs::info("Event: ostim_thread_start thread={}", a_event->numArg);
				} else if (name == "ostim_actor_orgasm"sv) {
					const auto* actor = a_event->sender ? a_event->sender->As<RE::Actor>() : nullptr;
					Note(fmt::format("ostim_actor_orgasm ({})", actor ? actor->GetName() : "?"), false, true);
					logs::info("Event: ostim_actor_orgasm actor={} thread={}",
						actor ? actor->GetName() : "?", a_event->numArg);
				} else if (name == "ocum_play_cum_shoot_effect"sv) {
					Note("ocum_play_cum_shoot_effect", false, true);
					logs::info("Event: ocum_play_cum_shoot_effect str='{}' num={}",
						a_event->strArg.c_str() ? a_event->strArg.c_str() : "", a_event->numArg);
					Simulation::QueueEmission(a_event->sender ? a_event->sender->As<RE::TESObjectREFR>() : nullptr, Simulation::EmitKind::kMale,
						a_event->numArg > 0.0f ? a_event->numArg : 1.0f);
				} else if (name == "ocum_squirt_spurt"sv || name == "ocum_squirt_flow"sv) {
					const bool spurt = name == "ocum_squirt_spurt"sv;
					Note(name, false, true);
					logs::info("Event: {} thread={}", name, a_event->numArg);
					Simulation::QueueEmission(a_event->sender ? a_event->sender->As<RE::TESObjectREFR>() : nullptr,
						spurt ? Simulation::EmitKind::kSquirtSpurt : Simulation::EmitKind::kSquirtFlow, 1.0f);
				}
				return RE::BSEventNotifyControl::kContinue;
			}
		};
	}

	void Register()
	{
		if (auto* src = SKSE::GetModCallbackEventSource()) {
			src->AddEventSink(ModEventSink::Get());
			logs::info("Events: listening for OStim/OCum mod events");
		} else {
			logs::error("Events: no ModCallbackEvent source");
		}
	}

	Status GetStatus()
	{
		std::scoped_lock l(g_statusLock);
		return g_status;
	}
}
