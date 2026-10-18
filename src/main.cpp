#include "Events.h"
#include "Menu.h"
#include "Renderer.h"
#include "Settings.h"

namespace
{
	void OnMessage(SKSE::MessagingInterface::Message* a_msg)
	{
		switch (a_msg->type) {
		case SKSE::MessagingInterface::kPostPostLoad:
			// Every plugin (SKSE Menu Framework included) is loaded by now.
			Menu::Register();
			break;
		case SKSE::MessagingInterface::kDataLoaded:
			Events::Register();
			Renderer::Install();
			break;
		default:
			break;
		}
	}
}

SKSEPluginLoad(const SKSE::LoadInterface* a_skse)
{
	SKSE::Init(a_skse, { .logName = "OCumFluid" });

	logs::info("OCumFluid {} loading (game {})", "0.1.0", a_skse->RuntimeVersion().string());

	Settings::Load();

	if (!SKSE::GetMessagingInterface()->RegisterListener(OnMessage)) {
		logs::critical("Failed to register SKSE message listener");
		return false;
	}
	return true;
}
