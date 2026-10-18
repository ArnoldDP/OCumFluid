#pragma once

// Listens to the SKSE mod events OCum and OStim send, so the simulation knows when and
// from whom to emit. Emission events are queued into the Simulation.
namespace Events
{
	struct Status
	{
		int         scenesStarted{ 0 };
		int         emitEvents{ 0 };
		std::string lastEvent{ "(none)" };
	};

	void   Register();  // call at kDataLoaded
	Status GetStatus();
}
