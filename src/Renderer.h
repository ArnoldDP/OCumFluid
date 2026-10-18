#pragma once

// Standalone D3D11 screen-space fluid renderer.
// Draws the fluid into the finished frame just before the game renders its UI (falling back to an
// overlay at present). It never modifies the game's own rendering. Also drives the simulation tick.
namespace Renderer
{
	void        Install();      // call at kDataLoaded, after SKSE::Init
	const char* ActiveStage();     // for the menu
	const char* LightingStatus();  // for the menu
}
