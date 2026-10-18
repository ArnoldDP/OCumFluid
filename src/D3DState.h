#pragma once

#include <d3d11_1.h>

// Complete isolation of our D3D11 work from the game's (and other mods') pipeline state.
//
// D3D11.1 device-context state objects swap the *entire* pipeline state atomically: entering a
// Scope switches the immediate context to our private state, leaving it switches back to
// exactly what was bound before, every slot included. A partial save/restore can't promise that;
// anything it doesn't know about (extra render targets, OM UAVs, other mods' bindings) gets
// lost, which shows up as corrupted post-processing or UI.
//
// If the device can't provide a state object, Active() is false and callers fall back to their
// own partial save/restore.
namespace D3DState
{
	inline ID3DDeviceContextState* PrivateState(ID3D11DeviceContext* a_ctx)
	{
		static ID3DDeviceContextState* state = nullptr;
		static bool                    tried = false;
		if (tried) return state;
		tried = true;

		ID3D11Device* device = nullptr;
		a_ctx->GetDevice(&device);
		if (!device) return nullptr;
		ID3D11Device1* device1 = nullptr;
		if (SUCCEEDED(device->QueryInterface(__uuidof(ID3D11Device1), reinterpret_cast<void**>(&device1))) && device1) {
			const D3D_FEATURE_LEVEL level = device->GetFeatureLevel();
			const HRESULT           hr = device1->CreateDeviceContextState(0, &level, 1, D3D11_SDK_VERSION, __uuidof(ID3D11Device), nullptr, &state);
			if (FAILED(hr)) state = nullptr;
			device1->Release();
		}
		device->Release();
		logs::info("D3DState: {}", state ? "using an isolated device-context state" : "state objects unavailable, falling back to partial save/restore");
		return state;
	}

	class Scope
	{
	public:
		explicit Scope(ID3D11DeviceContext* a_ctx)
		{
			auto* state = PrivateState(a_ctx);
			if (!state || FAILED(a_ctx->QueryInterface(__uuidof(ID3D11DeviceContext1), reinterpret_cast<void**>(&_ctx1))) || !_ctx1) {
				_ctx1 = nullptr;
				return;
			}
			_ctx1->SwapDeviceContextState(state, &_previous);
		}

		~Scope()
		{
			if (!_ctx1) return;
			// Drop every binding we made (render targets would otherwise keep the swap chain's
			// back buffer referenced inside our state and block resizes), then swap back.
			_ctx1->ClearState();
			_ctx1->SwapDeviceContextState(_previous, nullptr);
			if (_previous) _previous->Release();
			_ctx1->Release();
		}

		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;

		[[nodiscard]] bool Active() const { return _ctx1 != nullptr; }

	private:
		ID3D11DeviceContext1*   _ctx1{ nullptr };
		ID3DDeviceContextState* _previous{ nullptr };
	};
}
