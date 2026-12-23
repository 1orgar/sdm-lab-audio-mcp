// Universal Windows 10/11 WASAPI Device & Process Loopback Tap + HAL Discovery CLI Helper
// Build with MSVC (Windows SDK 10.0.20348+):
//   cl /nologo /std:c++17 /O2 /EHsc /DUNICODE /D_UNICODE native/windows_wasapi_tap.cpp /Fe:windows_wasapi_tap.exe /link ole32.lib mmdevapi.lib uuid.lib
//
// Subcommands:
//   list
//   capture --mode <global|device|process> [--pid N] [--device-id ID] [--device-name SUBSTR]
//           [--duration 2.0] [--stdin-stop] --output C:\path\to.wav

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX

#include <windows.h>
#include <objbase.h>
#include <initguid.h>
#include <mmreg.h>
#include <ks.h>
#include <ksmedia.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <audiopolicy.h>
#include <functiondiscoverykeys_devpkey.h>

#if defined(__has_include)
#  if __has_include(<audioclientactivationparams.h>)
#    include <audioclientactivationparams.h>
#    define SDM_HAS_PROCESS_LOOPBACK 1
#  endif
#endif
#ifndef SDM_HAS_PROCESS_LOOPBACK
#  define SDM_HAS_PROCESS_LOOPBACK 0
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static std::atomic<bool> g_stop_requested{false};

static void signal_handler(int) {
    g_stop_requested.store(true);
}

static std::string wide_to_utf8(const wchar_t* wstr) {
    if (!wstr || !*wstr) return "";
    int needed = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return "";
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

static std::wstring utf8_to_wide(const std::string& str) {
    if (str.empty()) return L"";
    int needed = MultiByteToWideChar(CP_UTF8, 0, str.c_str(), -1, nullptr, 0);
    if (needed <= 1) return L"";
    std::wstring out(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, str.c_str(), -1, out.data(), needed);
    return out;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

static std::string query_process_name(DWORD pid) {
    if (pid == 0) return "System Sounds";
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return "pid_" + std::to_string(pid);
    wchar_t buf[MAX_PATH * 2];
    DWORD sz = static_cast<DWORD>(sizeof(buf) / sizeof(buf[0]));
    std::string name = "pid_" + std::to_string(pid);
    if (QueryFullProcessImageNameW(h, 0, buf, &sz)) {
        std::string full = wide_to_utf8(buf);
        size_t pos = full.find_last_of("\\/");
        name = (pos != std::string::npos) ? full.substr(pos + 1) : full;
    }
    CloseHandle(h);
    return name;
}

static bool is_ieee_float_format(const WAVEFORMATEX* wfx) {
    if (!wfx) return false;
    if (wfx->wFormatTag == WAVE_FORMAT_IEEE_FLOAT) return true;
    if (wfx->wFormatTag == WAVE_FORMAT_EXTENSIBLE && wfx->cbSize >= 22) {
        const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(wfx);
        return IsEqualGUID(ext->SubFormat, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) != 0;
    }
    return false;
}

static void write_wav_header(std::ofstream& out, uint32_t sample_rate, uint16_t channels, uint32_t data_bytes) {
    uint16_t bits = 32;
    uint16_t audio_fmt = 3; // IEEE float32
    uint16_t block_align = channels * 4;
    uint32_t byte_rate = sample_rate * block_align;
    uint32_t riff_size = 36 + data_bytes;
    uint32_t fmt_size = 16;

    out.seekp(0, std::ios::beg);
    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char*>(&riff_size), 4);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    out.write(reinterpret_cast<const char*>(&fmt_size), 4);
    out.write(reinterpret_cast<const char*>(&audio_fmt), 2);
    out.write(reinterpret_cast<const char*>(&channels), 2);
    out.write(reinterpret_cast<const char*>(&sample_rate), 4);
    out.write(reinterpret_cast<const char*>(&byte_rate), 4);
    out.write(reinterpret_cast<const char*>(&block_align), 2);
    out.write(reinterpret_cast<const char*>(&bits), 2);
    out.write("data", 4);
    out.write(reinterpret_cast<const char*>(&data_bytes), 4);
}

static void convert_to_float32(const BYTE* src, UINT32 frames, const WAVEFORMATEX* wfx, std::vector<float>& dst) {
    UINT32 ch = wfx->nChannels;
    UINT32 total = frames * ch;
    dst.resize(total);
    if (!src) {
        std::fill(dst.begin(), dst.end(), 0.0f);
        return;
    }
    if (is_ieee_float_format(wfx) && wfx->wBitsPerSample == 32) {
        std::memcpy(dst.data(), src, total * sizeof(float));
    } else if (wfx->wBitsPerSample == 16) {
        const auto* p = reinterpret_cast<const int16_t*>(src);
        for (UINT32 i = 0; i < total; ++i) dst[i] = static_cast<float>(p[i]) / 32768.0f;
    } else if (wfx->wBitsPerSample == 32) {
        const auto* p = reinterpret_cast<const int32_t*>(src);
        for (UINT32 i = 0; i < total; ++i) dst[i] = static_cast<float>(p[i]) / 2147483648.0f;
    } else if (wfx->wBitsPerSample == 24) {
        for (UINT32 i = 0; i < total; ++i) {
            int32_t v = (static_cast<int32_t>(src[i * 3 + 0]) << 8)
                      | (static_cast<int32_t>(src[i * 3 + 1]) << 16)
                      | (static_cast<int32_t>(src[i * 3 + 2]) << 24);
            dst[i] = static_cast<float>(v) / 2147483648.0f;
        }
    } else {
        std::fill(dst.begin(), dst.end(), 0.0f);
    }
}

static void emit_capture_error(const std::string& mode, const std::string& out_path, const std::string& err) {
    std::cout << "{\n"
              << "  \"status\": \"error\",\n"
              << "  \"mode\": \"" << json_escape(mode) << "\",\n"
              << "  \"output_wav\": \"" << json_escape(out_path) << "\",\n"
              << "  \"sample_rate\": 0,\n"
              << "  \"channels\": 0,\n"
              << "  \"frames\": 0,\n"
              << "  \"duration_s\": 0.0,\n"
              << "  \"error\": \"" << json_escape(err) << "\"\n"
              << "}\n";
}

static int cmd_list() {
    IMMDeviceEnumerator* enumerator = nullptr;
    HRESULT hr = CoCreateInstance(
        __uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
        __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator)
    );
    if (FAILED(hr) || !enumerator) {
        std::cout << "{\"status\":\"error\",\"error\":\"MMDeviceEnumerator failed\"}\n";
        return 1;
    }

    IMMDeviceCollection* col = nullptr;
    hr = enumerator->EnumAudioEndpoints(eAll, DEVICE_STATE_ACTIVE, &col);
    if (FAILED(hr) || !col) {
        enumerator->Release();
        std::cout << "{\"status\":\"error\",\"error\":\"EnumAudioEndpoints failed\"}\n";
        return 1;
    }

    UINT count = 0;
    col->GetCount(&count);

    struct DevInfo {
        std::string uid;
        std::string name;
        double sample_rate = 0.0;
        int in_ch = 0;
        int out_ch = 0;
        std::string summary;
        bool tap_capable = false;
    };
    struct ProcInfo {
        uint32_t pid = 0;
        std::string name;
        bool running = false;
    };

    std::vector<DevInfo> devices;
    std::vector<ProcInfo> processes;

    for (UINT i = 0; i < count; ++i) {
        IMMDevice* dev = nullptr;
        if (FAILED(col->Item(i, &dev)) || !dev) continue;

        DevInfo di;
        LPWSTR dev_id = nullptr;
        if (SUCCEEDED(dev->GetId(&dev_id)) && dev_id) {
            di.uid = wide_to_utf8(dev_id);
            CoTaskMemFree(dev_id);
        }

        IPropertyStore* props = nullptr;
        if (SUCCEEDED(dev->OpenPropertyStore(STGM_READ, &props)) && props) {
            PROPVARIANT pv;
            PropVariantInit(&pv);
            if (SUCCEEDED(props->GetValue(PKEY_Device_FriendlyName, &pv)) && pv.vt == VT_LPWSTR && pv.pwszVal) {
                di.name = wide_to_utf8(pv.pwszVal);
            }
            PropVariantClear(&pv);
            props->Release();
        }
        if (di.name.empty()) di.name = di.uid;

        EDataFlow flow = eRender;
        IMMEndpoint* ep = nullptr;
        if (SUCCEEDED(dev->QueryInterface(__uuidof(IMMEndpoint), reinterpret_cast<void**>(&ep))) && ep) {
            ep->GetDataFlow(&flow);
            ep->Release();
        }

        IAudioClient* client = nullptr;
        if (SUCCEEDED(dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(&client))) && client) {
            WAVEFORMATEX* wfx = nullptr;
            if (SUCCEEDED(client->GetMixFormat(&wfx)) && wfx) {
                di.sample_rate = static_cast<double>(wfx->nSamplesPerSec);
                if (flow == eRender) di.out_ch = wfx->nChannels;
                else di.in_ch = wfx->nChannels;
                std::ostringstream oss;
                oss << wfx->nSamplesPerSec << " Hz, " << wfx->nChannels << "ch, "
                    << wfx->wBitsPerSample << "-bit " << (is_ieee_float_format(wfx) ? "float" : "int") << " wasapi";
                di.summary = oss.str();
                di.tap_capable = (flow == eRender && wfx->nChannels > 0);
                CoTaskMemFree(wfx);
            }
            client->Release();
        }

        // Enumerate active audio sessions on render endpoints
        if (flow == eRender) {
            IAudioSessionManager2* mgr = nullptr;
            if (SUCCEEDED(dev->Activate(__uuidof(IAudioSessionManager2), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(&mgr))) && mgr) {
                IAudioSessionEnumerator* se = nullptr;
                if (SUCCEEDED(mgr->GetSessionEnumerator(&se)) && se) {
                    int sc = 0;
                    se->GetCount(&sc);
                    for (int s = 0; s < sc; ++s) {
                        IAudioSessionControl* ctrl = nullptr;
                        if (FAILED(se->GetSession(s, &ctrl)) || !ctrl) continue;
                        IAudioSessionControl2* ctrl2 = nullptr;
                        if (SUCCEEDED(ctrl->QueryInterface(__uuidof(IAudioSessionControl2), reinterpret_cast<void**>(&ctrl2))) && ctrl2) {
                            DWORD pid = 0;
                            AudioSessionState st = AudioSessionStateInactive;
                            ctrl2->GetProcessId(&pid);
                            ctrl2->GetState(&st);
                            bool dup = false;
                            for (const auto& existing : processes) {
                                if (existing.pid == pid) { dup = true; break; }
                            }
                            if (!dup) {
                                processes.push_back({static_cast<uint32_t>(pid), query_process_name(pid), st == AudioSessionStateActive});
                            }
                            ctrl2->Release();
                        }
                        ctrl->Release();
                    }
                    se->Release();
                }
                mgr->Release();
            }
        }

        devices.push_back(std::move(di));
        dev->Release();
    }

    col->Release();
    enumerator->Release();

    std::cout << "{\n"
              << "  \"status\": \"ok\",\n"
              << "  \"os_version\": \"Windows WASAPI\",\n"
              << "  \"process_tap_supported\": " << (SDM_HAS_PROCESS_LOOPBACK ? "true" : "false") << ",\n"
              << "  \"devices\": [\n";
    for (size_t i = 0; i < devices.size(); ++i) {
        const auto& d = devices[i];
        std::cout << "    {\"object_id\": " << (i + 1)
                  << ", \"uid\": \"" << json_escape(d.uid) << "\""
                  << ", \"name\": \"" << json_escape(d.name) << "\""
                  << ", \"nominal_sample_rate\": " << d.sample_rate
                  << ", \"input_channels\": " << d.in_ch
                  << ", \"output_channels\": " << d.out_ch
                  << ", \"transport_type\": \"wasapi\""
                  << ", \"stream_format_summary\": \"" << json_escape(d.summary) << "\""
                  << ", \"tap_capable\": " << (d.tap_capable ? "true" : "false") << "}"
                  << (i + 1 < devices.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n  \"processes\": [\n";
    for (size_t i = 0; i < processes.size(); ++i) {
        const auto& p = processes[i];
        std::cout << "    {\"object_id\": " << (i + 1)
                  << ", \"pid\": " << p.pid
                  << ", \"bundle_id\": \"" << json_escape(p.name) << "\""
                  << ", \"is_running_output\": " << (p.running ? "true" : "false") << "}"
                  << (i + 1 < processes.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
    return 0;
}

#if SDM_HAS_PROCESS_LOOPBACK
class ProcessActivationHandler final : public IActivateAudioInterfaceCompletionHandler, public IAgileObject {
public:
    HANDLE done_event = nullptr;
    HRESULT activate_hr = E_FAIL;
    IAudioClient* audio_client = nullptr;

    ProcessActivationHandler() : ref_count_(1) {
        done_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    }
    ~ProcessActivationHandler() {
        if (done_event) CloseHandle(done_event);
        if (audio_client) audio_client->Release();
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return static_cast<ULONG>(InterlockedIncrement(&ref_count_)); }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = static_cast<ULONG>(InterlockedDecrement(&ref_count_));
        if (r == 0) delete this;
        return r;
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == __uuidof(IUnknown) || riid == __uuidof(IActivateAudioInterfaceCompletionHandler)) {
            *ppv = static_cast<IActivateAudioInterfaceCompletionHandler*>(this);
            AddRef();
            return S_OK;
        }
        if (riid == __uuidof(IAgileObject)) {
            *ppv = static_cast<IAgileObject*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }

    HRESULT STDMETHODCALLTYPE ActivateCompleted(IActivateAudioInterfaceAsyncOperation* op) override {
        IUnknown* unk = nullptr;
        HRESULT res_hr = E_FAIL;
        if (SUCCEEDED(op->GetActivateResult(&res_hr, &unk)) && SUCCEEDED(res_hr) && unk) {
            activate_hr = unk->QueryInterface(__uuidof(IAudioClient), reinterpret_cast<void**>(&audio_client));
            unk->Release();
        } else {
            activate_hr = FAILED(res_hr) ? res_hr : E_FAIL;
        }
        SetEvent(done_event);
        return S_OK;
    }

private:
    LONG ref_count_;
};
#endif

static int cmd_capture(int argc, char** argv) {
    std::string mode = "global";
    DWORD target_pid = 0;
    std::string device_id;
    std::string device_name;
    double duration_s = 2.0;
    std::string output_path;
    bool stdin_stop = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--pid" && i + 1 < argc) target_pid = static_cast<DWORD>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--device-id" && i + 1 < argc) device_id = argv[++i];
        else if (a == "--device-name" && i + 1 < argc) device_name = argv[++i];
        else if (a == "--duration" && i + 1 < argc) duration_s = std::atof(argv[++i]);
        else if (a == "--output" && i + 1 < argc) output_path = argv[++i];
        else if (a == "--stdin-stop") stdin_stop = true;
    }

    if (output_path.empty()) {
        emit_capture_error(mode, output_path, "--output path is required");
        return 1;
    }

    IAudioClient* client = nullptr;
    WAVEFORMATEX* wfx = nullptr;
    bool free_wfx_com = false;
    WAVEFORMATEX proc_wfx{};
    std::string target_desc = mode;

    if (mode == "process") {
#if SDM_HAS_PROCESS_LOOPBACK
        if (target_pid == 0) {
            emit_capture_error(mode, output_path, "--pid is required for Windows WASAPI process loopback");
            return 1;
        }
        AUDIOCLIENT_ACTIVATION_PARAMS params{};
        params.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
        params.ProcessLoopbackParams.TargetProcessId = target_pid;
        params.ProcessLoopbackParams.ProcessLoopbackMode = PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE;

        PROPVARIANT pv{};
        pv.vt = VT_BLOB;
        pv.blob.cbSize = sizeof(params);
        pv.blob.pBlobData = reinterpret_cast<BYTE*>(&params);

        auto* handler = new ProcessActivationHandler();
        IActivateAudioInterfaceAsyncOperation* op = nullptr;
        HRESULT hr = ActivateAudioInterfaceAsync(
            VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
            __uuidof(IAudioClient),
            &pv,
            handler,
            &op
        );
        if (FAILED(hr)) {
            handler->Release();
            emit_capture_error(mode, output_path, "ActivateAudioInterfaceAsync failed (requires Windows 10 2004+)");
            return 1;
        }
        WaitForSingleObject(handler->done_event, 5000);
        if (op) op->Release();
        if (FAILED(handler->activate_hr) || !handler->audio_client) {
            handler->Release();
            emit_capture_error(mode, output_path, "Process loopback activation failed for target PID");
            return 1;
        }
        client = handler->audio_client;
        client->AddRef();
        handler->Release();

        proc_wfx.wFormatTag = WAVE_FORMAT_IEEE_FLOAT;
        proc_wfx.nChannels = 2;
        proc_wfx.nSamplesPerSec = 48000;
        proc_wfx.wBitsPerSample = 32;
        proc_wfx.nBlockAlign = proc_wfx.nChannels * 4;
        proc_wfx.nAvgBytesPerSec = proc_wfx.nSamplesPerSec * proc_wfx.nBlockAlign;
        proc_wfx.cbSize = 0;
        wfx = &proc_wfx;
        target_desc = "pid:" + std::to_string(target_pid);

        hr = client->Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
            2000000,
            0,
            wfx,
            nullptr
        );
        if (FAILED(hr)) {
            client->Release();
            emit_capture_error(mode, output_path, "IAudioClient::Initialize failed for process loopback");
            return 1;
        }
#else
        emit_capture_error(mode, output_path, "Compiled without Windows 10 2004+ audioclientactivationparams.h");
        return 1;
#endif
    } else {
        IMMDeviceEnumerator* enumerator = nullptr;
        HRESULT hr = CoCreateInstance(
            __uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
            __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator)
        );
        if (FAILED(hr) || !enumerator) {
            emit_capture_error(mode, output_path, "MMDeviceEnumerator failed");
            return 1;
        }

        IMMDevice* dev = nullptr;
        if (mode == "global" || (device_id.empty() && device_name.empty())) {
            hr = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &dev);
            target_desc = "default_wasapi_render";
        } else if (!device_id.empty()) {
            std::wstring wid = utf8_to_wide(device_id);
            hr = enumerator->GetDevice(wid.c_str(), &dev);
            target_desc = device_id;
        } else {
            IMMDeviceCollection* col = nullptr;
            if (SUCCEEDED(enumerator->EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE, &col)) && col) {
                UINT n = 0;
                col->GetCount(&n);
                std::string needle = to_lower_ascii(device_name);
                for (UINT i = 0; i < n; ++i) {
                    IMMDevice* cand = nullptr;
                    if (FAILED(col->Item(i, &cand)) || !cand) continue;
                    IPropertyStore* ps = nullptr;
                    std::string fname;
                    if (SUCCEEDED(cand->OpenPropertyStore(STGM_READ, &ps)) && ps) {
                        PROPVARIANT pv;
                        PropVariantInit(&pv);
                        if (SUCCEEDED(ps->GetValue(PKEY_Device_FriendlyName, &pv)) && pv.vt == VT_LPWSTR && pv.pwszVal) {
                            fname = wide_to_utf8(pv.pwszVal);
                        }
                        PropVariantClear(&pv);
                        ps->Release();
                    }
                    if (to_lower_ascii(fname).find(needle) != std::string::npos) {
                        dev = cand;
                        target_desc = fname;
                        break;
                    }
                    cand->Release();
                }
                col->Release();
            }
        }
        enumerator->Release();

        if (!dev) {
            emit_capture_error(mode, output_path, "No matching active WASAPI render endpoint found");
            return 1;
        }
        hr = dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(&client));
        dev->Release();
        if (FAILED(hr) || !client) {
            emit_capture_error(mode, output_path, "Failed to activate WASAPI IAudioClient");
            return 1;
        }
        hr = client->GetMixFormat(&wfx);
        if (FAILED(hr) || !wfx) {
            client->Release();
            emit_capture_error(mode, output_path, "IAudioClient::GetMixFormat failed");
            return 1;
        }
        free_wfx_com = true;

        hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, 2000000, 0, wfx, nullptr);
        if (FAILED(hr)) {
            CoTaskMemFree(wfx);
            client->Release();
            emit_capture_error(mode, output_path, "WASAPI loopback Initialize failed (device may be in Exclusive Mode)");
            return 1;
        }
    }

    IAudioCaptureClient* cap = nullptr;
    HRESULT hr = client->GetService(__uuidof(IAudioCaptureClient), reinterpret_cast<void**>(&cap));
    if (FAILED(hr) || !cap) {
        if (free_wfx_com) CoTaskMemFree(wfx);
        client->Release();
        emit_capture_error(mode, output_path, "Failed to acquire IAudioCaptureClient");
        return 1;
    }

    uint32_t sr = wfx->nSamplesPerSec;
    uint16_t ch = wfx->nChannels;
    uint64_t target_frames = duration_s > 0.0 ? static_cast<uint64_t>(std::llround(duration_s * static_cast<double>(sr))) : UINT64_MAX;

    std::ofstream wav(output_path, std::ios::binary | std::ios::trunc);
    if (!wav.is_open()) {
        cap->Release();
        if (free_wfx_com) CoTaskMemFree(wfx);
        client->Release();
        emit_capture_error(mode, output_path, "Failed to open output WAV file");
        return 1;
    }
    write_wav_header(wav, sr, ch, 0);

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    if (stdin_stop) {
        std::thread([]() {
            while (std::getchar() != EOF) {
                if (g_stop_requested.load()) return;
            }
            g_stop_requested.store(true);
        }).detach();
    }

    hr = client->Start();
    if (FAILED(hr)) {
        wav.close();
        cap->Release();
        if (free_wfx_com) CoTaskMemFree(wfx);
        client->Release();
        emit_capture_error(mode, output_path, "IAudioClient::Start failed");
        return 1;
    }

    uint64_t written_frames = 0;
    std::vector<float> f32_buf;
    auto t0 = std::chrono::steady_clock::now();
    auto max_wall = std::chrono::duration<double>(duration_s > 0.0 ? duration_s + 0.5 : 3600.0);

    while (!g_stop_requested.load() && written_frames < target_frames) {
        UINT32 pkt_frames = 0;
        hr = cap->GetNextPacketSize(&pkt_frames);
        if (FAILED(hr)) break;

        if (pkt_frames == 0) {
            auto elapsed = std::chrono::steady_clock::now() - t0;
            if (duration_s > 0.0 && elapsed >= std::chrono::duration<double>(duration_s)) {
                // Pad remaining requested duration with silence if endpoint was idle
                if (written_frames < target_frames) {
                    uint64_t rem = target_frames - written_frames;
                    std::vector<float> zeros(static_cast<size_t>(std::min<uint64_t>(rem, 65536)) * ch, 0.0f);
                    while (written_frames < target_frames) {
                        uint64_t chunk = std::min<uint64_t>(target_frames - written_frames, 65536);
                        wav.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(chunk * ch * sizeof(float)));
                        written_frames += chunk;
                    }
                }
                break;
            }
            if (elapsed >= max_wall) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }

        while (pkt_frames > 0 && written_frames < target_frames) {
            BYTE* data = nullptr;
            UINT32 num_frames = 0;
            DWORD flags = 0;
            hr = cap->GetBuffer(&data, &num_frames, &flags, nullptr, nullptr);
            if (FAILED(hr)) break;

            UINT32 take = static_cast<UINT32>(std::min<uint64_t>(num_frames, target_frames - written_frames));
            if (take > 0) {
                convert_to_float32((flags & AUDCLNT_BUFFERFLAGS_SILENT) ? nullptr : data, take, wfx, f32_buf);
                wav.write(reinterpret_cast<const char*>(f32_buf.data()), static_cast<std::streamsize>(f32_buf.size() * sizeof(float)));
                written_frames += take;
            }
            cap->ReleaseBuffer(num_frames);
            if (FAILED(cap->GetNextPacketSize(&pkt_frames))) break;
        }
    }

    client->Stop();
    uint64_t total_bytes = written_frames * static_cast<uint64_t>(ch) * 4ULL;
    write_wav_header(wav, sr, ch, static_cast<uint32_t>(std::min<uint64_t>(total_bytes, UINT32_MAX - 44)));
    wav.close();

    cap->Release();
    if (free_wfx_com) CoTaskMemFree(wfx);
    client->Release();

    std::cout << "{\n"
              << "  \"status\": \"ok\",\n"
              << "  \"mode\": \"" << json_escape(mode) << "\",\n"
              << "  \"output_wav\": \"" << json_escape(output_path) << "\",\n"
              << "  \"sample_rate\": " << sr << ",\n"
              << "  \"channels\": " << ch << ",\n"
              << "  \"frames\": " << written_frames << ",\n"
              << "  \"duration_s\": " << (sr > 0 ? static_cast<double>(written_frames) / static_cast<double>(sr) : 0.0) << ",\n"
              << "  \"target_description\": \"" << json_escape(target_desc) << "\",\n"
              << "  \"error\": null\n"
              << "}\n";
    return 0;
}

int main(int argc, char** argv) {
    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(hr)) {
        std::cout << "{\"status\":\"error\",\"error\":\"CoInitializeEx failed\"}\n";
        return 1;
    }
    std::string cmd = (argc >= 2) ? argv[1] : "list";
    int rc = 0;
    if (cmd == "list") {
        rc = cmd_list();
    } else if (cmd == "capture") {
        rc = cmd_capture(argc, argv);
    } else {
        std::cout << "{\"status\":\"error\",\"error\":\"Unknown command; use 'list' or 'capture'\"}\n";
        rc = 1;
    }
    CoUninitialize();
    return rc;
}
