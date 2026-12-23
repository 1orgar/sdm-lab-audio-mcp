import AudioToolbox
import CoreAudio
import Darwin
import Foundation

// Universal macOS (arm64 + x86_64 Intel) CoreAudio Tap & HAL Discovery CLI helper.
// - `list`: works on macOS 13.0+ (Intel & Apple Silicon)
// - `capture` / `capture-multi`: lock-free SPSC ring works on macOS 14.2+ (Sonoma / Sequoia / Tahoe, Intel & Apple Silicon)
// Subcommands:
//   list
//   capture --mode <global|process|device> [--pid N] [--bundle-id ID] [--device-uid UID]
//           [--device-name SUBSTR] [--stream 0] [--duration 2.0] --output /path/to.wav
//   capture-multi --spec-json /path/to/spec.json

// MARK: - Lock-Free 64-bit Atomic Wrapper (macOS 13+ compatible on both x86_64 Intel & arm64)

final class AtomicInt64Box: @unchecked Sendable {
    private let ptr: UnsafeMutablePointer<Int64>

    init(_ initial: Int64 = 0) {
        self.ptr = UnsafeMutablePointer<Int64>.allocate(capacity: 1)
        self.ptr.initialize(to: initial)
    }

    deinit {
        ptr.deinitialize(count: 1)
        ptr.deallocate()
    }

    @inline(__always)
    func loadRelaxed() -> Int64 {
        ptr.pointee
    }

    @inline(__always)
    func loadAcquire() -> Int64 {
        let v = ptr.pointee
        OSMemoryBarrier()
        return v
    }

    @inline(__always)
    func storeRelaxed(_ value: Int64) {
        ptr.pointee = value
    }

    @inline(__always)
    func storeRelease(_ value: Int64) {
        OSMemoryBarrier()
        ptr.pointee = value
    }

    @inline(__always)
    func addRelaxed(_ delta: Int64) {
        _ = OSAtomicAdd64Barrier(delta, ptr)
    }

    @inline(__always)
    @discardableResult
    func compareAndSwap(expected: Int64, desired: Int64) -> Bool {
        OSAtomicCompareAndSwap64Barrier(expected, desired, ptr)
    }
}

struct DeviceEntry: Codable {
    let object_id: UInt32
    let uid: String
    let name: String
    let manufacturer: String
    let nominal_sample_rate: Double
    let input_channels: Int
    let output_channels: Int
    let output_streams: Int
    let transport_type: String
    let hog_pid: Int32
    let is_alive: Bool
    let is_running: Bool
    let is_non_mixable: Bool
    let stream_format_summary: String
    let tap_capable: Bool
}

struct ProcessEntry: Codable {
    let object_id: UInt32
    let pid: Int32
    let bundle_id: String
    let is_running_output: Bool
}

struct ListPayload: Codable {
    let status: String
    let macos_version: String
    let process_tap_supported: Bool
    let devices: [DeviceEntry]
    let processes: [ProcessEntry]
}

struct SegmentEntry: Codable {
    let path: String
    let sample_rate: Double
    let frames: Int
    let start_host_time_ns: UInt64
}

struct CapturePayload: Codable {
    let status: String
    let mode: String
    let output_wav: String
    let sample_rate: Double
    let channels: Int
    let frames: Int
    let duration_s: Double
    let target_description: String
    let first_host_time_ns: UInt64
    let trimmed_leading_frames: Int
    let dropped_frames: Int
    let segments: [SegmentEntry]
    let error: String?
}

struct MultiTapSpecItem: Codable {
    let probe_id: String
    let mode: String
    let pid: Int32?
    let bundle_id: String?
    let device_uid: String?
    let device_name: String?
    let stream_index: Int?
    let duration_s: Double
    let output_wav: String
}

struct MultiTapSpecFile: Codable {
    let taps: [MultiTapSpecItem]
}

struct MultiTapResultItem: Codable {
    let probe_id: String
    let payload: CapturePayload
}

struct MultiCapturePayload: Codable {
    let status: String
    let common_start_host_time_ns: UInt64
    let results: [MultiTapResultItem]
    let error: String?
}

func emitJSON<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    if let data = try? encoder.encode(value), let text = String(data: data, encoding: .utf8) {
        print(text)
    }
}

func failJSON(_ message: String, mode: String = "", output: String = "") -> Never {
    emitJSON(
        CapturePayload(
            status: "error",
            mode: mode,
            output_wav: output,
            sample_rate: 0,
            channels: 0,
            frames: 0,
            duration_s: 0,
            target_description: "",
            first_host_time_ns: 0,
            trimmed_leading_frames: 0,
            dropped_frames: 0,
            segments: [],
            error: message
        )
    )
    exit(1)
}

func hostTimeToNanos(_ hostTime: UInt64) -> UInt64 {
    var tb = mach_timebase_info_data_t(numer: 1, denom: 1)
    mach_timebase_info(&tb)
    let numer = UInt64(tb.numer)
    let denom = UInt64(max(tb.denom, 1))
    // Avoid overflow by splitting quotient/remainder
    return (hostTime / denom) * numer + ((hostTime % denom) * numer) / denom
}

func getPropertyDataSize(
    _ objectID: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
    element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain
) -> UInt32? {
    var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: element)
    var size: UInt32 = 0
    let status = AudioObjectGetPropertyDataSize(objectID, &addr, 0, nil, &size)
    return status == noErr ? size : nil
}

func getCFStringProperty(
    _ objectID: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal
) -> String {
    var addr = AudioObjectPropertyAddress(
        mSelector: selector,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain
    )
    var cfStr: Unmanaged<CFString>?
    var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    let status = AudioObjectGetPropertyData(objectID, &addr, 0, nil, &size, &cfStr)
    guard status == noErr, let str = cfStr?.takeRetainedValue() else {
        return ""
    }
    return str as String
}

func getScalarProperty<T>(
    _ objectID: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
    defaultValue: T
) -> T {
    var addr = AudioObjectPropertyAddress(
        mSelector: selector,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain
    )
    var value = defaultValue
    var size = UInt32(MemoryLayout<T>.size)
    let status = withUnsafeMutableBytes(of: &value) { rawBuf in
        AudioObjectGetPropertyData(objectID, &addr, 0, nil, &size, rawBuf.baseAddress!)
    }
    return status == noErr ? value : defaultValue
}

func getObjectIDList(
    _ objectID: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal
) -> [AudioObjectID] {
    guard let size = getPropertyDataSize(objectID, selector: selector, scope: scope), size > 0 else {
        return []
    }
    let count = Int(size) / MemoryLayout<AudioObjectID>.size
    var ids = [AudioObjectID](repeating: 0, count: count)
    var addr = AudioObjectPropertyAddress(
        mSelector: selector,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain
    )
    var mutableSize = size
    let status = AudioObjectGetPropertyData(objectID, &addr, 0, nil, &mutableSize, &ids)
    return status == noErr ? ids : []
}

func channelCount(_ deviceID: AudioObjectID, scope: AudioObjectPropertyScope) -> Int {
    guard let size = getPropertyDataSize(
        deviceID,
        selector: kAudioDevicePropertyStreamConfiguration,
        scope: scope
    ), size > 0 else {
        return 0
    }
    let raw = UnsafeMutableRawPointer.allocate(
        byteCount: Int(size),
        alignment: MemoryLayout<AudioBufferList>.alignment
    )
    defer { raw.deallocate() }
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioDevicePropertyStreamConfiguration,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain
    )
    var mutableSize = size
    let status = AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &mutableSize, raw)
    guard status == noErr else { return 0 }
    let listPtr = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
    return listPtr.reduce(0) { $0 + Int($1.mNumberChannels) }
}

func transportName(_ code: UInt32) -> String {
    switch code {
    case kAudioDeviceTransportTypeBuiltIn: return "builtin"
    case kAudioDeviceTransportTypeUSB: return "usb"
    case kAudioDeviceTransportTypeVirtual: return "virtual"
    case kAudioDeviceTransportTypeAggregate: return "aggregate"
    case kAudioDeviceTransportTypeBluetooth, kAudioDeviceTransportTypeBluetoothLE: return "bluetooth"
    case kAudioDeviceTransportTypeAirPlay: return "airplay"
    case kAudioDeviceTransportTypeHDMI, kAudioDeviceTransportTypeDisplayPort: return "hdmi_dp"
    case kAudioDeviceTransportTypeThunderbolt: return "thunderbolt"
    case kAudioDeviceTransportTypePCI: return "pci"
    case kAudioDeviceTransportTypeContinuityCaptureWired, kAudioDeviceTransportTypeContinuityCaptureWireless:
        return "continuity"
    default: return String(format: "0x%08x", code)
    }
}

func inspectOutputStreamFormat(_ deviceID: AudioObjectID) -> (isNonMixable: Bool, summary: String, count: Int) {
    let streams = getObjectIDList(
        deviceID,
        selector: kAudioDevicePropertyStreams,
        scope: kAudioDevicePropertyScopeOutput
    )
    guard let firstStream = streams.first else {
        return (false, "no output stream", 0)
    }

    var phys = AudioStreamBasicDescription()
    var physSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
    var physAddr = AudioObjectPropertyAddress(
        mSelector: kAudioStreamPropertyPhysicalFormat,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    let physOK = AudioObjectGetPropertyData(firstStream, &physAddr, 0, nil, &physSize, &phys) == noErr

    var virt = AudioStreamBasicDescription()
    var virtSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
    var virtAddr = AudioObjectPropertyAddress(
        mSelector: kAudioStreamPropertyVirtualFormat,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    let virtOK = AudioObjectGetPropertyData(firstStream, &virtAddr, 0, nil, &virtSize, &virt) == noErr

    let physNonMix = physOK && ((phys.mFormatFlags & kAudioFormatFlagIsNonMixable) != 0)
    let virtNonMix = virtOK && ((virt.mFormatFlags & kAudioFormatFlagIsNonMixable) != 0)
    let isNonMixable = physNonMix || virtNonMix

    let desc = physOK ? phys : virt
    let sr = Int(desc.mSampleRate.rounded())
    let ch = Int(desc.mChannelsPerFrame)
    let bits = Int(desc.mBitsPerChannel)
    let isFloat = (desc.mFormatFlags & kAudioFormatFlagIsFloat) != 0
    let typeStr = isFloat ? "float" : "int"
    let mixStr = isNonMixable ? "non-mixable" : "mixable"
    let summary = "\(sr) Hz, \(ch)ch, \(bits)-bit \(typeStr) \(mixStr)"
    return (isNonMixable, summary, streams.count)
}

func enumerateDevices() -> [DeviceEntry] {
    let sysID = AudioObjectID(kAudioObjectSystemObject)
    let devIDs = getObjectIDList(sysID, selector: kAudioHardwarePropertyDevices)
    return devIDs.map { devID in
        let uid = getCFStringProperty(devID, selector: kAudioDevicePropertyDeviceUID)
        let name = getCFStringProperty(devID, selector: kAudioObjectPropertyName)
        let mfg = getCFStringProperty(devID, selector: kAudioObjectPropertyManufacturer)
        let sr = getScalarProperty(devID, selector: kAudioDevicePropertyNominalSampleRate, defaultValue: 0.0)
        let transport = getScalarProperty(devID, selector: kAudioDevicePropertyTransportType, defaultValue: UInt32(0))
        let hogPID = getScalarProperty(devID, selector: kAudioDevicePropertyHogMode, defaultValue: Int32(-1))
        let isAlive = getScalarProperty(devID, selector: kAudioDevicePropertyDeviceIsAlive, defaultValue: UInt32(1)) != 0
        let isRunning = getScalarProperty(
            devID,
            selector: kAudioDevicePropertyDeviceIsRunningSomewhere,
            defaultValue: UInt32(0)
        ) != 0
        let inCh = channelCount(devID, scope: kAudioDevicePropertyScopeInput)
        let outCh = channelCount(devID, scope: kAudioDevicePropertyScopeOutput)
        let streamInfo = inspectOutputStreamFormat(devID)
        let tapCapable = outCh > 0 && !streamInfo.isNonMixable && hogPID <= 0 && isAlive

        return DeviceEntry(
            object_id: devID,
            uid: uid,
            name: name,
            manufacturer: mfg,
            nominal_sample_rate: sr,
            input_channels: inCh,
            output_channels: outCh,
            output_streams: streamInfo.count,
            transport_type: transportName(transport),
            hog_pid: hogPID,
            is_alive: isAlive,
            is_running: isRunning,
            is_non_mixable: streamInfo.isNonMixable,
            stream_format_summary: streamInfo.summary,
            tap_capable: tapCapable
        )
    }
}

func enumerateProcesses() -> [ProcessEntry] {
    guard #available(macOS 14.2, *) else {
        return []
    }
    let sysID = AudioObjectID(kAudioObjectSystemObject)
    let procIDs = getObjectIDList(sysID, selector: kAudioHardwarePropertyProcessObjectList)
    return procIDs.map { procID in
        let pid = getScalarProperty(procID, selector: kAudioProcessPropertyPID, defaultValue: Int32(0))
        let bundle = getCFStringProperty(procID, selector: kAudioProcessPropertyBundleID)
        let runningOut = getScalarProperty(
            procID,
            selector: kAudioProcessPropertyIsRunningOutput,
            defaultValue: UInt32(0)
        ) != 0
        return ProcessEntry(
            object_id: procID,
            pid: pid,
            bundle_id: bundle,
            is_running_output: runningOut
        )
    }
}

func resolveDevice(uid: String?, name: String?, devices: [DeviceEntry]) -> DeviceEntry? {
    if let uid = uid, !uid.isEmpty {
        if let exact = devices.first(where: { $0.uid == uid }) { return exact }
    }
    if let needle = name?.lowercased(), !needle.isEmpty {
        if let exact = devices.first(where: { $0.name.lowercased() == needle && $0.output_channels > 0 }) {
            return exact
        }
        if let sub = devices.first(where: { $0.name.lowercased().contains(needle) && $0.output_channels > 0 }) {
            return sub
        }
    }
    return nil
}

// MARK: - Lock-Free SPSC Ring Buffer (Zero allocations & zero locks in RT IOProc; macOS 13+ x86_64/arm64)

final class LockFreeSPSCRing: @unchecked Sendable {
    let capacity: Int // power of 2 in Floats
    let mask: Int
    private let storage: UnsafeMutablePointer<Float>
    private let writePos = AtomicInt64Box(0)
    private let readPos = AtomicInt64Box(0)
    private let droppedSamples = AtomicInt64Box(0)

    init(minFloats: Int) {
        var cap = 1
        let clamped = max(65536, min(minFloats, 16_777_216)) // up to 64 MB
        while cap < clamped { cap <<= 1 }
        self.capacity = cap
        self.mask = cap - 1
        self.storage = UnsafeMutablePointer<Float>.allocate(capacity: cap)
        self.storage.initialize(repeating: 0.0, count: cap)
    }

    deinit {
        storage.deallocate()
    }

    // Producer (RT IOProc): lock-free, wait-free, zero allocations
    func pushInterleaved(_ src: UnsafePointer<Float>, count: Int) -> Int {
        let w = Int(writePos.loadRelaxed())
        let r = Int(readPos.loadAcquire())
        let free = capacity - (w - r)
        let toWrite = min(count, free)
        if toWrite < count {
            droppedSamples.addRelaxed(Int64(count - toWrite))
        }
        if toWrite <= 0 { return 0 }

        let start = w & mask
        let firstPart = min(toWrite, capacity - start)
        storage.advanced(by: start).update(from: src, count: firstPart)
        let rem = toWrite - firstPart
        if rem > 0 {
            storage.update(from: src.advanced(by: firstPart), count: rem)
        }
        writePos.storeRelease(Int64(w &+ toWrite))
        return toWrite
    }

    // Producer (RT IOProc) for non-interleaved planar buffers
    func pushPlanar(_ lists: UnsafeMutableAudioBufferListPointer, frames: Int, channels: Int) -> Int {
        let w = Int(writePos.loadRelaxed())
        let r = Int(readPos.loadAcquire())
        let freeFrames = (capacity - (w - r)) / max(channels, 1)
        let takeFrames = min(frames, freeFrames)
        if takeFrames < frames {
            droppedSamples.addRelaxed(Int64((frames - takeFrames) * channels))
        }
        if takeFrames <= 0 { return 0 }

        var idx = w
        for f in 0..<takeFrames {
            for c in 0..<channels {
                var sample: Float = 0.0
                if c < lists.count, let ptr = lists[c].mData?.assumingMemoryBound(to: Float.self) {
                    sample = ptr[f]
                }
                storage[idx & mask] = sample
                idx &+= 1
            }
        }
        let written = takeFrames * channels
        writePos.storeRelease(Int64(w &+ written))
        return written
    }

    // Consumer (background disk writer thread)
    func pop(into dst: UnsafeMutablePointer<Float>, maxCount: Int) -> Int {
        let r = Int(readPos.loadRelaxed())
        let w = Int(writePos.loadAcquire())
        let avail = w - r
        let toRead = min(avail, maxCount)
        if toRead <= 0 { return 0 }

        let start = r & mask
        let firstPart = min(toRead, capacity - start)
        dst.update(from: storage.advanced(by: start), count: firstPart)
        let rem = toRead - firstPart
        if rem > 0 {
            dst.advanced(by: firstPart).update(from: storage, count: rem)
        }
        readPos.storeRelease(Int64(r &+ toRead))
        return toRead
    }

    func totalDropped(channels: Int) -> Int {
        Int(droppedSamples.loadRelaxed()) / max(channels, 1)
    }
}

// MARK: - Streaming IEEE Float32 WAV File Writer (patches 44-byte header on close)

final class StreamingWavWriter {
    let path: String
    let sampleRate: Double
    let channels: Int
    private let fd: Int32
    private(set) var writtenFrames: Int = 0
    private var closed = false

    static func makeHeader(sampleRate: Double, channels: Int, dataBytes: UInt32) -> Data {
        let bitsPerSample: UInt16 = 32
        let bytesPerSample: UInt16 = 4
        let blockAlign = UInt16(channels) * bytesPerSample
        let srInt = UInt32(max(1.0, sampleRate.rounded()))
        let byteRate = srInt * UInt32(blockAlign)
        let riffSize = UInt32(36) &+ dataBytes

        var data = Data(capacity: 44)
        func appendLE<T: FixedWidthInteger>(_ v: T) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        data.append(contentsOf: "RIFF".utf8)
        appendLE(riffSize)
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        appendLE(UInt32(16))
        appendLE(UInt16(3)) // IEEE float32
        appendLE(UInt16(channels))
        appendLE(srInt)
        appendLE(byteRate)
        appendLE(blockAlign)
        appendLE(bitsPerSample)
        data.append(contentsOf: "data".utf8)
        appendLE(dataBytes)
        return data
    }

    init(path: String, sampleRate: Double, channels: Int) throws {
        self.path = path
        self.sampleRate = sampleRate
        self.channels = max(1, channels)
        let openFD = Darwin.open(path, O_WRONLY | O_CREAT | O_TRUNC, 0o644)
        guard openFD >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        self.fd = openFD
        let header = StreamingWavWriter.makeHeader(sampleRate: sampleRate, channels: self.channels, dataBytes: 0)
        header.withUnsafeBytes { raw in
            _ = Darwin.write(openFD, raw.baseAddress, raw.count)
        }
    }

    func appendFloats(_ ptr: UnsafePointer<Float>, count: Int) {
        guard !closed, count > 0 else { return }
        let bytes = count * MemoryLayout<Float>.size
        var offset = 0
        let raw = UnsafeRawPointer(ptr)
        while offset < bytes {
            let n = Darwin.write(fd, raw.advanced(by: offset), bytes - offset)
            if n <= 0 { break }
            offset += n
        }
        writtenFrames += count / channels
    }

    func close() {
        guard !closed else { return }
        closed = true
        let totalBytes64 = UInt64(writtenFrames) * UInt64(channels) * 4
        let clampedBytes = UInt32(min(totalBytes64, UInt64(UInt32.max - 44)))
        let header = StreamingWavWriter.makeHeader(
            sampleRate: sampleRate,
            channels: channels,
            dataBytes: clampedBytes
        )
        _ = Darwin.lseek(fd, 0, SEEK_SET)
        header.withUnsafeBytes { raw in
            _ = Darwin.write(fd, raw.baseAddress, raw.count)
        }
        _ = Darwin.close(fd)
    }

    deinit {
        close()
    }
}

func trimWavLeadingFrames(path: String, trimFrames: Int, sampleRate: Double, channels: Int) -> Int {
    guard trimFrames > 0 else { return 0 }
    let url = URL(fileURLWithPath: path)
    guard let data = try? Data(contentsOf: url), data.count > 44 else { return 0 }
    let frameBytes = max(1, channels) * 4
    let pcmBytes = data.count - 44
    let totalFrames = pcmBytes / frameBytes
    let actualTrim = min(trimFrames, max(0, totalFrames - 1))
    guard actualTrim > 0 else { return 0 }

    let cutOffset = 44 + actualTrim * frameBytes
    let remainingPCM = data.subdata(in: cutOffset..<data.count)
    let header = StreamingWavWriter.makeHeader(
        sampleRate: sampleRate,
        channels: channels,
        dataBytes: UInt32(remainingPCM.count)
    )
    var out = Data(capacity: 44 + remainingPCM.count)
    out.append(header)
    out.append(remainingPCM)
    try? out.write(to: url)
    return actualTrim
}

var stopRequested = false

func installSignalHandlers() {
    signal(SIGTERM) { _ in stopRequested = true }
    signal(SIGINT) { _ in stopRequested = true }
}

func segmentOutputPath(basePath: String, segIndex: Int, sampleRate: Double) -> String {
    if segIndex == 1 { return basePath }
    let url = URL(fileURLWithPath: basePath)
    let ext = url.pathExtension.isEmpty ? "wav" : url.pathExtension
    let stem = url.deletingPathExtension().path
    let srInt = Int(sampleRate.rounded())
    return String(format: "%@_seg%02d_%dHz.%@", stem, segIndex, srInt, ext)
}

// MARK: - Active Single Tap Pipeline (Lock-free SPSC + Clock Anchor + Live SR Rollover)

@available(macOS 14.2, *)
final class ActiveTapInstance: @unchecked Sendable {
    let probeID: String
    let mode: String
    let baseOutputPath: String
    let targetDesc: String
    let clockDeviceUID: String?
    let clockDeviceID: AudioObjectID?
    let durationS: Double

    private var tapDesc: CATapDescription
    private var tapID: AudioObjectID = kAudioObjectUnknown
    private var aggDeviceID: AudioObjectID = kAudioObjectUnknown
    private var procID: AudioDeviceIOProcID?
    private var ring: LockFreeSPSCRing!
    private var writer: StreamingWavWriter?
    private var writerThread: Thread?

    private let ioQueue: DispatchQueue
    private let runningFlag = AtomicInt64Box(0)
    private let srChangedFlag = AtomicInt64Box(0)
    private let firstHostTimeAtomic = AtomicInt64Box(0)
    private let capturedFramesAtomic = AtomicInt64Box(0)
    private var targetFrames: Int = Int.max

    private(set) var sampleRate: Double = 48000.0
    private(set) var channels: Int = 2
    private var isNonInterleaved: Bool = false
    private(set) var segments: [SegmentEntry] = []
    private var segIndex: Int = 0
    private var totalDropped: Int = 0
    private var totalFramesAllSegments: Int = 0
    private var overallFirstHostTimeNs: UInt64 = 0

    init(
        probeID: String,
        mode: String,
        baseOutputPath: String,
        targetDesc: String,
        tapDesc: CATapDescription,
        clockDeviceUID: String?,
        clockDeviceID: AudioObjectID?,
        durationS: Double
    ) {
        self.probeID = probeID
        self.mode = mode
        self.baseOutputPath = baseOutputPath
        self.targetDesc = targetDesc
        self.tapDesc = tapDesc
        self.clockDeviceUID = clockDeviceUID
        self.clockDeviceID = clockDeviceID
        self.durationS = durationS
        self.ioQueue = DispatchQueue(label: "com.sdm-lab-audio-mcp.tap-io.\(probeID)")
    }

    func startSegment() throws {
        segIndex += 1
        srChangedFlag.storeRelaxed(0)
        firstHostTimeAtomic.storeRelaxed(0)

        var newTapID: AudioObjectID = kAudioObjectUnknown
        let createStatus = AudioHardwareCreateProcessTap(tapDesc, &newTapID)
        guard createStatus == noErr, newTapID != kAudioObjectUnknown else {
            throw NSError(
                domain: "CoreAudioTap",
                code: Int(createStatus),
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "AudioHardwareCreateProcessTap failed (OSStatus=\(createStatus)). Check macOS 'System Audio Recording Only' permission."
                ]
            )
        }
        self.tapID = newTapID

        let tapUID = getCFStringProperty(newTapID, selector: kAudioTapPropertyUID)
        var asbd = AudioStreamBasicDescription()
        var asbdSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        var fmtAddr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let fmtStatus = AudioObjectGetPropertyData(newTapID, &fmtAddr, 0, nil, &asbdSize, &asbd)
        guard fmtStatus == noErr else {
            throw NSError(
                domain: "CoreAudioTap",
                code: Int(fmtStatus),
                userInfo: [NSLocalizedDescriptionKey: "Failed to query kAudioTapPropertyFormat (OSStatus=\(fmtStatus))"]
            )
        }

        self.sampleRate = asbd.mSampleRate > 0 ? asbd.mSampleRate : 48000.0
        self.channels = max(1, Int(asbd.mChannelsPerFrame))
        self.isNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0

        if durationS > 0 {
            let remainingS = max(0.05, durationS - Double(totalFramesAllSegments) / self.sampleRate)
            self.targetFrames = Int((remainingS * self.sampleRate).rounded())
        } else {
            self.targetFrames = Int.max
        }
        self.capturedFramesAtomic.storeRelaxed(0)

        // Build Aggregate Device with optional Clock Anchor to eliminate 48 kHz resampling & drift
        let aggUID = "com.sdm-lab-audio-mcp.agg.\(UUID().uuidString)"
        var aggDesc: [String: Any] = [
            kAudioAggregateDeviceNameKey as String: "sdm-lab-probe-\(probeID)",
            kAudioAggregateDeviceUIDKey as String: aggUID,
            kAudioAggregateDeviceIsPrivateKey as String: true,
            kAudioAggregateDeviceTapAutoStartKey as String: true,
            kAudioAggregateDeviceTapListKey as String: [
                [
                    kAudioSubTapUIDKey as String: tapUID,
                    kAudioSubTapDriftCompensationKey as String: true,
                ]
            ],
        ]
        if let clockUID = clockDeviceUID, !clockUID.isEmpty {
            aggDesc[kAudioAggregateDeviceClockDeviceKey as String] = clockUID
            aggDesc[kAudioAggregateDeviceSubDeviceListKey as String] = [
                [kAudioSubDeviceUIDKey as String: clockUID]
            ]
        }

        var newAggID: AudioObjectID = kAudioObjectUnknown
        let aggStatus = AudioHardwareCreateAggregateDevice(aggDesc as CFDictionary, &newAggID)
        guard aggStatus == noErr, newAggID != kAudioObjectUnknown else {
            throw NSError(
                domain: "CoreAudioTap",
                code: Int(aggStatus),
                userInfo: [NSLocalizedDescriptionKey: "AudioHardwareCreateAggregateDevice failed (OSStatus=\(aggStatus))"]
            )
        }
        self.aggDeviceID = newAggID

        // Subscribe to live sample-rate changes on tap format & clock device
        var tapFmtListenerAddr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let currentSR = self.sampleRate
        _ = AudioObjectAddPropertyListenerBlock(newTapID, &tapFmtListenerAddr, ioQueue) { [weak self] _, _ in
            guard let self = self else { return }
            var nextAsbd = AudioStreamBasicDescription()
            var sz = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
            var a = AudioObjectPropertyAddress(
                mSelector: kAudioTapPropertyFormat,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            if AudioObjectGetPropertyData(newTapID, &a, 0, nil, &sz, &nextAsbd) == noErr {
                if nextAsbd.mSampleRate > 0 && abs(nextAsbd.mSampleRate - currentSR) > 1.0 {
                    self.srChangedFlag.storeRelease(1)
                }
            }
        }
        if let clkID = clockDeviceID {
            var srAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyNominalSampleRate,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            _ = AudioObjectAddPropertyListenerBlock(clkID, &srAddr, ioQueue) { [weak self] _, _ in
                guard let self = self else { return }
                let newSR = getScalarProperty(clkID, selector: kAudioDevicePropertyNominalSampleRate, defaultValue: currentSR)
                if newSR > 0 && abs(newSR - currentSR) > 1.0 {
                    self.srChangedFlag.storeRelease(1)
                }
            }
        }

        // Pre-allocate lock-free SPSC ring (~3 seconds) and streaming WAV writer
        let ringFloats = Int(self.sampleRate * 3.0) * self.channels
        let localRing = LockFreeSPSCRing(minFloats: ringFloats)
        self.ring = localRing
        let segPath = segmentOutputPath(basePath: baseOutputPath, segIndex: segIndex, sampleRate: self.sampleRate)
        let localWriter = try StreamingWavWriter(path: segPath, sampleRate: self.sampleRate, channels: self.channels)
        self.writer = localWriter
        self.runningFlag.storeRelease(1)

        // Start background disk-draining thread
        let t = Thread { [weak self] in
            let chunkFloats = 65536
            let scratch = UnsafeMutablePointer<Float>.allocate(capacity: chunkFloats)
            defer { scratch.deallocate() }
            while true {
                let got = localRing.pop(into: scratch, maxCount: chunkFloats)
                if got > 0 {
                    localWriter.appendFloats(scratch, count: got)
                    continue
                }
                guard let self = self, self.runningFlag.loadAcquire() != 0 else {
                    break
                }
                usleep(2_000)
            }
            // Final drain
            while true {
                let got = localRing.pop(into: scratch, maxCount: chunkFloats)
                if got <= 0 { break }
                localWriter.appendFloats(scratch, count: got)
            }
            localWriter.close()
        }
        t.name = "sdm-wav-writer-\(probeID)"
        self.writerThread = t
        t.start()

        // Install lock-free real-time IOProc
        let localNonInterleaved = self.isNonInterleaved
        let localChannels = self.channels
        let localTarget = self.targetFrames

        var newProcID: AudioDeviceIOProcID?
        let procStatus = AudioDeviceCreateIOProcIDWithBlock(&newProcID, newAggID, ioQueue) { [weak self] _, inInputData, inInputTime, _, _ in
            guard let self = self else { return }
            let cur = Int(self.capturedFramesAtomic.loadRelaxed())
            if cur >= localTarget { return }

            let list = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inInputData))
            guard !list.isEmpty else { return }

            if self.firstHostTimeAtomic.loadRelaxed() == 0 {
                let ht = inInputTime.pointee.mHostTime
                let ns = ht > 0 ? hostTimeToNanos(ht) : hostTimeToNanos(mach_absolute_time())
                self.firstHostTimeAtomic.compareAndSwap(
                    expected: 0,
                    desired: Int64(bitPattern: ns)
                )
            }

            if !localNonInterleaved {
                let buf = list[0]
                guard let ptr = buf.mData?.assumingMemoryBound(to: Float.self) else { return }
                let ch = max(1, Int(buf.mNumberChannels))
                let frames = (Int(buf.mDataByteSize) / MemoryLayout<Float>.size) / ch
                let takeFrames = min(frames, localTarget - cur)
                if takeFrames > 0 {
                    _ = localRing.pushInterleaved(ptr, count: takeFrames * ch)
                    self.capturedFramesAtomic.storeRelaxed(Int64(cur + takeFrames))
                }
            } else {
                let ch = min(localChannels, list.count)
                let frames = Int(list[0].mDataByteSize) / MemoryLayout<Float>.size
                let takeFrames = min(frames, localTarget - cur)
                if takeFrames > 0 {
                    _ = localRing.pushPlanar(list, frames: takeFrames, channels: ch)
                    self.capturedFramesAtomic.storeRelaxed(Int64(cur + takeFrames))
                }
            }
        }
        guard procStatus == noErr, let validProcID = newProcID else {
            throw NSError(
                domain: "CoreAudioTap",
                code: Int(procStatus),
                userInfo: [NSLocalizedDescriptionKey: "AudioDeviceCreateIOProcIDWithBlock failed (OSStatus=\(procStatus))"]
            )
        }
        self.procID = validProcID

        let startStatus = AudioDeviceStart(newAggID, validProcID)
        guard startStatus == noErr else {
            throw NSError(
                domain: "CoreAudioTap",
                code: Int(startStatus),
                userInfo: [NSLocalizedDescriptionKey: "AudioDeviceStart failed (OSStatus=\(startStatus))"]
            )
        }
    }

    var isSegmentDone: Bool {
        Int(capturedFramesAtomic.loadRelaxed()) >= targetFrames
    }

    var didSampleRateChange: Bool {
        srChangedFlag.loadAcquire() != 0
    }

    var firstHostTimeNs: UInt64 {
        let cur = UInt64(bitPattern: firstHostTimeAtomic.loadAcquire())
        return overallFirstHostTimeNs > 0 ? overallFirstHostTimeNs : cur
    }

    func stopSegment() {
        if let p = procID, aggDeviceID != kAudioObjectUnknown {
            _ = AudioDeviceStop(aggDeviceID, p)
            _ = AudioDeviceDestroyIOProcID(aggDeviceID, p)
            procID = nil
        }
        runningFlag.storeRelease(0)
        if let t = writerThread {
            while !t.isFinished { usleep(1_000) }
            writerThread = nil
        }
        if let w = writer {
            w.close()
            let segStart = UInt64(bitPattern: firstHostTimeAtomic.loadAcquire())
            if overallFirstHostTimeNs == 0 { overallFirstHostTimeNs = segStart }
            let dropped = ring?.totalDropped(channels: channels) ?? 0
            totalDropped += dropped
            totalFramesAllSegments += w.writtenFrames
            segments.append(
                SegmentEntry(
                    path: w.path,
                    sample_rate: w.sampleRate,
                    frames: w.writtenFrames,
                    start_host_time_ns: segStart
                )
            )
            writer = nil
        }
        if aggDeviceID != kAudioObjectUnknown {
            _ = AudioHardwareDestroyAggregateDevice(aggDeviceID)
            aggDeviceID = kAudioObjectUnknown
        }
        if tapID != kAudioObjectUnknown {
            _ = AudioHardwareDestroyProcessTap(tapID)
            tapID = kAudioObjectUnknown
        }
        ring = nil
    }

    func buildPayload(trimmedLeading: Int = 0) -> CapturePayload {
        let finalFrames = max(0, totalFramesAllSegments - trimmedLeading)
        return CapturePayload(
            status: "ok",
            mode: mode,
            output_wav: segments.first?.path ?? baseOutputPath,
            sample_rate: segments.first?.sample_rate ?? sampleRate,
            channels: channels,
            frames: finalFrames,
            duration_s: sampleRate > 0 ? Double(finalFrames) / sampleRate : 0.0,
            target_description: targetDesc,
            first_host_time_ns: overallFirstHostTimeNs,
            trimmed_leading_frames: trimmedLeading,
            dropped_frames: totalDropped,
            segments: segments,
            error: nil
        )
    }
}

@available(macOS 14.2, *)
func buildTapInstance(
    probeID: String,
    mode: String,
    pidFilter: Int32?,
    bundleFilter: String?,
    deviceUID: String?,
    deviceName: String?,
    streamIndex: Int,
    durationS: Double,
    outputPath: String
) throws -> ActiveTapInstance {
    let devices = enumerateDevices()
    let resolvedDev = resolveDevice(uid: deviceUID, name: deviceName, devices: devices)

    // Pre-flight Exclusive Hog / Non-Mixable check whenever targeting a specific device
    if let dev = resolvedDev, (dev.is_non_mixable || dev.hog_pid > 0) {
        throw NSError(
            domain: "CoreAudioTap",
            code: -1,
            userInfo: [
                NSLocalizedDescriptionKey:
                    "Device '\(dev.name)' is locked in Exclusive Hog / Non-Mixable Integer mode (hog_pid=\(dev.hog_pid), format=\(dev.stream_format_summary)). macOS CoreAudio Process/Device Tap cannot intercept bypassed HAL DMA streams — use dsp_tap_pipe / dsp_tap_shm / dsp_tap_file or hardware ADC (e1da_adc)."
            ]
        )
    }

    let tapDesc: CATapDescription
    var targetDesc = mode
    var clockUID: String? = resolvedDev?.uid
    var clockID: AudioObjectID? = resolvedDev?.object_id

    if mode == "global" {
        tapDesc = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
        targetDesc = "global_coreaudio_output"
        clockUID = nil
        clockID = nil
    } else if mode == "process" {
        let procs = enumerateProcesses()
        var matched: [AudioObjectID] = []
        if let pid = pidFilter {
            matched = procs.filter { $0.pid == pid }.map { $0.object_id }
            targetDesc = "pid:\(pid)"
        } else if let bid = bundleFilter?.lowercased() {
            matched = procs.filter { $0.bundle_id.lowercased().contains(bid) }.map { $0.object_id }
            targetDesc = "bundle:\(bundleFilter ?? "")"
        }
        guard !matched.isEmpty else {
            throw NSError(
                domain: "CoreAudioTap",
                code: -2,
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "No active CoreAudio process matched filter (\(targetDesc)). Ensure the app is running and producing audio."
                ]
            )
        }
        if let dev = resolvedDev {
            // Stream-scoped process tap anchored to target device clock!
            tapDesc = CATapDescription(
                __processes: matched.map { NSNumber(value: $0) },
                andDeviceUID: dev.uid,
                withStream: streamIndex
            )
            targetDesc += " @ \(dev.name)"
        } else {
            tapDesc = CATapDescription(stereoMixdownOfProcesses: matched)
        }
    } else if mode == "device" {
        guard let dev = resolvedDev else {
            throw NSError(
                domain: "CoreAudioTap",
                code: -3,
                userInfo: [NSLocalizedDescriptionKey: "No CoreAudio output device matched device-uid/device-name."]
            )
        }
        targetDesc = "\(dev.name) (\(dev.uid))"
        tapDesc = CATapDescription(__excludingProcesses: [], andDeviceUID: dev.uid, withStream: streamIndex)
    } else {
        throw NSError(
            domain: "CoreAudioTap",
            code: -4,
            userInfo: [NSLocalizedDescriptionKey: "Unsupported --mode '\(mode)'. Use global, process, or device."]
        )
    }

    tapDesc.name = "sdm-lab-audio-mcp-\(probeID)"
    tapDesc.muteBehavior = .unmuted
    tapDesc.isPrivate = true

    return ActiveTapInstance(
        probeID: probeID,
        mode: mode,
        baseOutputPath: outputPath,
        targetDesc: targetDesc,
        tapDesc: tapDesc,
        clockDeviceUID: clockUID,
        clockDeviceID: clockID,
        durationS: durationS
    )
}

@available(macOS 14.2, *)
func runCapture(args: [String]) {
    var mode = "global"
    var pidFilter: Int32?
    var bundleFilter: String?
    var deviceUID: String?
    var deviceName: String?
    var streamIndex = 0
    var durationS: Double = 2.0
    var outputPath = ""

    var i = 0
    while i < args.count {
        switch args[i] {
        case "--mode": i += 1; if i < args.count { mode = args[i] }
        case "--pid": i += 1; if i < args.count { pidFilter = Int32(args[i]) }
        case "--bundle-id": i += 1; if i < args.count { bundleFilter = args[i] }
        case "--device-uid": i += 1; if i < args.count { deviceUID = args[i] }
        case "--device-name": i += 1; if i < args.count { deviceName = args[i] }
        case "--stream": i += 1; if i < args.count { streamIndex = Int(args[i]) ?? 0 }
        case "--duration": i += 1; if i < args.count { durationS = Double(args[i]) ?? 2.0 }
        case "--output": i += 1; if i < args.count { outputPath = args[i] }
        default: break
        }
        i += 1
    }

    guard !outputPath.isEmpty else {
        failJSON("--output path is required", mode: mode, output: outputPath)
    }

    let inst: ActiveTapInstance
    do {
        inst = try buildTapInstance(
            probeID: "single",
            mode: mode,
            pidFilter: pidFilter,
            bundleFilter: bundleFilter,
            deviceUID: deviceUID,
            deviceName: deviceName,
            streamIndex: streamIndex,
            durationS: durationS,
            outputPath: outputPath
        )
        try inst.startSegment()
    } catch {
        failJSON(error.localizedDescription, mode: mode, output: outputPath)
    }

    installSignalHandlers()
    let tStart = Date()
    let maxWall = durationS > 0 ? (durationS + 2.0) : 3600.0

    while !stopRequested {
        if inst.isSegmentDone { break }
        if Date().timeIntervalSince(tStart) >= maxWall { break }
        if inst.didSampleRateChange {
            inst.stopSegment()
            usleep(50_000)
            do {
                try inst.startSegment()
            } catch {
                break
            }
        }
        usleep(10_000)
    }

    inst.stopSegment()
    emitJSON(inst.buildPayload())
}

@available(macOS 14.2, *)
func runCaptureMulti(args: [String]) {
    var specPath = ""
    var i = 0
    while i < args.count {
        if args[i] == "--spec-json", i + 1 < args.count {
            specPath = args[i + 1]
            i += 1
        }
        i += 1
    }
    guard !specPath.isEmpty,
          let data = try? Data(contentsOf: URL(fileURLWithPath: specPath)),
          let spec = try? JSONDecoder().decode(MultiTapSpecFile.self, from: data)
    else {
        emitJSON(MultiCapturePayload(status: "error", common_start_host_time_ns: 0, results: [], error: "Invalid --spec-json"))
        exit(1)
    }

    var active: [ActiveTapInstance] = []
    var preErrors: [MultiTapResultItem] = []

    for item in spec.taps {
        do {
            let inst = try buildTapInstance(
                probeID: item.probe_id,
                mode: item.mode,
                pidFilter: item.pid,
                bundleFilter: item.bundle_id,
                deviceUID: item.device_uid,
                deviceName: item.device_name,
                streamIndex: item.stream_index ?? 0,
                durationS: item.duration_s,
                outputPath: item.output_wav
            )
            active.append(inst)
        } catch {
            preErrors.append(
                MultiTapResultItem(
                    probe_id: item.probe_id,
                    payload: CapturePayload(
                        status: "error",
                        mode: item.mode,
                        output_wav: item.output_wav,
                        sample_rate: 0,
                        channels: 0,
                        frames: 0,
                        duration_s: 0,
                        target_description: "",
                        first_host_time_ns: 0,
                        trimmed_leading_frames: 0,
                        dropped_frames: 0,
                        segments: [],
                        error: error.localizedDescription
                    )
                )
            )
        }
    }

    var started: [ActiveTapInstance] = []
    for inst in active {
        do {
            try inst.startSegment()
            started.append(inst)
        } catch {
            preErrors.append(
                MultiTapResultItem(
                    probe_id: inst.probeID,
                    payload: CapturePayload(
                        status: "error",
                        mode: inst.mode,
                        output_wav: inst.baseOutputPath,
                        sample_rate: 0,
                        channels: 0,
                        frames: 0,
                        duration_s: 0,
                        target_description: inst.targetDesc,
                        first_host_time_ns: 0,
                        trimmed_leading_frames: 0,
                        dropped_frames: 0,
                        segments: [],
                        error: error.localizedDescription
                    )
                )
            )
        }
    }

    installSignalHandlers()
    let maxDur = started.map(\.durationS).max() ?? 2.0
    let tStart = Date()
    let maxWall = maxDur > 0 ? (maxDur + 2.5) : 3600.0

    while !stopRequested && !started.isEmpty {
        if started.allSatisfy({ $0.isSegmentDone }) { break }
        if Date().timeIntervalSince(tStart) >= maxWall { break }
        for inst in started where inst.didSampleRateChange {
            inst.stopSegment()
            usleep(30_000)
            try? inst.startSegment()
        }
        usleep(10_000)
    }

    for inst in started { inst.stopSegment() }

    // Hardware mHostTime alignment: trim leading frames of earlier taps to max(first_host_time_ns)
    let validStarts = started.map(\.firstHostTimeNs).filter { $0 > 0 }
    let commonStartNs = validStarts.max() ?? 0

    var results = preErrors
    for inst in started {
        var trimmed = 0
        if commonStartNs > 0, inst.firstHostTimeNs > 0, commonStartNs > inst.firstHostTimeNs,
           let firstSeg = inst.segments.first
        {
            let deltaS = Double(commonStartNs - inst.firstHostTimeNs) * 1e-9
            let trimFrames = Int((deltaS * firstSeg.sample_rate).rounded())
            if trimFrames > 0 {
                trimmed = trimWavLeadingFrames(
                    path: firstSeg.path,
                    trimFrames: trimFrames,
                    sampleRate: firstSeg.sample_rate,
                    channels: inst.channels
                )
            }
        }
        results.append(MultiTapResultItem(probe_id: inst.probeID, payload: inst.buildPayload(trimmedLeading: trimmed)))
    }

    emitJSON(
        MultiCapturePayload(
            status: started.isEmpty ? "error" : "ok",
            common_start_host_time_ns: commonStartNs,
            results: results,
            error: started.isEmpty ? "All multi-tap probes failed to start" : nil
        )
    )
}

// Entrypoint
let cliArgs = Array(CommandLine.arguments.dropFirst())
let cmd = cliArgs.first ?? "list"

if cmd == "list" {
    let osVer = ProcessInfo.processInfo.operatingSystemVersionString
    var supported = false
    if #available(macOS 14.2, *) { supported = true }
    emitJSON(
        ListPayload(
            status: "ok",
            macos_version: osVer,
            process_tap_supported: supported,
            devices: enumerateDevices(),
            processes: enumerateProcesses()
        )
    )
} else if cmd == "capture" {
    if #available(macOS 14.2, *) {
        runCapture(args: Array(cliArgs.dropFirst()))
    } else {
        failJSON("Lock-free CoreAudio Tap capture requires macOS 14.2+ (Intel or Apple Silicon)", mode: "capture")
    }
} else if cmd == "capture-multi" {
    if #available(macOS 14.2, *) {
        runCaptureMulti(args: Array(cliArgs.dropFirst()))
    } else {
        emitJSON(MultiCapturePayload(status: "error", common_start_host_time_ns: 0, results: [], error: "Requires macOS 14.2+ (Intel or Apple Silicon)"))
        exit(1)
    }
} else {
    failJSON("Unknown command '\(cmd)'. Use 'list', 'capture', or 'capture-multi'.")
}
