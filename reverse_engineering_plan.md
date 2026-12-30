# Cloud-Game APK Reverse Engineering Plan

## Current Baseline

Target file: `天天爱消除云游戏_4.7.1.3029701_APKPure.apk`. Preliminary static findings are documented in [`apk_reverse_engineering_report.md`](apk_reverse_engineering_report.md). Evidence indicates this is a Tencent Cloud Gaming launcher/container whose gameplay executes remotely; no local Match-3 board or matching algorithm was found in inspected Java/Smali sources.

This plan aims to confirm container boundaries and understand cloud-client behavior strictly within owned or explicitly authorized test accounts, devices, and networks—excluding any steps to bypass login, integrity checks, anti-cheat, payments, or server authorization.

## Phased Execution

### Phase 1: Evidence Preservation & Baseline
- Record SHA-256 hashes, file sizes, and signing certificate details for the main APK, embedded plugin APKs, and key native libraries.
- Archive tool versions, unpack commands, timestamps, and directory manifests without modifying the original APK.

### Phase 2: Startup, Wrapper & Plugin Loading Chain
- Trace Manifest Application, Activity, Service, Provider, and process declarations.
- Map the invocation sequence from `MyWrapperProxyApplication` through `PrepareSecurefiles`, native entrypoints, host, loader, runtime, and microclient, labeling each finding as direct code evidence, config evidence, or unverified inference.

### Phase 3: Cloud-Gaming Feature Surface
- Inspect login, game allocation, session lifecycle, network quality probing, WebRTC/video, input handling, and device telemetry modules.
- Record field names and call graphs using redacted examples only (no real tokens or user data), keeping network probes distinct from security checks.

### Phase 4: Native & Integrity Static Inspection
- Inventory native architectures, imports/exports, strings, and JNI bindings relevant to startup, signatures, and plugin verification.
- Document evidence and limits without treating generic hook/crypto libraries or permissions as proof of anti-cheat; label unexamined native paths as unconfirmed.

### Phase 5: Authorized Runtime Observation
- On an isolated test device/account, record normal installation, startup, session lifecycle, and connection metadata (redacted; no plaintext credentials or PII).
- Compare runtime behavior against static code without tampering with requests, forging identity, or bypassing TLS/server validation. Remains pending unless authorized test conditions are met.

### Phase 6: Gameplay Boundary Determination
- Confirm whether board state and matching logic reside solely on the remote server. If remote, stop treating the cloud container as a local game client and limit gameplay study to normal black-box screen observation.

### Phase 7: Report & Review
- Update [`apk_reverse_engineering_report.md`](apk_reverse_engineering_report.md) with evidence citations, confidence levels, limitations, and open questions, removing any unsupported claims.

## Recommended Priority

1. Complete Phase 1 fingerprint baseline.
2. Complete Phase 2 startup/plugin loading chain.
3. Complete Phase 3 cloud-gaming module call graph.
4. Execute scoped Phase 4 native checks.
5. Run Phase 5 only with an authorized isolated test environment.
6. Finalize Phases 6 and 7.

## Risks & Limitations

- JADX output is a decompiled approximation; obfuscated or failed methods require Smali/DEX cross-checking.
- Dynamically downloaded plugins, native binaries, and remote servers may exhibit behavior absent from static packages.
- Absence of static evidence does not prove absence of runtime or server-side checks.
