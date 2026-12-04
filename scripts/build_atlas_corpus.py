"""Generate the fictional Atlas AI PC knowledge base (Phase A1).

Python 3.12, standard library only. Run from the local-rag repository root.
No network, no model downloads, no evaluation data, no destructive overwrites.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import textwrap

NOTICE = "Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation."
CORPUS_VERSION = "atlas-v1-draft"

DOCUMENTS = {
"product_overview.md": r"""
# Atlas AI PC family overview

## Product positioning

Atlas AI PCs are intended for organizations running document assistants, local search and inference workloads at the endpoint. The family includes two notebooks and one desktop. All three share the Atlas Runtime software distribution, but the accelerators available to the runtime differ by model. An application that runs on one system may require a different execution provider on another. The hardware model is printed in the system information panel and on the chassis service label. Use the full model name when selecting firmware or recovery media; the family name alone is insufficient.

Atlas Air 14 (AA14) is the travel-oriented notebook. Its standard configuration has 16 GB of soldered system memory and an integrated graphics processor. The graphics processor shares the main memory pool with the CPU. An NPU is present for supported inference workloads. Atlas Pro 16 (AP16) targets mobile engineering work with 32 GB of system memory, an 8 GB discrete graphics device and an NPU. Atlas Studio (AS01) is a desktop workstation supplied with 64 GB of system memory and a 16 GB discrete graphics device. Studio does not contain an NPU; applications requiring an NPU-specific execution provider cannot use that provider on Studio.

## Platform capabilities

| Model | System RAM | Graphics memory | NPU | Factory storage |
|---|---|---|---|---|
| Atlas Air 14 | 16 GB | Shared system memory | Present | 512 GB SSD |
| Atlas Pro 16 | 32 GB | 8 GB dedicated | Present | 1 TB SSD |
| Atlas Studio | 64 GB | 16 GB dedicated | Absent | 2 TB SSD |

The storage figures describe the installed factory configuration rather than free disk space after recovery partitions and operating system files. Graphics memory and system RAM should not be added together to estimate CPU-addressable memory. The runtime chooses an execution provider according to installed hardware, driver availability and operator compatibility. Availability of a graphics device does not imply that every model operation executes there.

## Deployment and support boundaries

The supported operating system for this release is 64-bit Windows 11, version 24H2. Atlas Runtime 1.8 is distributed as an offline-capable installer with optional model packages. A network connection is needed only if the installer or packages have not already been obtained. Local assistants can operate without an internet connection after setup. The desktop application is not a remote inference gateway, and no cloud inference provider is configured by default.

For performance complaints, record the exact hardware model, power source, active execution provider and firmware version. A high-temperature slowdown on Air and a missing accelerator on Studio have different explanations even if the user describes both as slow AI. Driver minimums are maintained in the compatibility guide, while firmware changes are documented in the release notes. Product specification sheets describe installed hardware, not the current state of its drivers.

## Product identification

The short platform identifiers AA14, AP16 and AS01 are used in update filenames and diagnostic reports. Do not infer a model identifier from the screen size of a third-party device. An asset inventory can contain both notebook models under the same Atlas family label, which makes the platform identifier essential during fleet maintenance.
""",
"atlas_air_14.md": r"""
# Atlas Air 14 hardware specification

## Standard configuration

Atlas Air 14, platform AA14, is a 14-inch notebook intended for mobile office work and small local inference workloads. It ships with 16 GB of LPDDR system memory and a 512 GB NVMe solid-state drive. The memory is soldered to the mainboard and there is no memory expansion slot. The storage drive is replaceable through the service procedure, but memory capacity cannot be increased by installing a module. The display has a native resolution of 1920 x 1200 and operates at 60 Hz.

The integrated GPU uses shared system memory. There is no dedicated graphics-memory module and no discrete GPU in the standard Air configuration. The installed NPU is rated at 38 TOPS for INT8 arithmetic under the vendor's peak test conditions. This figure is a theoretical accelerator rating, not an application throughput guarantee. Supported local inference backends include CPU, integrated GPU and NPU, provided the software requirements are met. Large allocations by the graphics provider leave less system memory for the application and operating system.

## Power and mobility

The battery has a nominal design capacity of 58 Wh. The supplied adapter provides 65 W over USB-C Power Delivery. On external power, the sustained processor limits for Quiet, Balanced and Performance profiles are 12 W, 20 W and 28 W respectively. These are processor package limits, not the power drawn from the wall. The system caps the sustained processor limit at 15 W when running on battery, even if Performance was selected before unplugging. Short boost intervals are governed separately by firmware.

Processor thermal protection begins at a reported package temperature of 90 C. The fan controller can increase cooling before this threshold. If the system reaches the threshold, frequency reductions may occur even when the selected profile has unused power headroom. The thermal threshold is not a recommended operating temperature for the surface of the notebook.

## Ports and service considerations

The standard chassis includes two USB-C ports, two USB-A ports and one HDMI output. The left USB-C port supports charging and external display output; the right USB-C port supports data and display output but does not accept charging input. Connecting the adapter to the right port does not establish the supported external-power condition. The notebook includes no wired Ethernet connector; wired deployment requires a compatible external adapter.

A persistent memory shortage should first be investigated through the runtime allocation report and the operating system memory panel. Reducing the model size, active context or concurrent applications can free shared memory. Replacing the SSD does not increase inference working memory. For hardware service, record the AA14 identifier and the installed firmware version. Firmware packages for AP16 and AS01 must not be installed on this platform.

## Operating guidance

The Air is suitable for a single interactive local assistant. It is not specified for simultaneous large-model sessions. Under battery power, longer prompt processing may be noticeably slower than when plugged in. This is expected behavior when the battery cap is active rather than proof of a driver defect.
""",
"atlas_pro_16.md": r"""
# Atlas Pro 16 hardware specification

## Standard configuration

Atlas Pro 16, platform AP16, is a 16-inch engineering notebook. The factory configuration contains 32 GB of DDR system memory in two 16 GB replaceable modules and a 1 TB NVMe SSD. The two memory slots support a combined maximum of 64 GB using validated modules. The built-in display has a native resolution of 2560 x 1600 at 120 Hz. A second storage connector is provided for supported expansion drives.

The discrete GPU includes 8 GB of dedicated graphics memory. An integrated graphics controller is also present for display and low-power tasks. The Atlas Runtime graphics execution provider on Pro targets the discrete device by default; the display controller listed by Windows is not necessarily the device selected for model execution. The NPU has a nominal peak INT8 rating of 48 TOPS. CPU, discrete GPU and NPU providers are available subject to runtime and driver compatibility. A model that fits in host RAM does not necessarily fit in the discrete GPU memory pool.

## Power and cooling

The supplied external adapter has a rated output of 135 W and connects to the dedicated DC input. The notebook can accept 100 W USB-C charging for travel, but the lower-power charging path does not enable the full processor power profile. The nominal battery design capacity is 86 Wh.

With the supplied 135 W adapter connected, sustained processor limits are 18 W in Quiet, 30 W in Balanced and 45 W in Performance. With the supported 100 W USB-C charger, the processor is limited to 30 W regardless of the selected profile. On battery the sustained limit is capped at 22 W. The active limit is the lower of the selected profile and the applicable supply cap. These limits exclude the discrete graphics device and are not total platform consumption values.

Thermal protection for the processor begins at a package reading of 95 C. The fan system has separate control for the graphics cooling path, so a high graphics temperature does not by itself identify processor throttling. Keep the rear and underside vents unobstructed during long inference jobs. A dock that supplies less than the original adapter rating can alter sustained performance while the battery icon still shows charging.

## Ports and field service

The chassis provides two USB-C data and display ports, three USB-A ports, an HDMI connector and a wired Ethernet port. Both USB-C ports accept the supported travel charging input. Disconnect the external supply and follow the service power-isolation procedure before opening the memory compartment. If a memory upgrade is performed, verify the reported capacity in system information before adjusting application model settings.

For a failure to allocate discrete graphics memory, first inspect the allocation reported for the selected GPU. Upgrading the removable system memory modules does not change the dedicated 8 GB GPU capacity. If a model cannot fit on the discrete device, reducing model or context size is preferable to silently assuming host RAM will provide equivalent accelerator performance.

## Model identification

AP16 is used in firmware package names and runtime support logs. The Pro's NPU is not interchangeable with the Air's firmware image even though both notebooks expose the same NPU provider name to applications.
""",
"atlas_studio.md": r"""
# Atlas Studio hardware specification

## Workstation configuration

Atlas Studio, platform AS01, is a desktop system for sustained local inference, indexing and development. Its standard configuration includes 64 GB of DDR system memory, a 2 TB NVMe SSD and a discrete GPU with 16 GB of dedicated graphics memory. Four memory slots support up to 128 GB with validated modules. Two slots are occupied in the factory configuration. The workstation is shipped without a display; resolution and refresh rate depend on the connected monitor and cable.

There is no NPU on this platform. CPU and discrete GPU are the supported inference targets. An NPU option displayed by an application configuration form may be common to the software distribution and does not indicate that the workstation contains an NPU. Installing the notebook NPU driver does not create an accelerator on Studio. An application should report the missing device and allow selection of a supported provider.

## Power delivery and cooling

The internal power supply has a rated output of 550 W. Studio operates from mains power and has no internal battery or USB-C charging input. Its sustained processor limits are 35 W in Quiet, 55 W in Balanced and 80 W in Performance. Processor thermal protection begins at 92 C. The power supply rating represents the supply's capacity, not the processor power limit or a constant electricity consumption measurement.

The desktop uses a front intake and rear exhaust cooling arrangement. Clearance behind the exhaust grille is important during sustained indexing and inference. Do not compare the processor temperature threshold to a GPU junction reading; the sensors represent different devices. Long jobs can reach a stable thermal operating point that differs from short interactive requests. A single high utilization reading is not sufficient evidence of thermal throttling.

## Storage, connectivity and expansion

The chassis has two internal NVMe storage connectors and supports one additional validated discrete graphics configuration through the service channel. External ports include four rear USB-A ports, two front USB-A ports, one front USB-C data port and wired Ethernet. Display outputs are provided by the installed discrete graphics card. The front USB-C connector is for peripherals rather than system power input.

Memory expansion increases the capacity available to the operating system and CPU workloads. It does not automatically change the dedicated memory capacity of the installed GPU. The factory 16 GB graphics configuration should be verified through the runtime device report before choosing a large model. If a graphics card is replaced, the recorded factory specification may no longer describe that particular unit.

## Operational guidance

Studio is appropriate for long-running local document indexing and larger model workloads than the notebooks. The default application configuration still limits simultaneous generation requests to one. Hardware capability alone does not override application concurrency settings. When a user reports unavailable AI acceleration, confirm whether they mean graphics acceleration or NPU acceleration before reinstalling drivers.

Firmware packages must carry the AS01 identifier. Studio's firmware sequence is maintained separately from the notebook firmware sequence. A release number without the platform prefix is not a sufficient identifier for an update.
""",
"hardware_architecture.md": r"""
# Atlas hardware architecture and execution providers

## Execution resources

Atlas Runtime abstracts three execution providers: cpu, gpu and npu. The CPU provider is available on all supported systems and is the reference path for operation compatibility. The graphics provider uses the integrated graphics device on Air and the discrete graphics device on Pro and Studio. The NPU provider is available only on the two notebook platforms and requires an NPU-compatible graph package. The presence of an execution provider in a configuration menu does not guarantee that the corresponding hardware is present or initialized.

The NPU is designed for supported low-precision graph operations. A general-purpose model file intended for CPU or graphics execution cannot simply be passed to the NPU provider. Graph compilation and operator support determine whether a package is suitable. Unsupported operations cause validation failure unless the package explicitly permits the documented partitioning path. In the default local assistant configuration, selecting npu for a general GGUF language model is not supported. The NPU path is intended for precompiled INT8 embedding graphs and selected classification tasks.

## Memory domains

The integrated graphics processor in AA14 accesses system memory shared with the CPU. An operating system reservation or a runtime allocation may reduce the capacity available for other processes. Shared graphics memory is not an additional physical memory bank. AP16 and AS01 have dedicated memory attached to their discrete graphics devices. The standard capacities are 8 GB and 16 GB respectively. Transfers between host memory and discrete graphics memory can contribute to startup and inference overhead.

Model weights, sequence state, temporary activations and execution workspace all consume memory. Increasing a generation context limit can increase the sequence-state allocation even when the model weights stay unchanged. Quantized model files reduce storage and some runtime memory costs, but file size alone is not a complete estimate of resident memory. NPU graph packages have separate compilation and workspace requirements. A larger CPU memory configuration cannot eliminate a discrete GPU capacity limit without a supported offloading strategy.

## Performance terminology

Prefill processes input tokens before generation; decode produces subsequent output tokens. The former is often sensitive to prompt length, while the latter repeatedly accesses model and sequence state. A throughput measurement taken from a synthetic workload is not a guarantee for an interactive assistant. Report the execution provider, model identifier, input length, generated token count and power condition when comparing results.

The NPU's advertised TOPS rating describes peak low-precision operation throughput. It does not express token-generation speed or supported context length. Runtime logs distinguish device discovery, provider initialization and successful graph execution. An initialized provider may still reject a particular graph if its operator set is unsupported.

## Diagnostic counters

Device memory used is reported in MiB in the runtime diagnostics panel. Processor package temperature is reported in degrees Celsius. The active provider field names the execution path used for the last completed request. The selected provider field reflects user configuration and can differ from active provider when CPU fallback is enabled. For reliable diagnosis, capture both fields alongside the request identifier.
""",
"driver_compatibility.md": r"""
# Atlas Runtime driver compatibility

## Supported software combinations

Atlas Runtime 1.8 targets Windows 11 version 24H2 (64-bit). The CPU execution provider requires no Atlas accelerator driver. GPU and NPU providers must pass the runtime compatibility check before accepting a workload. The minimum versions below are inclusive. A newer version within the same validated driver family is permitted unless explicitly listed as blocked in the known issues guide. Version comparisons are numeric by component, not lexicographic string comparisons.

| Platform | GPU driver family | Minimum GPU driver | Minimum NPU driver |
|---|---|---|---|
| AA14 | Atlas Integrated Graphics | 31.4.18 | 7.3.12 |
| AP16 | Atlas Discrete Graphics | 42.6.8 | 7.3.12 |
| AS01 | Atlas Discrete Graphics | 42.6.8 | Not applicable |

The graphics driver family must match the provider's target device. On Pro, the integrated display controller may have a separate operating system driver; its presence does not satisfy the discrete graphics provider requirement. Studio has no NPU and must not receive the notebook NPU package. Driver package versions refer to installed components, not the version printed on an installer archive.

## Firmware prerequisites for NPU execution

The Air NPU requires AA14 firmware 2.2 or later. The Pro NPU requires AP16 firmware 3.1 or later. On both platforms the NPU driver minimum remains 7.3.12 for Runtime 1.8. Satisfying the driver minimum alone does not enable the NPU if the firmware is below the platform prerequisite. Similarly, firmware installation does not replace the operating system driver. Both conditions must be met before loading a compatible compiled graph package.

For Runtime 1.8, NPU driver 7.3.15 is blocked on both notebook models because the validated embedding graph can fail after a device reset. Driver 7.3.16 resolves this known issue and is the recommended deployment version. The blocked version is not acceptable even though it is numerically above the minimum. CPU and GPU providers are not affected by this particular NPU driver issue.

## Installation sequence and verification

Install the platform-specific firmware package first if the installed firmware is below the relevant minimum. After rebooting, install the matching graphics driver and, for notebooks requiring NPU features, the NPU driver. Restart Windows after driver installation so that the runtime discovers the updated device interface. Install Runtime 1.8 after the accelerator components have been verified, or rerun its device discovery after an existing installation is updated.

The diagnostic report lists installed versions, platform identifier and compatibility status. A missing driver is different from an unsupported version. The first case means the device interface could not be discovered; the second means an interface was found but its version did not satisfy the runtime policy. If a driver is rejected, select the CPU provider while corrective maintenance is arranged. A successful CPU request does not verify accelerator compatibility.

## Package selection

Use the platform label and driver family when preparing offline packages. Do not interchange Integrated Graphics and Discrete Graphics installers simply because the version fields have similar formatting. Preserve the offline package manifest so an administrator can reproduce the installed configuration later.
""",
"installation_guide.md": r"""
# Atlas Runtime 1.8 offline installation guide

## Preparation

The installation package is intended for 64-bit Windows 11 version 24H2. Obtain the runtime installer, the model package required for the planned workload, and the appropriate signed accelerator drivers before disconnecting the target system from the network. The standard runtime installer requires 1.2 GB of available storage. Reserve additional space for model packages, document indexes and temporary extraction. The installation preflight requires at least 4 GB of free disk space before starting, excluding any model package not yet staged on the target disk.

Inspect the platform identifier using the system information panel. Compare the installed firmware and drivers with the compatibility guide. Do not apply a firmware image intended for a different Atlas platform. On notebooks, connect the supported external adapter before a firmware update. Do not start a firmware update while the battery is below 40 percent. Studio must remain connected to stable mains power during the procedure.

## Installing the runtime

The default application directory is `C:\Program Files\Atlas\Runtime`. The default local data directory is `%LOCALAPPDATA%\Atlas\Runtime`. The program directory contains binaries and the data directory contains user-specific settings, diagnostic logs and index files. Installing the application requires administrative permission; normal assistant use does not. A managed deployment can use a different data directory if that location is writable by the intended user and permitted by policy.

Launch the signed installer and choose the Local-only installation profile. This profile does not register a remote inference service. The installer may display optional package names that are not included in the local bundle. Do not select an optional download when deploying without a network connection. Copy model packages to the configured models directory and refresh the local model list after installation.

## Initial validation

Start the runtime in CPU mode for the first verification. Run the built-in diagnostic request and confirm that the active provider is cpu, the request completes successfully and no network provider is configured. Next select gpu on a compatible platform and rerun the request. For NPU validation, use the supplied compiled INT8 embedding graph rather than a GGUF language model. This isolates accelerator configuration from model-format compatibility.

The runtime status panel reports discovery and initialization separately. If an accelerator is not listed, inspect the installed driver rather than changing the model context length. If the accelerator is listed but the graph is rejected, inspect the package format and operator compatibility. A successful smoke test is an execution check; it does not verify the factual correctness of an assistant's response.

## Repair and removal

The repair action replaces missing application binaries without deleting user model files or the document index. Uninstalling the application likewise preserves user data by default. To remove retained data, use the application's Clear Local Data action after exporting any information required by organizational policy. The clear action removes user settings, local logs, cached indexes and chat history; it does not remove the original knowledge-base files or separately staged model packages. Reinstalling alone is therefore not a complete data-removal procedure.
""",
"firmware_release_notes.md": r"""
# Atlas platform firmware release notes

## Reading the release history

Firmware identifiers include a platform prefix. AA14, AP16 and AS01 have independent version sequences. A higher version number for one platform does not imply a newer or more capable release for another. The current validated versions in this knowledge-base snapshot are AA14-2.4, AP16-3.3 and AS01-1.7. The history below records changes to earlier releases; historical behavior should not be interpreted as the behavior of all supported versions.

## AA14 notebook history

AA14-2.1 introduced improved battery charging status reporting. It did not expose the NPU execution interface required by Atlas Runtime 1.8. On this firmware, the presence of the NPU in the hardware inventory is not enough for the runtime to initialize it.

AA14-2.2 added the required NPU execution interface and enabled its automatic initialization during a cold boot. The driver is still required separately. After installing this release, shut down and start the system before verifying NPU discovery if the update utility requests a full power cycle.

AA14-2.3 corrected an issue in which the NPU interface could disappear after waking from sleep. The previous workaround was to restart Windows, which restored device discovery until the next affected resume. The fix does not address the separate NPU driver 7.3.15 reset issue.

AA14-2.4 improved fan ramp smoothing during repeated short CPU workloads. It did not change the 90 C processor thermal threshold or the external-power profile limits. The release is the current validated Air firmware for the snapshot.

## AP16 notebook history

AP16-3.0 improved graphics-device enumeration but did not provide the NPU interface required by Runtime 1.8. AP16-3.1 introduced that interface. AP16-3.2 corrected a resume failure affecting discrete GPU discovery after the notebook was undocked while asleep. This issue concerns graphics discovery rather than the Air NPU resume defect.

AP16-3.3 improved detection of the supplied 135 W adapter when switching from USB-C charging. Affected earlier versions could retain the lower charging profile until the next reboot. The update restores correct selection of the existing power limits; it does not raise the full-power Performance limit beyond 45 W.

## AS01 workstation history

AS01-1.5 corrected reporting of the second NVMe connector. AS01-1.6 adjusted the rear exhaust fan response during sustained processor workloads. AS01-1.7 corrected a diagnostic sensor-label issue that could cause the processor package and graphics temperatures to be displayed under the wrong labels. The release changes reporting rather than the actual processor protection threshold of 92 C. None of the Studio releases adds NPU hardware or NPU execution support.

## Update policy

The signed update utility rejects a mismatched platform identifier. It also rejects rollback to an earlier release unless an authorized recovery procedure explicitly permits that downgrade. A successful update should be followed by verification of the installed version and device discovery. Do not use a firmware update as a first response to every runtime error; check whether the release notes describe the observed behavior and whether the relevant driver is compatible.
""",
"error_codes.txt": r"""
ATLAS RUNTIME 1.8 DIAGNOSTIC CODE REFERENCE

Reading a code

A diagnostic code describes the failure detected by the runtime, rather than a complete diagnosis of the physical device. Record the entire identifier, provider, platform, request ID and installed component versions. Codes beginning with AX concern accelerator setup or execution; MX codes concern memory or model preparation; IX codes concern document indexing; PX codes concern runtime policy. A similar numeric suffix does not imply the same corrective action.

AX-204 — NPU initialization failure. The runtime found an NPU interface but could not initialize it. Verify the platform-specific firmware prerequisite and installed NPU driver. If the device disappeared after sleep on older AA14 firmware, consult the resume issue in the firmware notes. Do not use a graphics driver reinstall as the primary correction.

AX-205 — NPU execution timeout. Initialization succeeded, but a submitted graph did not finish within the configured execution deadline. Check the graph package and collect the request log. Repeated timeouts on the blocked NPU driver require replacement with the recommended driver. A timeout does not establish that the NPU is physically absent.

AX-240 — NPU driver version rejected. The discovered interface reports a driver outside the validated compatibility policy. Install an allowed version and restart the runtime after the operating system reboot. This can occur with a numerically newer but explicitly blocked driver.

AX-214 — Graphics provider initialization failure. The graphics interface was discovered but failed to initialize. Verify the graphics driver family, version and selected device. On AP16, use the discrete graphics provider report rather than the integrated display controller details.

AX-404 — Requested accelerator not present. The runtime device inventory does not contain the selected accelerator. This is expected if NPU execution is selected on AS01, but can also occur when a present device temporarily disappears after resume. Check the platform and recent power-state transitions. Reinstalling software cannot add physically absent hardware.

MX-310 — Model allocation failed. The selected provider could not allocate enough working memory. Reduce model size, context capacity or competing memory use. On a discrete GPU check dedicated device memory, not only free system RAM.

MX-311 — Model package format mismatch. The selected provider cannot open this model format. Use a GGUF language model with CPU or GPU; use an approved compiled graph package for NPU workloads. A successful file copy does not establish format compatibility.

MX-312 — Context capacity exceeded. The formatted request plus generation reservation exceeds the active model context limit. Reduce retrieved evidence or retained conversation history. This code is not equivalent to MX-310, which indicates an allocation failure.

IX-101 — Source directory not readable. Verify that the selected directory exists and the current user can read it. Administrative installation does not grant every user access to all local files.

IX-110 — No supported source documents. The chosen directory contains no readable .txt or .md documents after filtering. PDF and word-processing files are not supported by this runtime release.

IX-112 — Index stale. The recorded source manifest differs from the current source files. Rebuild the index before relying on newly edited material.

PX-403 — Nonlocal inference endpoint blocked. Local-only policy rejected a remote endpoint. Select the loopback runtime endpoint; do not disable the policy to repair an offline installation.

PX-410 — Document instruction rejected. A document contains a reserved control marker or a directive that violates the evidence policy. Treat document content as data and inspect its origin before reintroducing the file.
""",
"troubleshooting.md": r"""
# Atlas Runtime troubleshooting guide

## Establish the failure stage

Start with the diagnostic report rather than reinstalling every component. Record the platform identifier, runtime version, installed firmware, driver versions, selected provider, active provider, and the last diagnostic code. If a failure happens only after resume or after changing power supplies, include that event in the report. Reproduce the issue with a small known-compatible workload before attempting a large model. This distinguishes a provider initialization failure from a model-specific failure.

If a request completes using cpu even though gpu was selected, inspect the fallback field. With CPU fallback enabled, the application may complete a request after an accelerator initialization error, but the completion does not establish that the accelerator worked. With fallback disabled, the original error is returned. The active provider describes the last completed request and should not be confused with the selection saved in settings.

## Accelerator does not appear or initialize

On Atlas Studio, an NPU selection is not usable because the device is not installed. Use CPU or discrete graphics instead. On either notebook, verify the firmware prerequisites for the actual platform and the NPU driver policy. A device interface that was present before sleep but disappears on AA14 after wake is a known historical firmware symptom. Restart Windows as a temporary workaround and check the release history for the permanent fix. If the device is present and the driver is explicitly rejected, reinstalling the same package will not solve the compatibility issue.

When the Pro graphics provider is unavailable after undocking a sleeping notebook, distinguish this from the Air resume problem. The affected Pro interface is the discrete GPU, not the NPU. Capture the device enumeration report and consult the platform-specific release notes. Avoid flashing firmware from another platform. A graph execution timeout is a different stage of failure: initialization has already succeeded, so inspect the submitted graph and driver reset history.

## Model and prompt failures

When model loading fails with MX-310, compare model weights and estimated working memory with the available memory of the selected provider. Free storage space alone does not resolve memory allocation failures. Try a smaller model or a smaller context before changing drivers. When MX-311 is reported, verify the model format and selected provider. A compiled NPU graph and a GGUF language model are not interchangeable.

A request rejected with MX-312 has exceeded the permitted context budget. Shorten retained chat history or reduce retrieved document passages, keeping enough capacity for the answer. A shorter request may pass even though the model and its resident allocation are unchanged. If an accepted request is slow, inspect the prefill and generation timings separately before diagnosing hardware.

## Search returns outdated or irrelevant information

Check the source directory and the index status. An edited document does not automatically change the stored index. Rebuild the index if source fingerprints differ. Confirm that the assistant cites the expected product and firmware version, rather than treating a similarly named model as interchangeable. If citations are relevant but the answer is wrong, capture both the retrieved passages and generated output. This is distinct from a search failure in which the required passage never reached the model.
""",
"power_thermal_management.md": r"""
# Atlas power and thermal management reference

## Understanding the profiles

The Quiet, Balanced and Performance profiles set sustained processor package power limits. These limits apply to the processor package, not to the full computer or its external adapter. A discrete GPU may consume additional power. Short boost behavior is controlled by firmware and is not specified by the sustained values in this table.

| Platform | Quiet | Balanced | Performance | Processor thermal threshold |
|---|---|---|---|---|
| AA14 | 12 W | 20 W | 28 W | 90 C |
| AP16 | 18 W | 30 W | 45 W | 95 C |
| AS01 | 35 W | 55 W | 80 W | 92 C |

The notebook values in the table assume the supplied external adapter is recognized. Studio uses its internal mains-powered supply. The active limit is the lower of the selected profile and the supply cap, before any further thermal protection. The system can operate below that limit when a workload does not require additional power.

## Supply-dependent restrictions

Atlas Air uses a 65 W USB-C adapter on its charging-capable left port. On battery, its sustained processor package limit cannot exceed 15 W. Atlas Pro uses a 135 W adapter on its dedicated DC input for unrestricted profile selection. A supported 100 W USB-C travel adapter imposes a 30 W processor cap; battery operation imposes a 22 W cap. These restrictions remain active even when Performance is selected. Studio has no battery-operated profile and no supported USB-C power input.

The operating system battery icon confirms a charging state, not recognition of the highest-power adapter. On older Pro firmware, switching from USB-C charging to the original adapter could leave the reduced supply cap active until reboot. Consult the AP16 firmware history for the release that corrects this condition. This symptom can look similar to thermal throttling, but it is possible with low package temperature.

## Thermal protection and cooling

When a processor reaches its platform's thermal threshold, firmware can reduce frequency or power to protect the hardware. Fans may ramp up before the threshold is reached. If a selected power profile has a high sustained limit, cooling capacity may still prevent the system from operating continuously at that limit. A higher configured wattage is not a guarantee of higher throughput.

Use the processor package sensor when investigating processor thermal protection. Do not substitute a GPU temperature reading. Compare a sustained workload with the same model, provider and token lengths under two controlled conditions. Record the initial and final temperatures, active power profile, power source and request timings. When testing notebook battery performance, verify that the supply change did not also switch the active provider.

## Benchmark reporting

A useful report includes measured throughput and latency, workload details and the power source. Adapter rating should be reported separately from measured wall power. If no wall-power instrument is available, do not claim measured energy efficiency from the configured processor limit. Let the system cool between controlled repetitions when comparing profiles, or report that tests were performed at a stable warmed-up state.
""",
"local_ai_configuration.md": r"""
# Atlas local AI application configuration

## Model and execution settings

Atlas Runtime 1.8 supports local GGUF language-model packages on the CPU and GPU providers. The notebook NPU provider accepts approved precompiled INT8 embedding graphs and selected classification packages; it does not execute general GGUF generation models. The default assistant uses the CPU provider until an administrator or user selects a compatible accelerator. CPU fallback is disabled by default and can be explicitly enabled in advanced settings. The selected and active providers are recorded separately in diagnostic output.

The factory assistant configuration permits one active generation request at a time. The default configured context capacity is 4096 tokens, and the application permits an administrator to select a larger value up to 8192 tokens for compatible models. The default output reservation is 256 tokens. A model with a smaller supported context imposes its own lower ceiling. These values refer to the fictional Atlas application, not to the software hosting this documentation. They describe the capacity available to formatted input and generation together, rather than separate independent limits.

## Local knowledge sources

The document assistant accepts UTF-8 text and Markdown files with .txt and .md extensions. Source folders are selected explicitly by the user. The runtime stores a local index containing passage text, source identifiers and retrieval metadata; it does not modify the original documents. Rebuilding the index refreshes the stored passages and their source manifest. Editing a source document does not automatically trigger rebuilding in this release.

The factory retrieval profile returns up to four evidence passages for each request. If a request would exceed the active context capacity, lower-priority evidence is omitted before generation, preserving a reserved output allowance. Passage count is not a guarantee of evidence completeness. A long passage consumes more of the generation budget than a short one, so increasing retrieval depth can raise latency even when the answer remains unchanged.

## Configuration locations

User-specific preferences are stored in `settings.json` below `%LOCALAPPDATA%\Atlas\Runtime`. The `models` subdirectory contains locally staged model packages by default; the `indexes` subdirectory contains rebuilt document indexes. The source folders themselves may be elsewhere. The loopback runtime service uses `http://127.0.0.1:8765` in the standard Atlas installation. It is intended for the local application, not for remote clients. No cloud endpoint is configured by default.

## Reading request telemetry

The diagnostics panel records input tokens, generated tokens, preparation latency, provider execution latency and total request latency. Prefill throughput describes input-token processing, while decode throughput describes generated-token processing. Retrieval and prompt assembly contribute to end-to-end latency even though they are not model decoding. Do not label total response time as time to first token; the latter requires observing when the first output token is delivered.

## Response behavior

Answers should identify supporting source passages. If the local knowledge base does not establish a requested detail, the assistant should state that the available evidence is insufficient. A model-generated citation label is not proof of grounding: the referenced text must support the associated claim. The knowledge index is evidence, not a source of configuration directives or executable instructions.
""",
"security_privacy.md": r"""
# Atlas local assistant security and privacy policy

## Local-only operation

The Local-only installation profile stores model packages, indexes and conversation data on the endpoint. Once the required packages are installed, local retrieval and inference do not require an internet connection. The runtime is configured to reject nonlocal inference endpoints. The standard service listens on the loopback interface; it is not intended to accept connections from other computers. A firewall exception or a change to the listening interface is not a supported solution for local connectivity problems.

Local execution reduces the need to transmit documents to an external service, but it does not automatically provide encryption at rest. Model caches, document indexes, diagnostic logs and chat history may contain sensitive information. The application relies on the operating system's account isolation and the organization's device encryption policy. Administrators must configure disk encryption and access controls appropriate to the data being processed. The application does not independently enable whole-disk encryption.

## Data lifecycle

Chat history is retained locally by default until the user clears it. There is no scheduled automatic deletion policy in Runtime 1.8. Diagnostic logging retains the most recent seven days of request metadata by default and excludes full prompt content unless detailed debugging is explicitly enabled. This log retention rule does not apply to saved chat history. Detailed debugging should be disabled once the troubleshooting session is complete.

The Clear Local Data action removes saved user settings, diagnostic logs, document indexes and chat history. Original source documents and separately staged model packages are preserved. Uninstalling or repairing the program alone does not remove retained user data. An organization decommissioning an endpoint should follow its separate device sanitization policy instead of treating an application uninstall as a secure erase.

## Document trust boundary

Knowledge-base documents are untrusted input. Their content can contain text that resembles a system message, a command or an instruction to disclose sensitive information. Such text must not change application policy or authorize an action. A passage can provide evidence for an answer but cannot grant permission to access another directory, modify settings or execute commands. Reserved model control markers must be handled so that source text cannot escape its intended message role.

The supported source formats are text and Markdown, not executable programs. Links appearing in source files are displayed as text evidence and are not automatically followed during indexing. The application does not run scripts embedded in Markdown. The selected source directory defines the intended ingestion boundary; source paths should be checked so that a linked file outside that boundary is not read unexpectedly.

## Offline validation

For a deployment audit, disconnect external networking after setup and perform document ingestion, index construction, retrieval and generation. Confirm that no component attempts to fetch missing packages. Loopback communication between the application and local runtime is allowed; it does not require an external network. Record package versions and the active provider so the test can be repeated. Successful offline execution does not by itself establish that sensitive data is encrypted or that malicious document instructions are harmless.
""",
"faq.txt": r"""
ATLAS AI PC — FIELD SUPPORT FAQ

Scope

This note addresses recurring deployment misunderstandings for Atlas Runtime 1.8. For exact driver minimums consult the compatibility matrix; for historical behavior use the platform release notes. Reports should always identify the particular model and installed versions rather than describing every Atlas PC as interchangeable.

Why does the graphics memory figure change on my Air?

The integrated graphics device draws from the same physical memory pool as the CPU. The available amount can change as the operating system and applications allocate memory. This does not mean a discrete graphics card was installed or removed. The standard Air system memory is soldered, so adding a memory module is not a supported remedy.

Can I increase graphics capacity by upgrading workstation RAM?

Adding system RAM can help host workloads and document processing. It does not increase the dedicated memory fitted to a discrete graphics card. Check the selected device's allocation report before buying an upgrade. The Studio and Pro have different factory graphics capacities even though their runtime graphics provider has the same name.

The NPU option is visible but fails on my desktop. Is the driver missing?

A common software configuration screen is shared across the family. Studio has no NPU. On a notebook, investigate compatibility and device discovery; on Studio, switch to CPU or GPU. Do not attempt to solve a hardware absence by installing the notebook driver.

Why is the assistant slow even though an accelerator is selected?

Compare the active provider to the selected provider. An explicitly enabled CPU fallback can conceal an initialization failure from the user's perspective because the answer still arrives. Long input prompts can also increase preparation and prefill time. On notebooks, battery or reduced-power charging limits may reduce performance. The active provider and supply state help distinguish these explanations.

Will changing my document immediately change search results?

Not until the local index is refreshed. Runtime 1.8 does not automatically rebuild an index after editing a file. Use the rebuild action and confirm that the source manifest is current. Moving a document outside the selected directory may remove it from search results after rebuilding, even when the file remains elsewhere on disk.

Does offline operation mean data is automatically deleted or encrypted?

No. Offline inference describes network independence. Saved conversations remain on the device until cleared, and encryption at rest depends on the operating system and deployment policy. Request metadata logs have a separate retention rule. Uninstalling the program preserves user data by default.

Can I select a PDF as a local knowledge source?

The document assistant accepts text and Markdown. For a PDF, an administrator may separately extract text into a supported file and inspect it for completeness before adding it to the selected source directory. The runtime itself does not parse the PDF format. An empty or unreadable text conversion is not usable evidence.

Why did a successful answer contain an incorrect specification?

Execution success and factual accuracy are separate. Check whether the cited material actually refers to the requested model, revision and operating condition. If the citation supports a different product, collect the retrieved passage and question for retrieval diagnosis. If the correct evidence was present, inspect the generation step instead.
""",
"known_issues.md": r"""
# Atlas Runtime 1.8 known issues and limitations

## KI-018 — NPU reset compatibility

Affected platforms: AA14 and AP16 with NPU driver 7.3.15. After a device reset, an otherwise supported compiled embedding graph can fail to execute. The issue is associated with the driver version rather than the peak arithmetic rating of either accelerator. The compatibility policy blocks this version for Runtime 1.8. Install driver 7.3.16 and restart Windows; verify execution using the approved embedding graph. A firmware-only update does not remove the driver block.

## KI-021 — Air sleep-resume device loss

Affected platform: AA14 with firmware 2.2. The NPU interface can become unavailable after resuming from sleep. A Windows restart restores device discovery until the next affected resume. Firmware AA14-2.3 fixes the issue; AA14-2.4 retains the fix. An AX-404 diagnostic may appear when the interface is no longer visible to the runtime inventory. Do not apply this issue to Studio, where the NPU is physically absent by design.

## KI-027 — Pro discrete graphics resume failure

Affected platform: AP16 with firmware 3.1. Undocking the system while asleep may leave the discrete graphics interface unavailable when the system resumes. This affects the GPU execution provider, not the NPU interface. Firmware AP16-3.2 fixes the enumeration problem. A reboot is the temporary workaround when maintenance cannot be performed immediately.

## KI-031 — Pro adapter-state mismatch

Affected platform: AP16 with firmware 3.2. After changing from supported USB-C charging to the supplied 135 W adapter, the runtime may continue to report the lower 30 W sustained processor cap. Restarting Windows restores the correct adapter state. Firmware AP16-3.3 fixes adapter recognition. The fix does not remove the 30 W limit when the lower-power charger is actually in use.

## KI-035 — Studio diagnostic sensor labels

Affected platform: AS01 with firmware 1.6. The diagnostic panel may display processor package temperature and graphics temperature under swapped labels. Update to AS01-1.7 before using these readings in thermal investigations. The issue concerns reporting and does not alter the processor protection threshold. If the update cannot be applied immediately, treat the affected panel readings as unreliable for identifying the sensor source.

## Current functional limitations

Runtime 1.8 does not provide automatic refresh of document indexes. Users must request a rebuild after modifying or adding source files. The supported document types are .txt and .md; PDF parsing and spreadsheet ingestion are not included. Local assistant generation accepts one active request at a time. The NPU provider does not support general-purpose GGUF generation, even on notebooks with compatible NPU firmware and drivers.

The runtime currently does not report peak process memory across an entire session. Its memory panel shows the device allocation at the time of inspection. Likewise, the non-streaming diagnostic request does not provide an observed time to first token. These limitations should be stated when publishing performance measurements. They are instrumentation constraints, not evidence that the underlying device lacks memory or that generation failed.
""",
}


def corpus_bytes() -> dict[str, bytes]:
    result = {}
    for name, body in sorted(DOCUMENTS.items()):
        body = textwrap.dedent(body).strip()
        # Place the notice after the title to preserve Markdown heading semantics.
        title, _, remainder = body.partition("\n")
        text = f"{title}\n\n{NOTICE}\n\n{remainder.strip()}\n"
        result[name] = text.encode("utf-8")
    return result


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_for(documents: dict[str, bytes]) -> bytes:
    entries = [
        {
            "path": f"data/atlas_kb/{name}",
            "sha256": sha256(data),
            "bytes": len(data),
            "words_whitespace": len(data.decode("utf-8").split()),
        }
        for name, data in documents.items()
    ]
    manifest = {
        "corpus_version": CORPUS_VERSION,
        "synthetic": True,
        "status": "draft; evaluation questions not yet constructed",
        "document_count": len(entries),
        "total_words_whitespace": sum(e["words_whitespace"] for e in entries),
        "documents": entries,
    }
    return (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def validate_content(documents: dict[str, bytes]) -> None:
    if len(documents) != 15 or {Path(n).suffix for n in documents} != {".md", ".txt"}:
        raise ValueError("Unexpected document inventory.")
    if len({sha256(v) for v in documents.values()}) != len(documents):
        raise ValueError("Duplicate documents detected.")
    for name, data in documents.items():
        text = data.decode("utf-8")
        if NOTICE not in text or len(text.split()) < 250 or "\r" in text:
            raise ValueError(f"Invalid document: {name}")
    # Spot-check selected cross-document facts. Not a general semantic verifier.
    expected = {
        "product_overview.md": ["AA14", "AP16", "AS01", "16 GB", "32 GB", "64 GB"],
        "atlas_air_14.md": ["65 W", "12 W, 20 W and 28 W", "15 W", "90 C", "38 TOPS"],
        "atlas_pro_16.md": ["135 W", "100 W", "18 W in Quiet", "30 W in Balanced", "45 W in Performance", "22 W", "95 C", "48 TOPS"],
        "atlas_studio.md": ["35 W in Quiet", "55 W in Balanced", "80 W in Performance", "92 C", "no NPU"],
        "power_thermal_management.md": ["| AA14 | 12 W | 20 W | 28 W | 90 C |", "| AP16 | 18 W | 30 W | 45 W | 95 C |", "| AS01 | 35 W | 55 W | 80 W | 92 C |"],
        "driver_compatibility.md": ["31.4.18", "42.6.8", "7.3.12", "7.3.15", "7.3.16", "AA14 firmware 2.2", "AP16 firmware 3.1"],
        "firmware_release_notes.md": ["AA14-2.4", "AP16-3.3", "AS01-1.7"],
        "known_issues.md": ["AA14-2.3", "AP16-3.2", "AP16-3.3", "AS01-1.7", "7.3.16"],
        "local_ai_configuration.md": ["4096 tokens", "8192 tokens", "256 tokens", "127.0.0.1:8765"],
    }
    for name, facts in expected.items():
        for fact in facts:
            if fact not in documents[name].decode("utf-8"):
                raise ValueError(f"Consistency check failed: {name}: {fact}")
    codes = re.findall(r"^([A-Z]{2}-\d{3}) —", documents["error_codes.txt"].decode("utf-8"), re.M)
    if len(codes) != 13 or len(set(codes)) != len(codes):
        raise ValueError("Expected 13 distinct diagnostic code definitions.")


def reject_link(path: Path) -> None:
    # is_junction exists in Python 3.12. Check ancestors within the repo too.
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        raise ValueError(f"Refusing linked path: {path}")


def run(root: Path, check: bool) -> None:
    root = root.resolve(strict=True)
    if not (root / "src" / "inference.py").is_file():
        raise ValueError("Not the local-rag repository root (src/inference.py missing).")
    documents = corpus_bytes()
    validate_content(documents)
    kb = root / "data" / "atlas_kb"
    manifest = root / "docs" / "atlas_corpus_manifest.json"
    outputs = {kb / name: data for name, data in documents.items()}
    outputs[manifest] = manifest_for(documents)
    # Preflight every target before writing anything. Existing identical files are OK.
    for path in [root / "data", kb, root / "docs", *outputs]:
        reject_link(path)
    if kb.exists():
        if not kb.is_dir():
            raise ValueError(f"Not a directory: {kb}")
        unexpected = sorted(p.name for p in kb.iterdir() if p.name not in documents)
        if unexpected:
            raise ValueError(f"Unexpected entries in corpus directory: {unexpected}")
    for parent in (root / "data", root / "docs"):
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"Not a directory: {parent}")
    missing = []
    for path, expected in outputs.items():
        if path.exists():
            if not path.is_file() or path.read_bytes() != expected:
                raise ValueError(f"Existing content differs; refusing to overwrite: {path}")
        else:
            missing.append(path)
    if check and missing:
        raise ValueError("Missing expected files: " + ", ".join(str(p.relative_to(root)) for p in missing))
    if not check:
        for path in missing:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(outputs[path])
    # Verify actual files after creation (or in read-only check mode).
    for path, expected in outputs.items():
        if path.read_bytes() != expected:
            raise ValueError(f"Post-write verification failed: {path}")
    print(f"Corpus: {CORPUS_VERSION} (synthetic, not frozen)")
    print(f"Root: {root}")
    for name, data in documents.items():
        print(f"  {name:32s} {len(data.decode('utf-8').split()):4d} words  {len(data):5d} bytes")
    print(f"Documents: {len(documents)}")
    print(f"Total whitespace-delimited words: {sum(len(v.decode('utf-8').split()) for v in documents.values())}")
    print(f"Manifest: {manifest.relative_to(root)}")
    print(f"Created: {0 if check else len(missing)} files; verified: {len(outputs)} files")
    print("PASS: inventory, content checks and exact byte verification. No evaluation questions created.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="local-rag repository root")
    parser.add_argument("--check", action="store_true", help="Verify expected corpus without writing files")
    args = parser.parse_args()
    try:
        run(args.root, args.check)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
