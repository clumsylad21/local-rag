# Atlas AI PC family overview

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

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
