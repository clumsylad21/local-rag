# Atlas Runtime driver compatibility

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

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
