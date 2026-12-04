# Atlas Pro 16 hardware specification

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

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
