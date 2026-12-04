# Atlas Air 14 hardware specification

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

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
