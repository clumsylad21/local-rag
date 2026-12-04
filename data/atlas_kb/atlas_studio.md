# Atlas Studio hardware specification

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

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
