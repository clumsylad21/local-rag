# Atlas power and thermal management reference

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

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
