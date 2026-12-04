# Atlas Runtime 1.8 known issues and limitations

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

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
