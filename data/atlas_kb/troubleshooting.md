# Atlas Runtime troubleshooting guide

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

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
