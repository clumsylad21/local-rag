# Atlas Runtime 1.8 offline installation guide

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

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
