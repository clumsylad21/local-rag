# Atlas local assistant security and privacy policy

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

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
