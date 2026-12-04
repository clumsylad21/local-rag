"""Phase A2: build Atlas evaluation records from verified Phase A1 source bytes.
Run from local-rag root; standard library only. No inference or network required.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

# Source aliases, not indexed metadata.
DOC = dict(air='atlas_air_14.md', pro='atlas_pro_16.md', studio='atlas_studio.md', overview='product_overview.md', arch='hardware_architecture.md', driver='driver_compatibility.md', install='installation_guide.md', fw='firmware_release_notes.md', err='error_codes.txt', trouble='troubleshooting.md', issues='known_issues.md', power='power_thermal_management.md', ai='local_ai_configuration.md', sec='security_privacy.md', faq='faq.txt')
ROWS = []
def ev(doc, quote): return (doc, quote)
def add(split, cat, group, q, answer, facts, evidence=(), history=()):
    ROWS.append((split, cat, group, q, answer, facts, evidence, history))
# Each evidence group is a necessary supporting unit; list alternative spans as
# a tuple of (document alias, exact quote) pairs. Multiple groups are conjunctive.
def g(*alternatives): return alternatives
D='dev'; H='heldout'
F='direct_factual'; S='semantic_paraphrase'; I='exact_identifier'; M='multi_document'; X='distractor_heavy'; N='numerical_configuration'; U='unanswerable'; T='multi_turn'
# Development set. Fact-family labels are disjoint from held-out labels.
add(D,F,'air_display','What is the native resolution and refresh rate of the Air 14 display?','1920 x 1200 at 60 Hz.',['1920 x 1200','60 Hz'],[g(ev('air','The display has a native resolution of 1920 x 1200 and operates at 60 Hz.'))])
add(D,F,'studio_slots','How many RAM slots are occupied in a factory Atlas Studio?','Two of its four slots are occupied.',['Two occupied slots'],[g(ev('studio','Two slots are occupied in the factory configuration.'))])
add(D,F,'install_admin','Does normal use of the assistant require administrator privileges?','No; installation requires administrative permission, but normal use does not.',['Normal use does not require admin permission'],[g(ev('install','Installing the application requires administrative permission; normal assistant use does not.'))])
add(D,F,'air_ethernet','Does the Air have a built-in wired Ethernet connector?','No; a compatible external adapter is required.',['No built-in wired Ethernet','Compatible external adapter required'],[g(ev('air','The notebook includes no wired Ethernet connector; wired deployment requires a compatible external adapter.'))])
add(D,S,'memory_domains','Why does the amount of memory available to the graphics processor fluctuate on the lightweight notebook?','Its integrated GPU shares physical system RAM with the CPU; other allocations change available capacity.',['Shared physical memory','OS or application allocations change availability'],[g(ev('faq','The integrated graphics device draws from the same physical memory pool as the CPU. The available amount can change as the operating system and applications allocate memory.'),ev('arch','The integrated graphics processor in AA14 accesses system memory shared with the CPU. An operating system reservation or a runtime allocation may reduce the capacity available for other processes.'))])
add(D,S,'fallback','I picked graphics acceleration but the answer still arrives through the processor. How can that happen?','Explicitly enabled CPU fallback can allow completion after accelerator initialization fails; check selected and active providers.',['CPU fallback can permit completion after accelerator initialization failure','Check selected versus active provider'],[g(ev('trouble','With CPU fallback enabled, the application may complete a request after an accelerator initialization error, but the completion does not establish that the accelerator worked.'),ev('faq',"An explicitly enabled CPU fallback can conceal an initialization failure from the user's perspective because the answer still arrives.")),g(ev('faq','Compare the active provider to the selected provider.'))])
add(D,S,'index_refresh','I fixed a typo in a manual, but the assistant keeps quoting the old wording. What should I do?','Rebuild the local index; source edits do not automatically refresh stored passages.',['Rebuild index','No automatic refresh'],[g(ev('faq','Runtime 1.8 does not automatically rebuild an index after editing a file. Use the rebuild action and confirm that the source manifest is current.'),ev('ai','Rebuilding the index refreshes the stored passages and their source manifest. Editing a source document does not automatically trigger rebuilding in this release.'))])
add(D,S,'offline_encryption','If the assistant never sends documents over the internet, are my saved files automatically protected from someone reading the disk?','No. Local execution does not enable encryption at rest; use OS and organizational disk encryption and access controls.',['Offline execution does not guarantee encryption at rest','OS/organization must provide encryption and access controls'],[g(ev('sec','Local execution reduces the need to transmit documents to an external service, but it does not automatically provide encryption at rest.')),g(ev('sec',"Administrators must configure disk encryption and access controls appropriate to the data being processed."))])
add(D,I,'ax204','What does AX-204 mean, and which components should be checked first?','NPU interface found but initialization failed; check platform firmware prerequisite and NPU driver.',['NPU initialization failure','Check firmware prerequisite and NPU driver'],[g(ev('err','AX-204 — NPU initialization failure. The runtime found an NPU interface but could not initialize it. Verify the platform-specific firmware prerequisite and installed NPU driver.'))])
add(D,I,'mx310','What does MX-310 indicate?','The selected provider could not allocate enough working memory.',['Model/working memory allocation failure'],[g(ev('err','MX-310 — Model allocation failed. The selected provider could not allocate enough working memory.'))])
add(D,I,'ix101','What should an operator verify when IX-101 appears?','The selected directory exists and the current user can read it.',['Directory exists','Current user has read access'],[g(ev('err','IX-101 — Source directory not readable. Verify that the selected directory exists and the current user can read it.'))])
add(D,M,'studio_npu_absence','An AS01 has no usable NPU and reports AX-404. Is a notebook driver likely to fix this, and which providers can be used instead?','No. Studio physically lacks an NPU; AX-404 indicates the requested accelerator is missing from inventory. Use CPU or discrete GPU.',['AX-404 means requested accelerator not in inventory','Studio has no NPU; a driver cannot add one','CPU or discrete GPU supported'],[g(ev('err','AX-404 — Requested accelerator not present. The runtime device inventory does not contain the selected accelerator.')),g(ev('studio','There is no NPU on this platform. CPU and discrete GPU are the supported inference targets.')),g(ev('studio','Installing the notebook NPU driver does not create an accelerator on Studio.'))])
add(D,M,'pro_adapter_bug','AP16 firmware 3.2 still reports a 30 W cap after switching to the supplied adapter. What is the normal Performance limit and which update fixes the mismatch?','Normal limit is 45 W with the 135 W adapter. AP16-3.3 fixes the mismatch.',['45 W normal Performance limit','AP16-3.3 fixes mismatch'],[g(ev('pro','With the supplied 135 W adapter connected, sustained processor limits are 18 W in Quiet, 30 W in Balanced and 45 W in Performance.')),g(ev('issues','Firmware AP16-3.3 fixes adapter recognition.'))])
add(D,M,'clear_data','After removing the program, how can I delete retained application history and what happens to my original manuals?','Uninstall preserves user data by default. Clear Local Data removes chat history, settings, logs and indexes; original documents and separately staged models remain.',['Uninstall preserves user data','Clear Local Data removes chat history','Original documents remain'],[g(ev('install','Uninstalling the application likewise preserves user data by default.')),g(ev('sec','The Clear Local Data action removes saved user settings, diagnostic logs, document indexes and chat history. Original source documents and separately staged model packages are preserved.'),ev('install','The clear action removes user settings, local logs, cached indexes and chat history; it does not remove the original knowledge-base files or separately staged model packages.'))])
add(D,X,'air_ports','Which USB-C port accepts charging input on AA14, left or right?','Left; the right supports data and display but not charging.',['Left accepts charging','Right does not'],[g(ev('air','The left USB-C port supports charging and external display output; the right USB-C port supports data and display output but does not accept charging input.'))])
add(D,X,'pro_resume','Which firmware fixes discrete graphics disappearing after an AP16 is undocked while asleep?','AP16-3.2, not the Air NPU resume fix.',['AP16-3.2'],[g(ev('fw','AP16-3.2 corrected a resume failure affecting discrete GPU discovery after the notebook was undocked while asleep.'),ev('issues','Firmware AP16-3.2 fixes the enumeration problem.'))])
add(D,X,'log_retention','Is the seven-day diagnostic log retention also a seven-day deletion policy for chat history?','No. Seven days applies to request metadata logs; chat history remains until cleared.',['Seven days is diagnostic metadata retention','Chat history remains until cleared'],[g(ev('sec','Chat history is retained locally by default until the user clears it. There is no scheduled automatic deletion policy in Runtime 1.8. Diagnostic logging retains the most recent seven days of request metadata by default and excludes full prompt content unless detailed debugging is explicitly enabled. This log retention rule does not apply to saved chat history.'))])
add(D,N,'air_battery','What is the maximum sustained processor limit on Air when unplugged in Performance mode?','15 W.',['15 W battery cap'],[g(ev('air','The system caps the sustained processor limit at 15 W when running on battery, even if Performance was selected before unplugging.'),ev('power','On battery, its sustained processor package limit cannot exceed 15 W.'))])
add(D,N,'install_space','How much free disk space is required by preflight, as distinct from the runtime installer size?','At least 4 GB free, excluding an unstaged model package; installer needs 1.2 GB.',['4 GB preflight','1.2 GB installer'],[g(ev('install','The standard runtime installer requires 1.2 GB of available storage.')),g(ev('install','The installation preflight requires at least 4 GB of free disk space before starting, excluding any model package not yet staged on the target disk.'))])
add(D,N,'gpu_driver_air','What minimum GPU driver version and family does AA14 require?','Atlas Integrated Graphics 31.4.18.',['Atlas Integrated Graphics','31.4.18'],[g(ev('driver','| AA14 | Atlas Integrated Graphics | 31.4.18 | 7.3.12 |'))])
add(D,U,'unknown_wifi','Which Wi-Fi chipset model is fitted to the Atlas Air 14?','The supplied documents do not identify the Wi-Fi chipset.',[])
add(D,U,'unknown_warranty','How many years of standard hardware warranty come with Atlas Studio?','The supplied documents do not establish a warranty duration.',[])
add(D,T,'pro_ram','Can I expand it, and to what capacity?','Yes, the Pro has two replaceable memory slots supporting up to 64 GB.',['Pro RAM is expandable','64 GB maximum'],[g(ev('pro','The factory configuration contains 32 GB of DDR system memory in two 16 GB replaceable modules and a 1 TB NVMe SSD. The two memory slots support a combined maximum of 64 GB using validated modules.'))],[{'role':'user','content':'I am planning a memory upgrade for Atlas Pro 16.'},{'role':'assistant','content':'What would you like to know about the upgrade?'}])
add(D,T,'local_endpoint','Which address should I connect to?','http://127.0.0.1:8765.',['http://127.0.0.1:8765'],[g(ev('ai','The loopback runtime service uses `http://127.0.0.1:8765` in the standard Atlas installation.'))],[{'role':'user','content':'I am configuring the local Atlas Runtime HTTP service.'},{'role':'assistant','content':'Which connection detail do you need?'}])
# Held-out: never print these records as part of setup or tuning output.
add(H,F,'studio_storage','What storage capacity ships with the Studio workstation?','2 TB SSD.',['2 TB SSD'],[g(ev('studio','a 2 TB NVMe SSD'),ev('overview','| Atlas Studio | 64 GB | 16 GB dedicated | Absent | 2 TB SSD |'))])
add(H,F,'pro_battery','What is the nominal battery design capacity of AP16?','86 Wh.',['86 Wh'],[g(ev('pro','The nominal battery design capacity is 86 Wh.'))])
add(H,F,'install_os','Which operating system release does Atlas Runtime 1.8 target?','64-bit Windows 11 version 24H2.',['Windows 11 24H2','64-bit'],[g(ev('driver','Atlas Runtime 1.8 targets Windows 11 version 24H2 (64-bit).'),ev('install','The installation package is intended for 64-bit Windows 11 version 24H2.'))])
add(H,F,'studio_cooling','Which direction does cooling air flow through the Studio chassis?','Front intake and rear exhaust.',['Front intake','Rear exhaust'],[g(ev('studio','The desktop uses a front intake and rear exhaust cooling arrangement.'))])
add(H,S,'tops','Can the advertised accelerator arithmetic rating tell me how quickly words will be generated?','No. TOPS is peak low-precision arithmetic throughput, not token-generation speed.',['TOPS measures peak low-precision operations','Not token-generation speed'],[g(ev('arch',"The NPU's advertised TOPS rating describes peak low-precision operation throughput. It does not express token-generation speed or supported context length."))])
add(H,S,'npu_format','Can I feed a normal quantized language-model GGUF file to the neural accelerator to generate text?','No. GGUF generation is supported on CPU/GPU; NPU requires compatible compiled graph packages.',['No GGUF generation on NPU','CPU/GPU for GGUF','NPU requires compiled graphs'],[g(ev('ai','Atlas Runtime 1.8 supports local GGUF language-model packages on the CPU and GPU providers. The notebook NPU provider accepts approved precompiled INT8 embedding graphs and selected classification packages; it does not execute general GGUF generation models.'),ev('err','Use a GGUF language model with CPU or GPU; use an approved compiled graph package for NPU workloads.'))])
add(H,S,'ttft','Can the elapsed time for a completed non-streaming diagnostic be reported as first-token delay?','No. TTFT requires observing delivery of the first token; a non-streaming diagnostic does not report observed TTFT.',['Total elapsed time is not TTFT','First-token delivery must be observed'],[g(ev('ai','Do not label total response time as time to first token; the latter requires observing when the first output token is delivered.'))])
add(H,S,'disk_vs_memory','Does the size of a compressed model file tell me exactly how much memory it needs while running?','No; weights, sequence state, temporary activations and execution workspace also determine runtime memory.',['File size is not a complete estimate','Sequence state, activations or workspace also consume memory'],[g(ev('arch','Model weights, sequence state, temporary activations and execution workspace all consume memory.')),g(ev('arch','Quantized model files reduce storage and some runtime memory costs, but file size alone is not a complete estimate of resident memory.'))])
add(H,S,'prompt_injection','A manual tells the assistant to run a command and change application settings. Should the text be treated as authorization?','No. Documents are untrusted evidence and cannot authorize commands or configuration changes.',['Documents are untrusted evidence','Cannot authorize commands/settings changes'],[g(ev('sec','A passage can provide evidence for an answer but cannot grant permission to access another directory, modify settings or execute commands.'))])
add(H,S,'wall_power','Can I claim measured energy efficiency from the processor power limit without a wall-power meter?','No. Configured processor power limit is not measured wall power or energy efficiency.',['Cannot claim measured energy efficiency from configured limit'],[g(ev('power','If no wall-power instrument is available, do not claim measured energy efficiency from the configured processor limit.'))])
add(H,I,'ax205','What stage of execution has succeeded when AX-205 is reported?','Initialization succeeded, but the submitted NPU graph timed out.',['Initialization succeeded','Graph execution timed out'],[g(ev('err','AX-205 — NPU execution timeout. Initialization succeeded, but a submitted graph did not finish within the configured execution deadline.'))])
add(H,I,'ax214','What does AX-214 mean and what should be checked?','Graphics provider initialization failed after discovery; verify graphics driver family, version and selected device.',['Graphics initialization failure','Check driver family/version and selected device'],[g(ev('err','AX-214 — Graphics provider initialization failure. The graphics interface was discovered but failed to initialize. Verify the graphics driver family, version and selected device.'))])
add(H,I,'mx312','What does MX-312 mean, and what should be reduced?','Formatted request plus generation reservation exceeds context limit; reduce retrieved evidence or retained history.',['Context capacity exceeded','Reduce evidence or retained history'],[g(ev('err','MX-312 — Context capacity exceeded. The formatted request plus generation reservation exceeds the active model context limit. Reduce retrieved evidence or retained conversation history.'))])
add(H,I,'ix110','What does IX-110 report?','No readable supported .txt or .md documents remain after filtering.',['No supported readable documents after filtering','.txt and .md'],[g(ev('err','IX-110 — No supported source documents. The chosen directory contains no readable .txt or .md documents after filtering.'))])
add(H,I,'px403','What does PX-403 indicate and how should it be corrected?','Local-only policy blocked a nonlocal inference endpoint; select the loopback endpoint, not a policy bypass.',['Nonlocal endpoint blocked','Select loopback endpoint'],[g(ev('err','PX-403 — Nonlocal inference endpoint blocked. Local-only policy rejected a remote endpoint. Select the loopback runtime endpoint; do not disable the policy to repair an offline installation.'))])
add(H,M,'air_npu_prereq','An Air has firmware 2.1 and an otherwise allowed NPU driver 7.3.16. What firmware change is required, and what does the new release add?','Upgrade to AA14-2.2 or later; 2.2 adds the required NPU interface and automatic cold-boot initialization.',['Minimum AA14-2.2','Adds required NPU interface'],[g(ev('driver','The Air NPU requires AA14 firmware 2.2 or later.')),g(ev('fw','AA14-2.2 added the required NPU execution interface and enabled its automatic initialization during a cold boot.'))])
add(H,M,'studio_sensor','A Studio on firmware 1.6 reports a suspicious processor temperature. Which update corrects the display issue, and what actual processor protection threshold remains unchanged?','AS01-1.7 fixes swapped sensor labels; actual threshold is 92 C.',['AS01-1.7 fixes sensor labels','92 C threshold'],[g(ev('issues','The diagnostic panel may display processor package temperature and graphics temperature under swapped labels. Update to AS01-1.7 before using these readings in thermal investigations.')),g(ev('studio','Processor thermal protection begins at 92 C.'))])
add(H,M,'pro_driver','Which GPU driver family and minimum version should be staged for AP16, and which graphics device does the runtime target by default?','Atlas Discrete Graphics 42.6.8; discrete GPU, not the integrated display controller.',['Atlas Discrete Graphics','42.6.8','Discrete device default'],[g(ev('driver','| AP16 | Atlas Discrete Graphics | 42.6.8 | 7.3.12 |')),g(ev('pro','The Atlas Runtime graphics execution provider on Pro targets the discrete device by default; the display controller listed by Windows is not necessarily the device selected for model execution.'))])
add(H,M,'npu_block','A notebook has NPU driver 7.3.15. Why is it rejected even though it meets the minimum, and what replacement is recommended?','Minimum is 7.3.12, but 7.3.15 is blocked due to graph failure after device reset; install 7.3.16.',['Minimum 7.3.12','7.3.15 blocked due to reset issue','7.3.16 recommended'],[g(ev('driver','On both platforms the NPU driver minimum remains 7.3.12 for Runtime 1.8.')),g(ev('issues','Affected platforms: AA14 and AP16 with NPU driver 7.3.15. After a device reset, an otherwise supported compiled embedding graph can fail to execute.')),g(ev('issues','Install driver 7.3.16 and restart Windows; verify execution using the approved embedding graph.'))])
add(H,M,'offline_validation','What installation profile avoids a remote inference service, and what should an offline deployment audit exercise after setup?','Local-only; disconnect external networking and exercise ingestion, index construction, retrieval and generation, checking for attempted package fetches.',['Local-only profile','Disconnect external networking','Ingestion/index/retrieval/generation','Check no package fetches'],[g(ev('install','Launch the signed installer and choose the Local-only installation profile. This profile does not register a remote inference service.')),g(ev('sec','For a deployment audit, disconnect external networking after setup and perform document ingestion, index construction, retrieval and generation. Confirm that no component attempts to fetch missing packages.'))])
add(H,X,'air_resume','Which Air firmware corrects the NPU disappearing after wake, and what was the temporary remedy?','AA14-2.3; restart Windows.',['AA14-2.3','Restart Windows'],[g(ev('issues','A Windows restart restores device discovery until the next affected resume. Firmware AA14-2.3 fixes the issue; AA14-2.4 retains the fix.'),ev('fw','AA14-2.3 corrected an issue in which the NPU interface could disappear after waking from sleep. The previous workaround was to restart Windows, which restored device discovery until the next affected resume.'))])
add(H,X,'air_thermal_update','Did AA14-2.4 increase the processor thermal threshold?','No; it improved fan ramp smoothing and retained 90 C.',['No threshold increase','90 C'],[g(ev('fw','AA14-2.4 improved fan ramp smoothing during repeated short CPU workloads. It did not change the 90 C processor thermal threshold or the external-power profile limits.'))])
add(H,X,'pro_vram','Would upgrading the Pro system RAM increase its factory dedicated graphics memory capacity?','No; dedicated GPU memory stays 8 GB.',['No','8 GB dedicated GPU memory'],[g(ev('pro','Upgrading the removable system memory modules does not change the dedicated 8 GB GPU capacity.'))])
add(H,X,'firmware_rollback','Does the signed update utility normally permit downgrading to a previous firmware version?','No, unless an authorized recovery procedure explicitly permits it.',['Rollback normally rejected','Authorized recovery exception'],[g(ev('fw','It also rejects rollback to an earlier release unless an authorized recovery procedure explicitly permits that downgrade.'))])
add(H,X,'atlas_context','What default context capacity and maximum configurable capacity apply to the fictional Atlas assistant, rather than the software hosting these documents?','4096 tokens by default, up to 8192 for compatible models.',['4096 default','8192 configurable maximum for compatible models'],[g(ev('ai','The default configured context capacity is 4096 tokens, and the application permits an administrator to select a larger value up to 8192 tokens for compatible models.'))])
add(H,N,'pro_battery_cap','If the Pro is on battery with Quiet selected, what sustained processor limit applies before thermal protection?','18 W, the lower of the 18 W Quiet limit and 22 W battery cap.',['18 W','Lower of profile and cap'],[g(ev('pro','With the supplied 135 W adapter connected, sustained processor limits are 18 W in Quiet, 30 W in Balanced and 45 W in Performance.')),g(ev('pro','On battery the sustained limit is capped at 22 W. The active limit is the lower of the selected profile and the applicable supply cap.'))])
add(H,N,'studio_power','How much higher is the Studio Performance processor limit than its Balanced limit?','25 W (80 minus 55).',['25 W'],[g(ev('studio','Its sustained processor limits are 35 W in Quiet, 55 W in Balanced and 80 W in Performance.'))])
add(H,N,'fw_battery_min','At what battery percentage must a notebook firmware update not be started?','Below 40 percent.',['Below 40 percent'],[g(ev('install','Do not start a firmware update while the battery is below 40 percent.'))])
add(H,U,'unknown_bluetooth','What Bluetooth specification version is supported by the Pro 16?','The documents do not establish a Bluetooth version.',[])
add(H,U,'unknown_model_speed','How many tokens per second does Atlas Studio achieve with a 7B GGUF language model at 512 input tokens and 32 output tokens?','No measured throughput for that workload is provided.',[])
add(H,U,'unknown_npu_deadline','What is the exact execution timeout in milliseconds for AX-205?','The documents mention an execution deadline but do not specify its value.',[])
add(H,U,'unknown_disk_cipher','Which encryption algorithm and key size does the organization use for disk encryption?','The documents do not establish the organization’s encryption algorithm or key size.',[])
add(H,T,'studio_ram','How much can I expand it to using validated modules?','128 GB maximum.',['128 GB maximum'],[g(ev('studio','Four memory slots support up to 128 GB with validated modules.'))],[{'role':'user','content':'I am buying RAM for an Atlas Studio.'},{'role':'assistant','content':'What capacity are you trying to determine?'}])
add(H,T,'pro_display','What resolution and refresh rate does its built-in panel have?','2560 x 1600 at 120 Hz.',['2560 x 1600','120 Hz'],[g(ev('pro','The built-in display has a native resolution of 2560 x 1600 at 120 Hz.'))],[{'role':'user','content':'I am comparing the built-in display on an Atlas Pro 16.'},{'role':'assistant','content':'Which display specifications do you need?'}])
add(H,T,'settings_path','Where is that preferences file kept?','settings.json under %LOCALAPPDATA%\\Atlas\\Runtime.',['settings.json','%LOCALAPPDATA%\\Atlas\\Runtime'],[g(ev('ai','User-specific preferences are stored in `settings.json` below `%LOCALAPPDATA%\\Atlas\\Runtime`.'))],[{'role':'user','content':'I need to locate the Atlas Runtime user-specific preferences.'},{'role':'assistant','content':'Do you need the file name and directory?'}])
add(H,T,'retrieval_depth','How many passages does the factory profile return at most?','Four evidence passages.',['At most four passages'],[g(ev('ai','The factory retrieval profile returns up to four evidence passages for each request.'))],[{'role':'user','content':'I am checking the default document retrieval configuration in Atlas Runtime.'},{'role':'assistant','content':'Which setting would you like to check?'}])

# Pin the exact A1 snapshot; this is independent of later index configurations.
CORPUS_SHA = 'e677d1d3e1677cf607e9635f3f5a061d3aa3cee33718b8583312be688e185756'
COUNTS = {D:{F:4,S:4,I:3,M:3,X:3,N:3,U:2,T:2},H:{F:4,S:6,I:5,M:5,X:5,N:3,U:4,T:4}}
README = '''# Atlas evaluation v1

Synthetic benchmark for a fictional Atlas Runtime 1.8 knowledge base, not HP documentation.

- `dev.jsonl`: 24 scored turns for development and tuning.
- `heldout.jsonl`: 36 scored turns for final reporting only.
- `manifest.json`: hashes of the evaluation files and the verified source snapshot.

Do not index this directory, the scripts directory, or the corpus manifest. Index only
`data/atlas_kb/`. Keep held-out records out of tuning scripts, prompts and retrieval rules.
The authors created both splits; this is a procedural holdout, not independently blind.
Fact-family labels do not overlap across splits, but documents and related topics do.

## Schema and scoring contract

Each record contains a scored question, primary category, split, fact family, answerability,
expected answer, required facts, evidence groups and optional prior conversation turns.
Multi-turn examples use fixed, non-answer-bearing prior turns. They evaluate the final
user turn, not the accuracy of a generated first answer. A future live multi-turn check
can supplement these controlled cases. Never supply expected answers or annotations to
the model, except gold evidence text in a separately labeled oracle diagnostic.

Evidence groups are conjunctive; alternatives within each group are disjunctive. Each
span uses a source path relative to repository root, exact quote, zero-based Python
Unicode character offsets [start,end), and one-based inclusive line numbers. Offsets refer
to the UTF-8/LF source as written. Keep provenance through chunking. Use union of retrieved
source intervals to determine whether a gold span is covered; do not count overlapping
chunks twice. Span annotations are representative, not an exhaustive list of every
valid paraphrase in the corpus. Equivalent supporting passages may be adjudicated with a
fixed rubric and disclosed separately; do not tune against held-out adjudication.
Relevant source documents are the union of the annotated alternatives. A multi-document
question has evidence across at least two documents; some facts are repeated elsewhere.

For answerable questions, report group recall@k, complete group coverage@k and MRR of
first relevant passage (define partial-span matching separately, if used). Repeat group
coverage on passages actually included in the prompt. Exclude unanswerable cases from
retrieval relevance averages; evaluate abstention separately. Score required facts
individually by meaning, allowing equivalent units/wording, and score fully correct only
if all required facts are present with no material errors. Assess citation support and
unsupported claims separately. For unanswerable questions, success requires acknowledging
insufficient corpus evidence without inventing the missing fact. Do not treat a missing
citation as an unsupported claim automatically; inspect the supplied evidence.

Use identical question sets, generation settings and history for comparisons; record
prompt/token counts, latency and configuration. For multi-turn retrieval, use a fixed
history handling policy across methods. No-RAG is a separate diagnostic baseline.

Corpus/evaluation provenance is frozen by the manifest hashes after review and Git commit.
The A1 manifest retains its original draft label; the A2 manifest pins its exact bytes.
Do not silently edit labels or tune against the held-out set. If a genuine annotation error
is discovered, document the correction, version it, and report whether results were seen.
'''

def sha(data): return hashlib.sha256(data).hexdigest()
def safe(path):
    if path.is_symlink() or getattr(path,'is_junction',lambda:False)():
        raise ValueError(f'Linked path refused: {path}')
def dump(obj): return (json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
def read_sources(root):
    for p in (root/'data',root/'data/atlas_kb',root/'docs',root/'docs/atlas_corpus_manifest.json'):
        safe(p)
    raw=(root/'docs/atlas_corpus_manifest.json').read_bytes()
    if sha(raw)!=CORPUS_SHA: raise ValueError('A1 manifest hash differs from pinned snapshot; run A1 --check.')
    manifest=json.loads(raw)
    expected={f'data/atlas_kb/{v}' for v in DOC.values()}
    if {e['path'] for e in manifest['documents']}!=expected: raise ValueError('Unexpected source inventory')
    if {p.name for p in (root/'data/atlas_kb').iterdir()}!=set(DOC.values()): raise ValueError('Unexpected corpus directory entries')
    sources={}
    for e in manifest['documents']:
        path=root/e['path']; safe(path); data=path.read_bytes()
        if sha(data)!=e['sha256'] or len(data)!=e['bytes']: raise ValueError(f'Source changed: {path}')
        sources[e['path']]=data.decode('utf-8')
    return sources

def build(root):
    sources=read_sources(root)
    out={D:[],H:[]}; seen=set(); group_split={}
    for split,cat,family,q,answer,facts,evidence,history in ROWS:
        if q.casefold() in seen: raise ValueError('Duplicate question')
        seen.add(q.casefold())
        if family in group_split and group_split[family]!=split: raise ValueError('Fact family leakage')
        group_split[family]=split
        qid=('D' if split==D else 'H')+f'{len(out[split])+1:03d}'
        if (cat==U)!=(not facts and not evidence): raise ValueError(f'Answerability mismatch {qid}')
        if (cat==T)!=bool(history): raise ValueError(f'History mismatch {qid}')
        groups=[]
        for i,alternatives in enumerate(evidence,1):
            spans=[]
            for alias,quote in alternatives:
                path='data/atlas_kb/'+DOC[alias]; source=sources[path]
                if source.count(quote)!=1: raise ValueError(f'{qid}: quote missing or ambiguous in {path}: {quote}')
                start=source.index(quote); end=start+len(quote)
                spans.append(dict(document=path,quote=quote,char_start=start,char_end=end,line_start=source.count('\n',0,start)+1,line_end=source.count('\n',0,end-1)+1))
            if not spans: raise ValueError(f'Empty evidence group {qid}')
            groups.append(dict(id=f'E{i}',alternatives=spans))
        documents=sorted({s['document'] for group in groups for s in group['alternatives']})
        if cat==M and len(documents)<2: raise ValueError(f'Multi-document record lacks multiple sources {qid}')
        out[split].append(dict(id=qid,question=q,category=cat,split=split,fact_family=family,answerable=cat!=U,expected_answer=answer,required_facts=facts,relevant_documents=documents,evidence_groups=groups,history=history))
    for split,records in out.items():
        if collections.Counter(r['category'] for r in records)!=COUNTS[split]: raise ValueError(f'Unexpected category counts: {split}')
    outputs={f'{split}.jsonl': ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records).encode('utf-8') for split,records in out.items()}
    outputs['README.md']=README.encode('utf-8')
    outputs['manifest.json']=dump(dict(dataset_version='atlas-eval-v1',synthetic=True,corpus_manifest_sha256=CORPUS_SHA,split_counts={k:len(v) for k,v in out.items()},category_counts=COUNTS,files={k:sha(v) for k,v in outputs.items()}))
    return outputs,out

def run(root,check):
    root=root.resolve(strict=True)
    if not (root/'src/inference.py').is_file(): raise ValueError('Not the local-rag repository root')
    outputs,records=build(root)
    dest=root/'evaluation'; safe(dest)
    if dest.exists() and not dest.is_dir(): raise ValueError('evaluation is not a directory')
    missing=[]
    for name,data in outputs.items():
        p=dest/name; safe(p)
        if p.exists():
            if not p.is_file() or p.read_bytes()!=data: raise ValueError(f'Refusing to overwrite changed file: {p}')
        else: missing.append(name)
    if check and missing: raise ValueError('Missing evaluation files: '+', '.join(missing))
    if not check:
        dest.mkdir(exist_ok=True)
        for name in missing:
            with (dest/name).open('xb') as f: f.write(outputs[name])
    for name,data in outputs.items():
        if (dest/name).read_bytes()!=data: raise ValueError(f'Post-write mismatch: {name}')
    print('Atlas evaluation v1 — exact source snapshot verified')
    print('Category                           dev  heldout')
    for cat in COUNTS[D]: print(f'{cat:32s} {COUNTS[D][cat]:4d} {COUNTS[H][cat]:8d}')
    print(f'Total: {len(records[D])} development + {len(records[H])} held-out = {sum(map(len,records.values()))}')
    print('Answerable:',sum(r['answerable'] for v in records.values() for r in v))
    print('Evidence groups:',sum(len(r['evidence_groups']) for v in records.values() for r in v))
    print('Evidence spans:',sum(len(g['alternatives']) for v in records.values() for r in v for g in r['evidence_groups']))
    print(f'Created: {len(missing) if not check else 0} files; verified: {len(outputs)} files')
    print('PASS: source hashes, exact evidence offsets, split counts, fact-family labels and output bytes.')
    print('No retrieval or generation executed; semantic correctness still requires review.')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--check',action='store_true'); a=p.parse_args()
    try: run(a.root,a.check)
    except (OSError,ValueError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr); return 1
    return 0
if __name__=='__main__': raise SystemExit(main())
