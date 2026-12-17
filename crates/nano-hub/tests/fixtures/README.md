# nano-hub test fixtures

Captured once (2026-12-17) with `curl` from the public APIs, then trimmed to keep the
files small. Field names and value shapes are the real ones; nothing is invented except
where noted.

| File | Source | Changes |
|---|---|---|
| `hf_search.json` | `GET https://huggingface.co/api/models?search=SmolLM2-135M&author=HuggingFaceTB&limit=3&sort=downloads&direction=-1` | none |
| `hf_details_smollm2.json` | `GET /api/models/HuggingFaceTB/SmolLM2-135M/revision/main?blobs=true` | dropped `widgetData`, `spaces`, `transformersInfo`, `model-index` |
| `hf_details_gguf.json` | same for `bartowski/SmolLM2-135M-Instruct-GGUF` | as above; `gguf.chat_template` cut to 120 chars |
| `hf_details_gated.json` | same for `meta-llama/Llama-3.2-1B` (gated: `manual`) | as above; `cardData` reduced, `extra_gated_prompt` cut to 200 chars |
| `hf_config_smollm2.json`, `hf_readme_smollm2.md` | `config.json` / first 1500 bytes of `README.md` of SmolLM2-135M (Apache-2.0) | none |
| `ms_info.json` | `GET https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-0.5B-Instruct` | kept the fields nano-hub reads; `ReadMeContent` cut to 2000 chars; `Tasks` reduced |
| `ms_files.json` | `GET /api/v1/models/Qwen/Qwen2.5-0.5B-Instruct/repo/files?Revision=master&Recursive=true` | none |
| `ms_search.json` | `PUT /api/v1/dolphin/models` with `{"Name":"Qwen2.5-0.5B","PageSize":2,…}` | two models, reduced fields |
| `gh_repo.json` | `GET https://api.github.com/repos/ggml-org/llama.cpp` | reduced fields |
| `gh_release.json` | first item of `GET /repos/ggml-org/llama.cpp/releases?per_page=1` | **assets edited**: llama.cpp releases carry no model files, so the three assets are copies of a real asset object with names/sizes/digests changed to two `.gguf` files and one `.zip`; `body` cut |
| `gh_license.json` | `GET /repos/ggml-org/llama.cpp/license` | none |

The ModelScope config served in `tests/remote.rs` is typed from the real Qwen2.5-0.5B
`config.json` (only the fields the parameter formula reads).
