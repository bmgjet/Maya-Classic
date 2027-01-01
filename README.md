# Maya-Classic

Run large language models on your own hardware, with a browser chat and OpenAI- and Anthropic-compatible APIs.

Maya-Classic continues the original Project Maya 1.x code. Project Maya has since moved to a new code base (MayaEngine 2.0), so the 1.x line no longer gets updates there. This repository starts from v1.2.48, the last 1.x release, and keeps that version going, with extra work on **Agnes-3.1-Pro**.

This is an unofficial continuation. It is not made or endorsed by the original author. Nearly all of the code was written by Peasant Smith and the Project Maya contributors:

*Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

## What is different from Project Maya 1.2.48

- **Agnes-3.1-Pro support and tuning:** its chat template and thinking levels work, and the engine is much faster when the model is bigger than the graphics card's memory. See [the numbers](#agnes-31-pro).
- **Expert Profiler page:** shows which of a model's experts are being used, live, with JSON and CSV export.
- **More hardware information in the Monitor:** CPU, motherboard and SSD temperatures, SSD health, power use and running cost.
- **Hardware controls:** GPU limit sliders and CPU limits, where the hardware supports them.
- **Force reload:** closes Maya completely and starts the chosen model fresh.
- **Updates come from this repository only.** A copy cloned from here is not offered MayaEngine 2.x.

## Quick start

Linux:

```sh
git clone https://github.com/bmgjet/Maya-Classic.git && cd Maya-Classic
./setup.sh
```

On Windows, clone the repository and run `START-MAYA.bat`.

Setup checks your PC, suggests a model that fits and asks before it downloads anything. When the server is ready, open `http://127.0.0.1:8080`.

## Agnes-3.1-Pro

[Agnes-3.1-Pro](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro) runs on Maya's Qwen4 engine. The speed work targets one NVIDIA card with the rest of the model in system RAM.

Measured on an RTX 3090 24 GB, Ryzen 7 5800X3D and 125 GB of RAM, with the [67G GGUF](https://huggingface.co/Me-Daniel/Agnes-3.1-Pro-GGUF), 512K context and an 8-bit cache:

| | Before | Now |
| --- | ---: | ---: |
| Reading a 3,256-token test prompt | 65-68 tokens/s | **932 tokens/s** |
| Reading 9K-29K-token test prompts | not measured | **1,430-1,540 tokens/s** |
| Reading real documents (10K-14K tokens) | not measured | **780-950 tokens/s** |
| Writing, same coding prompt | 15.0-15.4 tokens/s | **19.7 tokens/s** |
| Writing, normal chat questions | not measured | **23-25 tokens/s** |
| Two chats at once, total time | 47 s | **13.6 s** |

The tuned version answered 20 of 20 short test questions correctly and found all six codes hidden in a 29K-token prompt. Wording can differ slightly from the untuned engine because some steps round differently. Prompts above about 34K tokens have not been tested.

**Keep thinking on.** With thinking turned off, Agnes sometimes ignores a short question and just introduces itself, even as a different AI model. This happened in 2 of 31 test questions, and equally often with the earlier model file and with the original engine. With thinking on, the affected questions were all answered properly.

### What was changed

- Experts kept in RAM are copied to the GPU in batches while a prompt is read, and gathered in one go while a reply is written.
- Attention has a fast path for Agnes's 12 query heads per key/value head.
- Planning for the key/value cache runs on several CPU threads.
- When experts swap places, their data comes back from GPU memory instead of being read from the SSD again.
- An optional helper keeps the model's large lookup table locked in RAM.

### Set it up

Download these files from [Me-Daniel/Agnes-3.1-Pro-GGUF](https://huggingface.co/Me-Daniel/Agnes-3.1-Pro-GGUF) into one folder (98 GB in total):

- the three `Agnes-3.1-Pro-67G-...gguf` parts
- `mmproj-Agnes-3.1-Pro-BF16.gguf`, for pictures

The numbers above come from a PC with 125 GB of RAM and a 24 GB card. The "Now" column uses the 67G file as updated on 1 January 2027, and "Before" uses the first upload, which has the same size. The smaller 46G version in the same place has not been tested with Maya-Classic.

```sh
./setup.sh --setup --model-dir /path/to/Agnes-3.1-Pro \
  --context 524288 --qwen4moe-kv q8 --qwen4moe-mtp builtin --drafting off \
  --env MAYA_Q4_GPU_KERNELS2=on \
  --env MAYA_Q4_GPU_DROP_MMAP=1 \
  --env MAYA_Q4_GPU_EXPERT_LEND=on \
  --env MAYA_Q4_GPU_TIER_BATCH_MIN_T=9 \
  --env MAYA_Q4_GPU_PFTC_MIN_T=80
```

Then open the config that setup wrote (`maya-qwen4.json`) and make sure `"args"` contains these, which the numbers above were measured with:

```json
"--prefill-chunk", "4096", "--parallel", "2"
```

If prompts stall while the SSD is busy, lock the lookup table in RAM. It is in the last GGUF part and takes about 27 GB. Put this line in your start script, before the line that starts Maya; the helper waits for the server and stops with it:

```sh
python3 tools/keep-ple-in-ram.py LAST-PART.gguf OTHER-PARTS.gguf &
```

Locking that much memory needs root or a raised `memlock` limit. Set `MAYA_PORT` if the server is not on port 8080.

Each optimization can be turned off to compare: `MAYA_Q4_GPU_EXPERT_STAGE=0`, `MAYA_Q4_GPU_DECODE_STAGE=0` and `MAYA_Q4_GPU_KV_PLAN_SERIAL=1`.

## Supported models

Everything Project Maya 1.2.48 supported is still here. Apart from Agnes-3.1-Pro and the changes listed above, these engines are as they were in that release.

| Model | Size from | Pictures | Runs on |
| --- | ---: | --- | --- |
| **Agnes-3.1-Pro** ([67G GGUF](https://huggingface.co/Me-Daniel/Agnes-3.1-Pro-GGUF)) | 98 GB | yes | NVIDIA (tested) |
| DeepSeek-V4.1-Flash-1214 | 283 GB | yes | NVIDIA, AMD, Intel Arc (preview) |
| DeepSeek-V4.1-Flash-1017 | 277 GB | yes | NVIDIA, AMD |
| GLM-5.3 | 170 GB | no | NVIDIA, AMD |
| Inkling 2 Small | 129.7 GB | yes | NVIDIA, AMD |
| Hy4.1-Flash and Hy4-Flash | 108.2 GB | yes | NVIDIA, AMD, Intel Arc (preview) |
| MiniMax-M3.1-Flash | 93 GB | yes | NVIDIA, AMD |
| Qwen-3.8-Flash-Next | 80 GB | yes | NVIDIA, AMD |
| GLM-5.3-Flash | 73.4 GB | yes | NVIDIA, AMD, Intel Arc (preview), Apple Silicon (experimental) |
| Ling-3.2-air | 36.9 GB | yes | NVIDIA, AMD |
| Mistral 5 Nano | 28.4 GB | yes | NVIDIA, AMD, Intel Arc |
| [Qwen4-35B-A3B](https://huggingface.co/peasantsmith/Qwen4-35B-A3B-FITQ) (`qwen4-fitq-4.0bpw`, or GGUFs such as `qwen4-ud-q4_k_xl`) | 21.3 GB | yes | NVIDIA, AMD, Intel Arc (preview), CPU |
| Inkling 2 Mini | 17.6 GB | yes | NVIDIA, AMD, Intel Arc (preview) |

Pictures are not available for every model on Intel Arc. Setup IDs, sizes and memory needs are in [docs/MODELS.md](docs/MODELS.md) and [docs/MEMORY.md](docs/MEMORY.md).

## Features

- **Browser interface:** chat, live Monitor, Settings, and a Models page to download, load and remove models.
- **APIs:** OpenAI (`/v1`), Anthropic (`/v1/messages`) and Responses (`/v1/responses`), with streaming and tool calls.
- **Bigger models than your graphics card:** a model can be spread over GPU memory, system RAM and, for some models, an NVMe SSD.
- **Several requests at once:** up to 8 on supported setups.
- **Attachments and tools:** pictures, PDFs, office and text files, and MCP servers.

## What you need

| | |
| --- | --- |
| **GPU** | NVIDIA V100 or RTX 20 series and newer; AMD RX 7900, R9700 / RX 9070 or Ryzen AI Max; Intel Arc with 8 GB or more (preview). Qwen4-35B-A3B can also run on the CPU. |
| **RAM** | 32 GB or more. Large models need far more: see [docs/MEMORY.md](docs/MEMORY.md). |
| **Storage** | A fast NVMe SSD with room for the model. |
| **System** | Linux x86-64 with Python 3.10+ and g++, or Windows 10/11. NVIDIA needs the CUDA toolkit, AMD needs ROCm 7. |

Platform guides: [Windows](docs/WINDOWS.md) · [AMD](docs/AMD_MAYA.md) · [Intel Arc](docs/INTEL_ARC.md) · [Apple Silicon](docs/METAL.md)

## Common commands

| Command | What it does |
| --- | --- |
| `./maya.sh` | Start the installed model |
| `./maya.sh --setup --model ID` | Set up or switch to another model |
| `./maya.sh --host 0.0.0.0 --api-key SECRET` | Allow other devices on your network, protected by a key |
| `./maya.sh --bench` | Run the speed benchmark |
| `./maya.sh --report` | Write `maya-report.txt` for a problem report |

More: [setup](docs/SETUP.md) · [all flags](docs/FLAGS.md) · [settings](docs/SETTINGS.md) · [all documentation](docs/README.md)

The documents in `docs/` come from Project Maya 1.2.48, so some links in them lead to the original project.

## Problems

Please report problems with this version [here](https://github.com/bmgjet/Maya-Classic/issues), not to the original project. Run `./maya.sh --report` first, and read the report before you attach it.

## Licence and credits

- Most of the code is under the [MIT License](LICENSE).
- The Qwen4 engine, which also runs Agnes-3.1-Pro, and the Mistral 5 Nano engine are under the Project Maya Attribution License 1.0. If you share or build on them, keep the two credit lines at the top of this page.
- [LICENSES.md](LICENSES.md) lists which licence covers which files. [CREDITS.md](CREDITS.md) lists the people and projects behind the code.
- Models have their own licences. Check a model's page before you use it.
