# Solstice 62M

Solstice 62M draws 32 × 32 RGBA pixel-art sprites directly in pixel space. It
uses the T5Gemma 2B encoder, or one of the smaller Solstice Prism encoders
distilled from it, as the text encoder. No VAE is required.

Solstice ships in two kinds of checkpoint:

- **Regular** (`solstice-62m.safetensors`): the base model, sampled with Heun
  and classifier-free guidance.
- **Turbo** (`solstice-62m-turbo-*-step.safetensors`) and **Guidance**
  (`solstice-62m-guidance-40-step.safetensors`): guidance-distilled models that
  take the guidance scale as an input and run without a separate CFG pass.
  Turbo 20-step is the recommended speed/quality balance.

sd.cpp detects the kind of checkpoint from its weights.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| Solstice 62M | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/tree/main) (Regular, Turbo or Guidance checkpoint) | `--diffusion-model` | Required |
| T5Gemma 2B encoder | [Safetensors](https://huggingface.co/google/t5gemma-2b-2b-ul2/tree/main) (encoder weights; see [Text encoder files](#text-encoder-files)) | `--llm` | Use one text encoder |
| Solstice Prism 60M or 140M | [Prism 60M](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b/tree/main) · [Prism 140M](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b/tree/main) (`model.safetensors`) | `--llm` | Use one text encoder |
| T5Gemma tokenizer.json | [Download](https://huggingface.co/google/t5gemma-2b-2b-ul2/tree/main) (also included in each Prism repository) | `--tokenizer` | Required |
| Solstice LoRAs | [Collection](https://huggingface.co/ThalisAI) (`<name>.safetensors`) | `--lora-model-dir` + `<lora:name:1>` | Optional |

### Text encoder files

Solstice requires an external T5Gemma `tokenizer.json`; the tokenizer is not
embedded in sd.cpp. Save it as `tokenizer_t5gemma.json` and pass it with
`--tokenizer`. See [JSON tokenizers](../guides/tokenizers.md) for CLI and C API
usage.

The Prism encoders load as published. They are much smaller and faster than
T5Gemma 2B and closely match its output.

The T5Gemma 2B checkpoint also contains a decoder that Solstice does not use.
Save the encoder weights to one file with the Python `safetensors` package:

```python
import glob
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

path = snapshot_download("google/t5gemma-2b-2b-ul2", allow_patterns=["*.safetensors", "tokenizer.json"])
encoder = {}
for shard in sorted(glob.glob(f"{path}/model-*.safetensors")):
    encoder.update({k: v.to(torch.bfloat16) for k, v in load_file(shard).items() if k.startswith("model.encoder.")})
save_file(encoder, "t5gemma-2b-encoder-bf16.safetensors")
```

Use `torch.float32` instead of `torch.bfloat16` for an F32 file.

## Usage

### Web UI

Follow the [Web UI guide](../../examples/server/README.md#web-ui) to start the
server, then select the recipe matching your weights. Fill the component slots
below and click **Load models**.
Use the files and compatibility requirements in [Model files](#model-files).

| Recipe | Component slots |
| --- | --- |
| Solstice 62M (`solstice-62m`) | `diffusion_model`, `llm`, `tokenizer` |
| Solstice 62M Turbo (`solstice-62m-turbo`) | `diffusion_model`, `llm`, `tokenizer` |

Slot IDs correspond to CLI component options: `diffusion_model` uses
`--diffusion-model`, `llm` uses `--llm`, and `tokenizer` uses `--tokenizer`.

### DGL

| Example | Description |
| --- | --- |
| [Turbo text to image](../../dgl-templates/solstice/solstice-62m-txt2img.dgl) | Turbo 20-step generation. |
| [Regular text to image](../../dgl-templates/solstice/solstice-62m-regular-txt2img.dgl) | Regular model with Heun and interval guidance. |

#### Run a script

Edit paths, prompts and settings in the script's `var` block, then run from
the repository root. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\solstice\solstice-62m-txt2img.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/solstice/solstice-62m-txt2img.dgl
```

Choose another script from the table to run a different task. Add `--check`
to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths
and the server's file-access rules.

### Legacy CLI

CLI examples use the [shared path and shell conventions](README.md#example-conventions).
Sampling settings default to the checkpoint kind (see [Options](#options)), so
they can be left out.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --diffusion-model ..\models\diffusion_models\solstice-62m-turbo-20-step.safetensors `
  --llm ..\models\text_encoders\solstice-prism-60m.safetensors `
  --tokenizer ..\models\tokenizers\tokenizer_t5gemma.json `
  -p "a red apple with a green leaf" `
  --rng cpu
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --diffusion-model ../models/diffusion_models/solstice-62m-turbo-20-step.safetensors \
  --llm ../models/text_encoders/solstice-prism-60m.safetensors \
  --tokenizer ../models/tokenizers/tokenizer_t5gemma.json \
  -p "a red apple with a green leaf" \
  --rng cpu
```

<img width="512" alt="Solstice 62M example sprites" src="../../assets/solstice/example.png" />

## Options

| Checkpoint | Default sampler | Default steps | Guidance |
| --- | --- | --- | --- |
| Regular | `heun` | 30 | `--cfg-scale 4`; applied only while sigma ≤ 0.75 |
| Turbo / Guidance | `euler` | 20 | `--guidance 4` (model input); `--cfg-scale 1` |

- Pass `--steps` to match a Turbo checkpoint's step count, for example
  `--steps 4` for `solstice-62m-turbo-4-step.safetensors`.
- `--rng cpu` reproduces the reference PyTorch noise for a given seed.
- LoRAs were trained on the Regular model. Add the LoRA's trigger phrase to the
  prompt, for example `<lora:watercolour:1> watercolour, red fox sitting`.

## Notes and limitations

- Output is always 32 × 32; `-W` and `-H` are ignored.
- The output PNG has binary alpha: a pixel is opaque when the model's alpha
  channel is above zero, and transparent pixels are black.
- Prompts are prefixed with `pixel art, 32px, ` and limited to 64 tokens.
  Prompt weighting syntax is not applied. Leave the negative prompt empty: the
  Regular model's unconditional branch is the empty prompt.
- The Regular model uses self-conditioning: each evaluation sees the previous
  guided estimate. Samplers that evaluate the model once or twice per step
  (`euler`, `heun`) are the tested ones.
