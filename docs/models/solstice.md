# Solstice 62M

Solstice 62M draws 32 × 32 RGBA pixel-art sprites directly in pixel space. No
VAE is required.

The recommended setup is the **Turbo 20-step** checkpoint with the
**Solstice Prism 60M** text encoder; Prism 140M is the larger alternative.
Prism is distilled from the T5Gemma 2B encoder, which remains supported as a
higher-memory option.

Solstice ships in two kinds of checkpoint:

- **Turbo** (`solstice-62m-turbo-*-step.safetensors`) and **Guidance**
  (`solstice-62m-guidance-40-step.safetensors`): guidance-distilled models that
  take the guidance scale as an input and run without a separate CFG pass.
  Turbo 20-step is the recommended speed/quality balance.
- **Regular** (`solstice-62m.safetensors`): the base model, sampled with Heun
  and classifier-free guidance.

sd.cpp detects the kind of checkpoint from its weights.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| Solstice 62M | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/tree/main/pytorch/d62-1224) (see [Diffusion model files](#diffusion-model-files); Turbo 20-step recommended; Regular, other Turbo and Guidance checkpoints also work) | `--diffusion-model` | Required |
| Solstice Prism 60M | [Safetensors](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b/tree/main) (`model.safetensors`) | `--llm` | Default text encoder |
| Solstice Prism 140M | [Safetensors](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b/tree/main) (`model.safetensors`) | `--llm` | Optional: larger Prism |
| T5Gemma 2B encoder | [Safetensors](https://huggingface.co/google/t5gemma-2b-2b-ul2/tree/main) (encoder weights; see [Text encoder files](#text-encoder-files)) | `--llm` | Optional: full teacher encoder, higher memory |
| tokenizer.json | [Download](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b/tree/main) (`tokenizer.json` in the Prism 60M repository; the same tokenizer serves every encoder) | `--tokenizer` | Required |
| Solstice LoRAs | [Collection](https://huggingface.co/ThalisAI) (`<name>.safetensors`) | `--lora-model-dir` + `<lora:name:1>` | Optional |

### Diffusion model files

The checkpoints are in the
[`pytorch/d62-1224`](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/tree/main/pytorch/d62-1224)
folder of the model repository. The examples save them under these names:

| Published file | Name in the examples |
| --- | --- |
| `student-20-step.safetensors` (also `student-10-step`, `-8-step`, `-5-step`, `-4-step`, `-2-step`) | `solstice-62m-turbo-20-step.safetensors` (`solstice-62m-turbo-10-step.safetensors`, ...) |
| `guidance-40-step.safetensors` | `solstice-62m-guidance-40-step.safetensors` |
| `teacher.safetensors` | `solstice-62m.safetensors` |

### Text encoder files

Download `model.safetensors` and `tokenizer.json` from the Prism 60M
repository; that is all Solstice needs for text. The examples save them as
`solstice-prism-60m.safetensors` and `tokenizer_t5gemma.json`. The tokenizer is
not embedded in sd.cpp; pass it with `--tokenizer`. See
[JSON tokenizers](../guides/tokenizers.md) for CLI and C API usage.

The Prism encoders load as published and closely match the T5Gemma 2B encoder.
Prism 140M follows it more closely than Prism 60M, at a bit over twice the size.

To use the full T5Gemma 2B encoder instead, pass its encoder weights to `--llm`
with the same tokenizer. The T5Gemma 2B checkpoint also contains a decoder that
Solstice does not use. Save the encoder weights to one file with the Python
`safetensors` package:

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
| Solstice 62M Turbo (`solstice-62m-turbo`), recommended | `diffusion_model`, `llm`, `tokenizer` |
| Solstice 62M (`solstice-62m`), Regular checkpoint | `diffusion_model`, `llm`, `tokenizer` |

Slot IDs correspond to CLI component options: `diffusion_model` uses
`--diffusion-model`, `llm` uses `--llm`, and `tokenizer` uses `--tokenizer`.

### DGL

| Example | Description |
| --- | --- |
| [Turbo text to image](../../dgl-templates/solstice/solstice-62m-txt2img.dgl) | Turbo 20-step generation with Prism 60M (recommended). |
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

Both scripts use Prism 60M; set `text_path` to a Prism 140M or T5Gemma 2B
encoder file to switch encoders. Choose another script from the table to run a
different task. Add `--check`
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

For Prism 140M, pass its `model.safetensors` to `--llm` instead. For the
T5Gemma 2B encoder, pass the encoder file from
[Text encoder files](#text-encoder-files). For the Regular checkpoint, pass
`solstice-62m.safetensors` to `--diffusion-model`; Heun, 30 steps and CFG 4
become the defaults.

<img width="512" alt="Solstice 62M sprites from Turbo 20-step with Prism 60M" src="../../assets/solstice/example.png" />

## Options

| Checkpoint | Default sampler | Default steps | Guidance |
| --- | --- | --- | --- |
| Turbo / Guidance | `euler` | 20 | `--guidance 4` (model input); `--cfg-scale 1` |
| Regular | `heun` | 30 | `--cfg-scale 4`; applied only while sigma ≤ 0.75 |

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
