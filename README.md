# InkSight for Core ML

Google Research's **InkSight-Small-p** turns a photo of one handwritten word into pen strokes, and
reads the word as text. This repository rebuilds that model in PyTorch, converts it to Core ML so it
runs on the iPhone's Neural Engine (iOS 18+), and wraps it in a small Swift package.

On an iPhone 16 Pro Max it traces a word in about **3 seconds**, using about **450 MB** of memory,
with results that match Google's original model.

> This is an unofficial port. It is not made, endorsed or supported by Google.
> Original model: [Derendering/InkSight-Small-p](https://huggingface.co/Derendering/InkSight-Small-p) ·
> code: [google-research/inksight](https://github.com/google-research/inksight) · both Apache 2.0.

## What's here

| Folder | What it is |
|---|---|
| [`Sources/InkSight`](Sources/InkSight) | Swift package: `InkSightTracer` runs the two Core ML models and returns text and strokes |
| [`Sources/inksight-cli`](Sources/inksight-cli) | Mac command-line tool: traces word images and writes the strokes as JSON |
| [`ios-demo/`](ios-demo) | Small iOS app that traces a folder of word images and reports time and memory |
| [`scripts/`](scripts) | Python pipeline: read the original checkpoint, rebuild it in PyTorch, convert to Core ML, quantise, check |

The converted model (about 282 MB) is on Hugging Face:
**[rckfthr/InkSight-Small-p-CoreML](https://huggingface.co/rckfthr/InkSight-Small-p-CoreML)**. It is not stored in this repository. You can
also rebuild it yourself from Google's checkpoint with the scripts.

## Quick start

1. Download the model folder:

   ```bash
   hf download rckfthr/InkSight-Small-p-CoreML --local-dir InkSightModel
   ```

   It holds `InkSightEncoder.mlpackage`, `InkSightDecoder.mlpackage`, `vocab.json`, `embed.bin` and
   `reltab.bin`.

2. Add the package in Xcode (File → Add Package Dependencies…) or in `Package.swift`:

   ```swift
   .package(url: "https://github.com/peteabu/inksight-coreml", from: "0.1.0")
   ```

3. Trace a word:

   ```swift
   import InkSight

   let tracer = try InkSightTracer(modelDirectory: modelFolder)  // iOS 18+, macOS 15+
   let trace = try tracer.trace(wordImage)                        // CGImage of one word

   trace.text      // "minimum"
   trace.strokes   // [[CGPoint]], each one pen-down run, in the image's own pixel coordinates
   trace.finished  // false if the model never ended the word, even after a retry: treat as unreliable
   ```

   The tracer compiles each `.mlpackage` the first time and keeps the compiled `.mlmodelc` beside it,
   so the model folder must be writable. One tracer is not thread-safe: use one per queue or actor.

On a Mac you can try it from the command line:

```bash
swift build -c release
.build/release/inksight-cli InkSightModel out word1.png word2.png
```

## Results

| | Result |
|---|---|
| Matches the original | PyTorch rebuild vs Google's TensorFlow model: 0.08 px mean stroke distance (on the 224 px grid), same tokens. 8-bit Core ML vs full precision: 0.94 px median, same text on 14 of 14 test words |
| iPhone vs Mac | 20 real words on an iPhone 16 Pro Max: all 20 read the same as on the Mac; strokes within 1.1 px (median), 1.9 px worst |
| Download size | 282 MB: encoder 185 MB, decoder 96 MB, tables 2.5 MB (8-bit weights) |
| Speed | iPhone 16 Pro Max: ~9.5 ms per token, 3.0 s per word on average; 18–19 of 20 words under 5 s. Words that need a retry take longer. M4 Mac: ~4 ms per token, 1.4–2 s per word |
| Memory | iPhone 16 Pro Max: 420–465 MB peak app footprint |
| Load | 0.5 s normally. The first load after installing or updating the model takes 18–77 s while iOS prepares it for the Neural Engine |

On 22 words cropped from four Wikimedia Commons photos (a modern note, a café-door sign, a 1907
cursive letter, a page of letters and numbers), 90% of ink pixels lie near a traced stroke and 98% of
traced points lie on ink (`scripts/ink_cover.py`). Joined-up writing traces well.

Reading is good on modern print and digits and weaker on old cursive ("Dear" came out as "Wears").
Blur hurts much more than handwriting style.

## Limits

- **One word at a time.** A page needs a word-finding step first. On iPhone, Vision's text-rectangle
  detection does this; `scripts/segment_words.py` is a rough Python version. Boxes that join words
  from two lines hurt both tracing and reading.
- **Text reading covers Latin scripts only** (English, French, Spanish and similar). The output layer
  was trimmed from 31,828 to 1,468 tokens to save ~45 MB, so it can't read Chinese, Arabic, Cyrillic
  and so on. **Strokes are unaffected**: every ink token is kept. To bring other scripts back, edit
  `keep_ids` in `scripts/coreml_export.py` and rebuild (about 45 MB more).
- **About 3 s a word on a recent iPhone**, so a 100-word page takes about 5 minutes. Trace in the
  background.
- **First launch is slow.** Load the model once right after download, not when someone is waiting.
- Use it the way the original model card asks: InkSight should not be used for privacy-intruding
  uses such as forging someone's handwriting.

## How the port works

### The model (read from the TensorFlow graph)

The released checkpoint is a jax2tf SavedModel (t5x). Its layout, as rebuilt in
[`scripts/inksight_torch.py`](scripts/inksight_torch.py):

- **Image encoder:** ViT-B/16 at 224×224. Class token + 196 patches; LayerNorm eps 1e-6; tanh-GELU;
  a final norm. All 197 tokens are kept. The 12 ViT blocks are stored in **alphabetical** order
  (0, 1, 10, 11, 2, …), which is easy to get wrong.
- **Projection:** 768×768, no bias. The result is joined to the 25 prompt-token embeddings, without
  scaling.
- **Text encoder (mT5-style):** 12 layers, RMSNorm eps 1e-6, gated tanh-GELU with d_ff 2048, no 1/√d
  in attention. Each layer has its own relative-position bias (32 buckets, max distance 128, both
  directions), applied only where query and key are the same kind (image or text). Each layer also
  has a modality-pair bias indexed `m_k + 16·m_q` (image = 2, text = 3).
- **Decoder:** 12 layers, causal relative-position bias per layer, cross-attention, final norm,
  untied output layer to 31,828 tokens.
- **Prompt:** "Recognize and derender." The output is `<extra_id_0>`, then the text, then ink
  tokens. An ink token is `19815 + n`: n < 225 is x, n in 225–449 is y + 225, and n = 450 starts a
  new stroke.
- **Decoding:** the checkpoint samples with top-k, which behaves like greedy. Greedy argmax in the
  port gives the same tokens as TensorFlow.
- **Image input:** fitted inside a white 224×224 square, aspect kept, scaled to [-1, 1].

### Running on the Neural Engine

- **fp16 overflow.** The residual stream reaches ~252k in the decoder and ~36k in the encoder. Both
  are scaled down (decoder ×1/16, encoder ×1/4), and RMSNorm is computed on `x / max|x|`. With that,
  fp16 matches fp32.
- **All-Neural-Engine decoder.** A fixed-shape decoder with no state, gathers or dynamic indexing
  (`DecoderANE` in `coreml_export.py`, `--only decane`). The Swift side keeps the key/value cache and
  passes it in each step: keys stored transposed [12, 12, 64, 1024], values [12, 12, 1024, 64]. It
  also looks up the token embedding (`embed.bin`) and builds the relative-position bias plus mask
  (`reltab.bin`). The model returns logits and the new key/value for this position. The token's own
  key is scored separately and joined to the cache scores, so the model never writes into its
  inputs. `MLComputePlan` shows every op on the Neural Engine.
- **Stateful decoder (older, kept for reference).** Keeps the cache as Core ML state (iOS 18). The
  cache must be written with `index_put_` on the state buffer itself: writing through a slice view is
  silently dropped by the converter. On iPhone the state reads and writes ran on the CPU, which made
  it twice as slow (19 ms per token). The wrapper still runs it if `vocab.json` doesn't say
  `"decoder": "ane"`.
- **Encoder output.** The encoder bakes in the prompt and returns cross-attention keys and values for
  all 12 decoder layers ([12, 12, 222, 64]), so the decoder does no cross-attention projection work
  per step.

### Shrinking the weights

| Variant | Size (enc + dec) | Strokes vs fp32 (median) | Text | Notes |
|---|---|---|---|---|
| fp16 | 368 + 194 MB | ~0.6 px | 14/14 | too big |
| **8-bit per-channel (released)** | **185 + 96 MB** (+ 2.5 MB tables) | **0.94 px** | **14/14** | |
| 4-bit per-block (32) | 115 + 55 MB | 2 px+ | some fail | no faster |
| 4-bit palettised | 103 + 52 MB | 2 px+ | some fail | no faster |

The Neural Engine is limited by the decoder's step count, not by weight size, so 4-bit saves
download size but not time, and it costs quality.

### What the Swift wrapper adds

- **Tight crops** can make the model stop almost at once, loop, or scribble one endless stroke. A
  stroke over 300 points counts as a runaway and stops early; the wrapper then retries with a 25%
  border in the photo's own background colour. Adding a border to every word made results worse
  overall, so it is only a fallback.
- **Start marker:** many words begin with a lone point at the crop's left edge. The wrapper drops it.
- **Loops:** the model sometimes repeats a short pattern instead of stopping. The wrapper spots a
  repeat (period up to 12 tokens over a 48-token window), stops and trims the repeated tail.

## Rebuilding the model

Everything happens in a work folder, `$INKSIGHT_WORK` (default `~/inksight-work`). Intermediate
files go in `$INKSIGHT_WORK/port/`.

1. **Environments.** A TensorFlow one (Python 3.11, [`scripts/requirements-tf.txt`](scripts/requirements-tf.txt)),
   only to read the original model. A conversion one
   ([`scripts/requirements-convert.txt`](scripts/requirements-convert.txt)).
2. **Download** `Derendering/InkSight-Small-p` into `$INKSIGHT_WORK/model`, and the
   `google-research/inksight` repo into `$INKSIGHT_WORK/repo` (for its test image). Pull the
   SentencePiece model from the SavedModel assets into `port/spm.model`.
3. `tf_ref.py` (TF env): runs the original model on the test word and saves reference tokens.
4. `export_weights.py` (TF env): writes `port/weights_f32.npz` with named PyTorch weights.
5. `parity.py`, `greedy_check.py`: PyTorch vs TF. Expect identical tokens. `tf_probe.py` dumps any
   inner TF tensor when something diverges.
6. `coreml_export.py --only enc --out $INKSIGHT_WORK/coreml_fixed` (encoder), then
   `coreml_export.py --only decane --out $INKSIGHT_WORK/coreml_ane` (decoder, `embed.bin`,
   `reltab.bin`, `vocab.json`). `ane_check.py coreml_fixed coreml_ane` decodes the reference word
   and compares. The older stateful decoder is `--only decfixed`, checked with `coreml_check.py`.
7. `quantize.py q8` (encoder, writes `coreml_q8`), then
   `SRC=coreml_ane OUT_PREFIX=coreml_ane_ MODELS=InkSightDecoder quantize.py q8`. Copy the 8-bit
   encoder into `coreml_ane_q8`: that folder is the released model.
8. `make_testset.py`, then `eval_coreml.py coreml_q8`: stroke distance, text and timing vs fp32.

Real-photo tools: `crop_real.py` (fixed crops of four Wikimedia Commons photos; download the files
named in the script into `$INKSIGHT_WORK/realtest/raw` first), `segment_words.py` (automatic word
boxes for a page photo), `render_sheet.py` and `render_page.py` (draw traced strokes over the
photos), `ink_cover.py` (stroke vs ink coverage).

## Demo app

[`ios-demo/`](ios-demo) traces every word image it finds, shows strokes, text, time per word and
memory, and writes `Documents/results.json`. It looks for `model/` and `words/` (PNG, one word each)
in its Documents folder, then in the app bundle.

- Set your own team and bundle identifier in Xcode before running on a device.
- On a device, copy the two folders in with Finder (file sharing is on), or add them to the app
  target as folder references.
- On the simulator, copy them into
  `xcrun simctl get_app_container booted com.example.inksightdemo data`. The simulator has no Neural
  Engine, so its timings don't say anything about a phone.
- Launch with `-autorun` to start straight away.

## Shipping it in an app

- Don't bundle the model: offer it as an optional download (your own server or Background Assets).
- Load it once right after download so the slow first Neural Engine preparation happens then.
- Keep the licence and credit with the download: InkSight by Google Research, Apache 2.0, and this
  port's [`NOTICE`](NOTICE).

## Licence and credit

Apache License 2.0: see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

InkSight is by Google Research. If you use it, please cite their paper:

```bibtex
@article{mitrevski2025inksight,
  title   = {InkSight: Offline-to-Online Handwriting Conversion by Teaching Vision-Language Models to Read and Write},
  author  = {Blagoj Mitrevski and Arina Rak and Julian Schnitzler and Chengkun Li and Andrii Maksai and Jesse Berent and Claudiu Cristian Musat},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2025},
  url     = {https://openreview.net/forum?id=pSyUfV5BqA}
}
```
