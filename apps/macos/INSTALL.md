# Installing Lattice Studio

Lattice Studio is a native macOS app for running language models on your own Mac.
It does chat, embeddings, quantization, and LoRA fine-tuning, all fully offline.
The app bundles its own inference engine, so once it is installed there is nothing
else to set up: no Python, no Rust, no command line.

This guide is for people who want to install and use the app. If you want to build
the distributable bundle for other people (signing, notarization, icons), see
[`DISTRIBUTION.md`](DISTRIBUTION.md). For the engine, the command-line tools, and
the HTTP server, see the [main README](../../README.md).

---

## Requirements

- **macOS 14 (Sonoma) or later.**
- **An Apple Silicon Mac (M1 or later) for chat.** The chat engine runs on the
  Metal GPU, which is built for Apple Silicon. Intel Macs can run the app but fall
  back to a slower CPU path that supports fewer model formats.
- **Disk space for models.** A small chat model is about 1.5 GB; embedding models
  range from 90 MB to 1.3 GB. Models are stored under `~/.lattice/models`.

---

## 1. Get the app

The app is self-contained: the `.app` bundle carries the engine binaries inside it,
so a Mac that installs the bundle needs no developer tools. Today there are two ways
to get that bundle.

### Build it from source (the path that works today)

From a checkout of the repository, with Xcode (Swift 6.3+) and a Rust toolchain
installed, run:

```bash
./apps/macos/scripts/package-app.sh
```

This compiles the Swift app and all ten engine binaries in release mode and assembles
`apps/macos/dist/Lattice.app`, along with `Lattice.dmg` and `Lattice.zip`. Any of these
can be copied to another Mac and will run there without a toolchain.

### Install a `.dmg` someone built

If a developer hands you a `Lattice.dmg` (or you built one with the command
above), you do not need any developer tools to install it. Open the `.dmg` and go
to step 2.

> A signed, downloadable build hosted on the GitHub releases page is planned. Until
> that lands, the two paths above are how you get the app. Hosting a public download
> involves code-signing and notarization decisions that are still open.

---

## 2. Install and open it

1. Drag **Lattice** from the `.dmg` into your **Applications** folder.
2. The app is signed with a free ad-hoc certificate, not a paid Apple Developer ID,
   so the first launch needs one extra step. **Right-click** (or Control-click)
   **Lattice** in Applications, choose **Open**, then click **Open** in the
   dialog. macOS remembers this, so every launch after the first is a normal
   double-click.

   The terminal equivalent of that one-time step is:

   ```bash
   xattr -dr com.apple.quarantine /Applications/Lattice.app
   ```

---

## 3. Get your first model

Open **Model library** in the sidebar. Search by name or task, or choose
**Chat**, **Embed** or **On this Mac**.

### Download from Hugging Face

1. Try **Qwen3.5 · 0.8B** (about 1.76 GB) for chat or **MiniLM L6**
   (about 90 MB) for text similarity.
2. Choose **Download**. The engine verifies checksums for the selected model.
   Use **Cancel** to stop a transfer or **Retry** after a failure.
   Canceling a snapshot can leave partial files in a hidden folder named
   `.<model>.part-<pid>-<sequence>` in your library (by default `~/.lattice/models`).
3. Choose **Open** to chat or compare text. For images, use **…** on a downloaded
   Qwen3.5 model and choose **Compare images**.

Use **…** to copy the Hugging Face URL or, when online, open the model page.

### Import a local folder

Choose **Import folder…** even offline. Include `config.json`, the tokenizer, the
safetensors weights and any shard index. For a catalog model, use the last part
of its Hugging Face name (such as `Qwen3.5-0.8B`) as the folder name.
Studio copies it to the library shown below the list. It won’t replace an existing folder.

---

## 4. Start chatting

1. Open the **Chat** screen.
2. Pick your model from the selector. Embedding models do not appear here because
   they do not generate text. On Apple Silicon the GPU path runs both 16-bit and Q4
   models; the CPU path runs 16-bit models only.
3. Type a message and send it. The first message loads the model into memory. After
   that the app keeps the model warm, so follow-up messages skip the reload. The
   header shows the model and whether it is `warm` or `ready`.
4. Use the reasoning toggle to turn the model's thinking trace on or off. With it on,
   the thinking and the final answer are shown separately.

Everything runs on your Mac. Nothing is sent to a server.

---

## Troubleshooting

- **"LatticeStudio can't be opened because Apple cannot check it for malicious
  software."** This is the ad-hoc-signing prompt from step 2. Right-click the app,
  choose **Open**, then **Open** again. You only do this once.
- **A model does not appear in the Chat selector.** Embedding models are excluded
  from chat; import a generative (Qwen) model instead. On an Intel Mac, Q4 models are
  also excluded, so import a 16-bit model.
- **A model fails to import or load.** The folder must contain `config.json` and at
  least one `.safetensors` file. The app shows the error verbatim, and it usually
  names the missing file.
- **Where are my models?** Under `~/.lattice/models`. Delete a folder there to remove
  a model.
