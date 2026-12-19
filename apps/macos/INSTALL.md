# Installing Lattice Studio

Lattice Studio runs chat, embeddings, quantization and LoRA training on your Mac.
The app includes the engine. Once you have the app and a model, you can work
offline without installing Python, Rust or command-line tools.

For signing, notarization and distribution, see [`DISTRIBUTION.md`](DISTRIBUTION.md).
For the engine, command-line tools and HTTP server, see the [main README](../../README.md).

---

## Requirements

- **macOS 14 (Sonoma) or later.** Use a build for your Mac’s processor.
- **Apple silicon for Metal chat.** For CPU chat, including on Intel Macs with
  a compatible build, use a 16-bit model.
- **Disk space for models.** Chat downloads are about 1.76 GB or 4.56 GB.
  Text encoders range from about 90 MB to 8.06 GB. Check the estimate on
  each row and leave extra room for imports and quantized copies.

---

## 1. Get the app

### Install a `.dmg` someone built

If you have a `Lattice.dmg` from a developer you trust, open it and go to
[step 2](#2-install-and-open-it). You need no developer tools.

### Build it from source

With Xcode (Swift 6.3 or later) and a Rust toolchain installed, run this from
the repository root.

```bash
./apps/macos/scripts/package-app.sh
```

The script builds the Swift app and all ten engine binaries. It creates
`apps/macos/dist/Lattice.app`, `Lattice.dmg` and `Lattice.zip`.
Open the disk image to install the app.

A downloadable, signed release is planned. For now, use one of the options above.

---

## 2. Install and open it

1. Drag **Lattice** from the `.dmg` into your **Applications** folder.
2. Open **Lattice** from Applications. The local build has an ad hoc signature
   and lacks Apple notarization.
3. If macOS cannot verify the developer, proceed only if you trust the source
   and know the app is intact. Follow [Apple’s guidance](https://support.apple.com/en-us/102445)
   to review the alert in **System Settings → Privacy & Security**.
   **Stop** if macOS reports malware or says the app is damaged.

---

## 3. Get your first model

Open **Model library** in the sidebar (⇧⌘L). Search by name or choose
**Chat**, **Embed** or **On this Mac**.

### Download from Hugging Face

1. Try **Qwen3.5 · 0.8B** (about 1.76 GB) for chat or **MiniLM L6**
   (about 90 MB) for text similarity.
2. Choose **Download**. The engine verifies checksums for the selected model.
   Use **Cancel** to stop a transfer or **Retry** after a failure.
   Canceling a snapshot can leave partial files in a hidden folder named
   `.<model>.part-<pid>-<sequence>` in your library.
3. Choose **Open** to chat or compare text. In **Embed**, start with an empty
   text box, choose **Try an example**, then **Compare**. Select a cell off the
   diagonal to see the pair and score. For images, open **…** on a downloaded
   Qwen3.5 model and choose **Compare images**.

Downloads and opening model pages require a network connection. Use **…** to
copy a Hugging Face URL. Offline, you can open local models and import folders.

### Import a local folder

Choose **Import folder…**. Include a readable `config.json`, the model’s tokenizer,
the safetensors weights and any shard index. For a catalog model, use the last
part of its Hugging Face name (such as `Qwen3.5-0.8B`) as the folder name.
Studio copies it to the library shown below the list. It won’t replace an existing folder.

---

## 4. Start chatting

1. Open **Chat** and select a chat model.
2. **CPU bf16** starts a process for each message. **GPU Metal** supports both
   16-bit and Q4 models and can keep a model loaded between messages. Choose
   **Load model** to preload it. **IN MEMORY** shows the resident model and weights.
3. Type a message and send it. Turn on **Reasoning** to see the thinking trace
   separately from the answer. Your chat messages stay on your Mac.

---

## Troubleshooting

- **macOS blocks the app.** Check the alert in [step 2](#2-install-and-open-it).
- **A model is missing or unavailable in Chat.** Choose **Embed** for a text encoder.
  For a Q4 copy, switch to **GPU Metal** or use the original model on CPU.
- **An import fails.** Check every shard and the expected tokenizer file
  (`vocab.txt` or `tokenizer.json`). Six catalog downloads, including MiniLM L6,
  omit `config.json`. Folder import needs it. Use a complete folder from the same
  revision or download the model in Studio.
- **Where are my models?** Check the path below the library list. The default is
  `~/.lattice/models`. If you set `LATTICE_MODEL_CACHE`, use an absolute path.
  Choose **… → Reveal in Finder** to locate a model. To remove it, move its
  folder to the Trash after closing Studio.
