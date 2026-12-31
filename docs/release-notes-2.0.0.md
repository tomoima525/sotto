# Sotto 2.0.0

- **Live text while you speak**, in every input mode.
- **Faster and better with mixed Japanese and English.** On 40 real dictations, text
  was ready 0.8 s after release (1.x: 2.6 s) and 17 of 32 English terms came out
  exactly right (1.x: 10). Other accuracy differences could be chance. See
  [the evaluation](v2-evaluation.md).
- **Sotto.app**: `sotto install-app` adds an app you can open from Spotlight.
- **Left Option** can be the hotkey, and **Esc** cancels a dictation.

## Before you upgrade

- **Download the new models** with `sotto download` (2.5 GB).
- **Grant permissions again.** Sotto.app has its own, separate from your terminal's.
- **There is no cleanup step any more.** 1.x used a small LLM that removed more
  fillers ("um", その) but sometimes changed what you meant. Whisper models are gone
  too.
- Your hotkey, language, microphone and input mode are kept. Streaming becomes Toggle.

## Free up space

Sotto doesn't delete the 1.x models, because other apps may use them too. To remove
them, open the model cache in Finder:

```sh
open ~/.cache/huggingface/hub
```

Then move these folders to the Trash, if you have them and nothing else needs them:

- `models--mlx-community--Qwen3.5-4B-4bit`
- those starting with `models--mlx-community--whisper-`

## Going back

Version 1.1.0 is still tagged. Quit Sotto, then in
`~/Library/Application Support/sotto/` replace `config.toml` with
`config-1.x.toml`.
