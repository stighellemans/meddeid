# Faster Dutch notes on a CPU

If Dutch notes take too long on a computer without a GPU, try OpenVINO.
It runs locally and uses a smaller copy of the same model. Your existing
installation keeps using PyTorch until you choose OpenVINO.

## Try one note

Use Python 3.11 or newer on an x86-64 computer. Run these commands in your
[Python environment](../start/quickstart.md#install).

```bash
python -m pip install "meddeid[openvino]==0.5.1"
meddeid deidentify --model stighellemans/meddeid-dutch-synth --backend openvino --text "Jan Peeters kwam op controle."
```

The first run downloads the model. Check that the name is masked.
To compare results, run the second command again without `--backend openvino`.
To use a local file, replace `--text "Jan Peeters kwam op controle."` with
the path to the file.

## What to expect

In one test on a four-core Windows server, the same set of 178 synthetic
documents took about **36 seconds with OpenVINO and 134 seconds with PyTorch**
when sent one text at a time. Sending 16 texts together took about 33 seconds
with OpenVINO. You can keep sending one text at a time.

Your speed depends on your computer and the length of your notes. These
times cover text processing only. Reading and rebuilding PDFs takes extra time.

**Check what gets masked.** The two methods had similar overall scores,
but OpenVINO left part of one healthcare organization's name visible where
PyTorch masked it. Compare the results on representative local examples before
switching.

## Use it in an application

- **Python** — Add `backend="openvino"` to `Deidentifier.from_pretrained(...)`.
- **Shared service** — Install `meddeid[server,openvino]==0.5.1` on the server
  and select OpenVINO there. Clients can keep sending the same requests.
- **English notes or Apple silicon** — Use the default PyTorch setup.

[Server settings, offline setup and test results](https://github.com/stighellemans/meddeid/blob/v0.5.1/docs/openvino.md)
