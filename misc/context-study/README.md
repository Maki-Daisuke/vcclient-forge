# Context-length experiments

Exploratory measurements of ContentVec and RMVPE using JVS samples and LibriSpeech test-clean. Run the scripts from the repository root. Scripts and JSON files describe individual experiments; measurements use CPU unless otherwise specified.

- `audio/`: JVS sample WAVs from the [JVS corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus). The three official sample files contain the same utterance by three speakers.
- `long/`: FLAC samples selected from [LibriSpeech test-clean](https://www.openslr.org/12/). `long/sources.json` records the original file names.
- `librispeech-test-clean.tar.gz`: the downloaded LibriSpeech archive, used by `select_long.py`.

Audio files and the downloaded archive are ignored by Git. Check the original dataset terms before use or redistribution. The scripts require the ONNX models under `modules/`, which can be restored by starting the application.
