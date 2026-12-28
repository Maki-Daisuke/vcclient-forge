import io, json, tarfile
from pathlib import Path
import soundfile as sf

target = Path('misc/context-study/long')
target.mkdir(parents=True, exist_ok=True)
selected = []
speakers = set()
with tarfile.open('misc/context-study/librispeech-test-clean.tar.gz', 'r|gz') as archive:
    for member in archive:
        if not member.name.endswith('.flac'):
            continue
        speaker = Path(member.name).parts[2]
        if speaker in speakers:
            continue
        with archive.extractfile(member) as source:
            data = source.read()
        info = sf.info(io.BytesIO(data))
        if info.duration < 17.0:
            continue
        (target / (speaker + '.flac')).write_bytes(data)
        selected.append({'speaker': speaker, 'source': member.name, 'duration': info.duration})
        speakers.add(speaker)
        if len(selected) == 3:
            break
(target / 'sources.json').write_text(json.dumps(selected, indent=2), encoding='utf8')
print(json.dumps(selected, indent=2))
