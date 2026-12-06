"""Speech-recognition evaluation helpers: LibriSpeech clips (16 kHz float32 audio + reference text) and word error
rate after Whisper's English text normalizer (the Open ASR Leaderboard's), so every model is scored the same way.

Clips come from parquet files under .cache/asr-eval/: `librispeech_dummy` (hf-internal-testing's 73 validation clips,
for quick checks) or `librispeech_test_clean` (LibriSpeech test-clean, for the numbers we quote).
"""

import io
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EVAL = HERE / '.cache' / 'asr-eval'
_normalizer = None


def decode_audio(data: bytes) -> np.ndarray:
    import soundfile as sf
    audio, sr = sf.read(io.BytesIO(data), dtype='float32')
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == 16000, sr
    return audio


def librispeech(count: int | None = None, split: str = 'librispeech_dummy'):
    """(audio, text) pairs, in file order."""
    import pyarrow.parquet as pq
    n = 0
    for path in sorted((EVAL / split).rglob('*.parquet')):
        for row in pq.read_table(path, columns=['audio', 'text']).to_pylist():
            yield decode_audio(row['audio']['bytes']), row['text']
            n += 1
            if count is not None and n >= count:
                return


def normalize(text: str) -> str:
    global _normalizer
    if _normalizer is None:
        import json
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
        spelling = json.loads((HERE / '.cache' / 'hf' / 'whisper-tiny' / 'normalizer.json').read_text())
        _normalizer = EnglishTextNormalizer(spelling)
    return _normalizer(text)


def wer(refs: list[str], hyps: list[str]) -> float:
    import jiwer
    pairs = [(normalize(r), normalize(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r.strip()]
    return jiwer.wer([r for r, _ in pairs], [h for _, h in pairs])


def write_clips(split: str, count: int | None):
    """Writes clips as 16-bit WAV files and a manifest ([{file, text}]) for the browser bench (served by the dev
    server from the reference cache: /__models/asr-eval/<split>/...)."""
    import json
    import wave
    out = HERE.parent / 'reference' / '.cache' / 'asr-eval' / split
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, (audio, text) in enumerate(librispeech(count, split)):
        name = f'{i:04d}.wav'
        pcm = (np.clip(audio, -1, 1) * 32767).astype('<i2')
        with wave.open(str(out / name), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(pcm.tobytes())
        manifest.append({'file': name, 'text': text})
    (out / 'manifest.json').write_text(json.dumps(manifest))
    print(f'{len(manifest)} clips in {out}')


def score(results: str):
    """Word error rate of the browser bench's transcripts (bench.mjs --page asr-bench JSON lines)."""
    import json
    for line in Path(results).read_text().splitlines():
        if not line.startswith('{'):
            continue
        r = json.loads(line)
        clips = r.get('clips') or []
        if not clips:
            print(r.get('model'), 'error:', r.get('error'))
            continue
        refs = [c['reference'] for c in clips]
        hyps = [c['text'] for c in clips]
        audio = sum(c['seconds'] for c in clips)
        ms = sum(c['ms'] for c in clips)
        print(f"{r['model']}: WER {wer(refs, hyps):.4f} over {len(clips)} clips, {audio:.0f} s of audio in {ms / 1000:.1f} s "
              f"(RTF {ms / 1000 / audio:.3f}), load {r.get('load', {}).get('ms')} ms")


if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'clips':
        write_clips(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif sys.argv[1] == 'score':
        score(sys.argv[2])
