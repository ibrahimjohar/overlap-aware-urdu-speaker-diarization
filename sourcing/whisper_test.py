import os

os.add_dll_directory(
    r"D:\Overlap-Urdu FYP - Development\overlap-aware-urdu-speaker-diarization\.venv\Lib\site-packages\torch\lib"
)
_lib = r"D:\Overlap-Urdu FYP - Development\overlap-aware-urdu-speaker-diarization\.venv\Lib\site-packages\torch\lib"
os.environ["PATH"] = _lib + os.pathsep + os.environ["PATH"]
import pathlib
import sys
import time

from faster_whisper import WhisperModel

vid, secs = sys.argv[1], float(sys.argv[2])
root = pathlib.Path(r"D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus")
wav = next(root.rglob(f"*{vid}*.wav"))
print("file:", wav)

t0 = time.time()
model = WhisperModel("large-v3", device="cuda", compute_type="float16")
print("model loaded in", round(time.time() - t0, 1), "s")

t1 = time.time()
segs, info = model.transcribe(
    str(wav),
    language="ur",
    word_timestamps=True,
    vad_filter=True,
    clip_timestamps=f"0,{secs}",
)
out = [
    f"{s.start:.1f}-{s.end:.1f} {s.text} (logprob {s.avg_logprob:.2f})" for s in segs
]
dt = time.time() - t1

open("whisper_test.txt", "w", encoding="utf-8").write("\n".join(out))
print(
    f"transcribed {secs:.0f}s of audio in {dt:.1f}s -> {secs / dt:.1f}x real time; {len(out)} segments"
)
