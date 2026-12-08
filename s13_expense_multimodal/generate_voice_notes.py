import os
import platform
import subprocess
import wave

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VOICE_NOTES = [
    ("voice_01.wav", "Spent 120 rupees on auto yesterday."),
    ("voice_02.wav", "Paid 250 rupees at Chai Point for snacks and tea."),
    ("voice_03.wav", "Bought medicines worth 410 rupees from Apollo Pharmacy."),
]


def _pad_wav_to_10_seconds(wav_path: str, target_seconds: float = 10.0) -> None:
    """Pad a spoken WAV file with silence so its duration is ~10 seconds."""
    with wave.open(wav_path, "rb") as wf:
        params = wf.getparams()
        frames = wf.readframes(wf.getnframes())

    frame_rate = params.framerate
    sample_width = params.sampwidth
    n_channels = params.nchannels
    bytes_per_sec = frame_rate * sample_width * n_channels
    target_bytes = int(target_seconds * bytes_per_sec)

    if len(frames) < target_bytes:
        frames = frames + (b"\x00" * (target_bytes - len(frames)))

    with wave.open(wav_path, "wb") as wf:
        wf.setparams(params)
        wf.writeframes(frames)


def generate_spoken_wavs() -> bool:
    """Generate real spoken 10-second WAV voice notes using Windows SAPI or pyttsx3."""
    if platform.system() == "Windows":
        for fname, text in VOICE_NOTES:
            out_path = os.path.join(BASE_DIR, fname)
            ps_cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.Rate = -1; "
                f"$s.SetOutputToWaveFile('{out_path}'); "
                f"$s.Speak('{text}'); "
                "$s.Dispose();"
            )
            res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True)
            if res.returncode == 0 and os.path.exists(out_path):
                _pad_wav_to_10_seconds(out_path, 10.0)
                print(f"Generated spoken 10s voice note: {fname} -> '{text}'")
            else:
                print(f"Warning generating {fname}: {res.stderr}")
        return True

    try:
        import pyttsx3
        engine = pyttsx3.init()
        for fname, text in VOICE_NOTES:
            out_path = os.path.join(BASE_DIR, fname)
            engine.save_to_file(text, out_path)
        engine.runAndWait()
        for fname, _ in VOICE_NOTES:
            out_path = os.path.join(BASE_DIR, fname)
            if os.path.exists(out_path):
                _pad_wav_to_10_seconds(out_path, 10.0)
                print(f"Generated spoken 10s voice note: {fname}")
        return True
    except Exception as exc:
        print(f"Could not auto-synthesize speech ({exc}). You can record your own 10s WAV files.")
        return False


if __name__ == "__main__":
    generate_spoken_wavs()
