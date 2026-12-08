"""Hardware diagnostic: webcam, microphone, speaker, optional ESP32. Alarm and microphone are tested separately.

    python tools/hardware_check.py [--esp32-port COM5]
"""
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config


def check_webcam(idx):
    try:
        import cv2
        cap = cv2.VideoCapture(idx)
        ok, frame = cap.read()
        cap.release()
        return ("OK  %dx%d" % (frame.shape[1], frame.shape[0])) if ok else "FAIL: camera opened but no frame"
    except Exception as e:
        return f"FAIL: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esp32-port", default="")
    a = ap.parse_args()
    cfg = load_config()
    print("Webcam      :", check_webcam(cfg.camera_index))

    from src.alerts.audio_alert import AudioAlert
    from src.alerts.voice_assistant import VoiceAssistant, list_microphones
    audio = AudioAlert(cfg.alerts.volume)
    print("Speaker     : playing a 0.4 s test tone... (did you hear it?)")
    audio.test_tone()
    time.sleep(0.6)
    mics = list_microphones()
    print("Microphones :", mics if mics else "none found / PyAudio or SpeechRecognition missing")
    print("Microphone  : say something within 8 seconds (alarm is NOT playing)...")
    print("             ", VoiceAssistant(cfg.voice).test_microphone())
    if a.esp32_port:
        from src.hardware.esp32_controller import ESP32Controller
        from src.utils.levels import AlertLevel
        e = ESP32Controller(a.esp32_port, cfg.hardware.baudrate)
        print("ESP32       :", e.enable(True))
        for lvl in AlertLevel:
            e.set_level(lvl); time.sleep(0.8)
        e.close()
    else:
        print("ESP32       : skipped (pass --esp32-port COMx to test)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
