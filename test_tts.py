import pyttsx3
import time

def test_tts():
    print("Initializing TTS engine...")
    try:
        engine = pyttsx3.init()
        print("Saying 'Hello'...")
        engine.say("Hello. This is a safety system test.")
        print("Running and waiting...")
        engine.runAndWait()
        print("Speech finished.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_tts()
