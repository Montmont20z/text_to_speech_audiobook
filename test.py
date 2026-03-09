from kokoro_onnx import Kokoro
kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
samples, sr = kokoro.create("This is a test of the rendering pipeline.", voice="am_adam", speed=1.0, lang="en-us")
import soundfile as sf
sf.write("test.wav", samples, sr)