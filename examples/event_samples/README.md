# Sound event test clips

These four clips were generated for this lab. Run them directly through Mic Scope's local YAMNet event detector to see its output. The table gives the highest score for each displayed label across the clip's short analysis windows. Mic Scope displays scores of **25%** or higher.

| Sample | Detector output | What to look for |
|---|---|---|
| [Yell](yell.wav) | **Shouting 26.2%** | YAMNet's **Yell** class is grouped under **Shouting**. This edited test clip lands just above the display threshold. |
| [Cough](cough.wav) | **Coughing 98.8%** | The strongest result comes from the first analysis window. |
| [Alarm](alarm.wav) | **Alarm 50.0%** | This example was trimmed and gain-adjusted to make the alert easier to detect in a short window. |
| [Siren](siren.wav) | **Siren 85.2%**, Alarm 66.8% | One sound can activate multiple labels. |

The full untrimmed yell scored below the display threshold on the default half-second steps. The supplied excerpt starts 0.56 seconds into the same recording, which puts more of the yell into the first window. That result shows how timing can affect detection. **Crying** is also a supported label. This set has no verified crying clip.

## Run the samples

In Mic Scope 1.7, select **Open WAV** and choose an example or select **Browse for WAV…**. The waveform, mel spectrogram, and event windows share the file timeline. Click a marker or select a result to see the FFT centered on that analysis window. Each marker spans the window that produced a score, so its edges can extend beyond the sound itself. This works with microphone capture off.

For the command-line version, run from the repository root with NumPy, SciPy, and LiteRT installed:

```powershell
python -m examples.detect_sound_events --windows
```

To score one clip, pass its path:

```powershell
python -m examples.detect_sound_events examples/event_samples/yell.wav
```

The script reads local WAV samples and prints scores. It leaves microphone capture off. For a live check, enable **Detect sound events** in Mic Scope and play the WAV near the selected mic. Speaker volume, room acoustics, and window timing can affect live scores.
