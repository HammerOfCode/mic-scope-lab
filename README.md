# Mic Scope Lab

Mic Scope is a Windows desktop lab for learning how to read audio. Use a live microphone to connect what you hear with the waveform, digital levels, pitch, frequency spectrum, and mel spectrogram. Compare two microphones on shared scales to see how their placement, gain, and response change the same sound.

Start with the [audio learning guide](docs/audio-guide.md). It explains each view, gives the FFT and mel formulas used by the app, and includes two runnable experiments with synthetic signals.

Build the Windows executable using the instructions below, then open it from the candidate directory printed by the build. Mic Scope runs as a desktop application.

1. Choose a Windows recording device and channel under **Microphone A**. Select **Add microphone** before capture to enable a side-by-side comparison.
2. Select **Start capture**. Speak or hum once so both microphones receive the same sound.
3. Select **Stop capture** to release the inputs and hold the last plots. To connect a new device, plug it in and reopen Mic Scope.

Select **Spectrum and mel** to inspect the frequency plots during or after capture. Audio analysis continues when you switch tabs.

## UI samples

These screenshots show Mic Scope with synthetic input signals and example microphone names. Use **Theme** in the toolbar to switch between Light and Dark.

### Waveforms and pitch

![Mic Scope comparing two waveform traces with level readouts and a pitch history](docs/images/waveforms-and-pitch.png)

### Fourier spectrum and mel spectrogram

![Mic Scope comparing two FFT spectra and two mel spectrograms with a purple-to-orange power scale](docs/images/spectrum-and-mel.png)

### WAV analysis timeline

The bundled siren example shows overlapping event windows. Selecting a result places the cursor on the waveform and mel spectrogram and updates the FFT.

![Loaded siren WAV showing the waveform, FFT, mel spectrogram, and overlapping Alarm and Siren event windows](docs/images/wav-analysis.png)

## Sound event samples

Select **Open WAV**, then pick a bundled example or browse for a local WAV. The waveform, mel spectrogram, and colored event windows share the file timeline. Click the timeline, move with the arrow keys, or select a detection to see the FFT at that point. The app processes the file locally without opening the microphone or playing audio. It accepts mono or stereo 16-bit PCM WAVs up to 30 seconds. A yell appears under **Shouting**.

The [sample guide](examples/event_samples/README.md) lists the expected detections. To check the same files from the command line:

```powershell
python -m examples.detect_sound_events --windows
```

## Read the measurements

- The waveforms share an amplitude axis and a selectable 10, 20, or 40 ms window. Use **Vertical zoom** to inspect quiet signals. At 1×, the plot shows the full digital scale. At higher zoom, large peaks may run off the visible scale. Peak and RMS are digital levels in dBFS and are independent of zoom. Keep both microphones at the same distance from the source and note any gain or audio enhancements set in Windows.
- Pitch history covers the last 10 seconds on a 60–1,000 Hz logarithmic scale. Gaps mark frames without an estimate.
- The Fourier spectrum shows the magnitude of the latest short audio frame in dBFS, using a one-sided FFT and a Hann window. The mel spectrogram shows the last six seconds of mel-band power. Low frequencies are at the bottom. Purple marks lower power and orange and yellow mark higher power on a fixed −85 to −25 dBFS color scale. Both microphones share the same scales, up to 8 kHz or the lower input's Nyquist frequency.
- **Pitch coverage** is the percentage of frames above −55 dBFS with a pitch estimate. Check accuracy by comparing the readout with a known reference tone.
- For two microphones on an interface, select the same device and choose distinct channels, such as **Channel 1** and **Channel 2**. Mic Scope reads both channels in one stream so the displayed samples share the same capture timing. If Windows lists the microphones as separate devices, select each device. The plots share a scale, but separate streams can have different latency. If the controller supplies one mixed mono signal or duplicates that signal across channels, Mic Scope cannot recover separate microphones.
- **Detect sound events** estimates whether each selected input contains crying, coughing, shouting, an alarm, or a siren. [Google's YAMNet](https://www.kaggle.com/models/google/yamnet/tfLite/classification-tflite/1) runs locally on roughly one-second windows, refreshed twice a second. Recent detections remain visible for about two seconds. Scores are model outputs and can be wrong or missed. The bundled model is distributed under [Apache 2.0](assets/LICENSE-YAMNet.txt).
- Mic Scope keeps short audio buffers and display measurements in memory.

## Build on Windows

Use the official Windows x64 CPython 3.14.11 interpreter and the pinned Windows x64 uv 0.14.0 tool under `%LOCALAPPDATA%\MicScopeLab\toolchain`. The build verifies the uv executable's SHA-256 digest. Place the reviewed source in a child directory of your private build profile, for example `%LOCALAPPDATA%\MicScopeLab\Source`. Use `-ProfileDirectory` if your approved build profile uses a different name. Keep build inputs out of directories whose parent paths can be changed by other users.

```powershell
& "$env:LOCALAPPDATA\MicScopeLab\Source\Build-MicScope.ps1"
```

The build copies only its declared inputs to a new private directory under `%LOCALAPPDATA%\MicScopeLab`, verifies the model digest, and installs the exact wheel versions and hashes in [release-requirements.lock](release-requirements.lock). It tests the packaged model locally and writes a SHA-256 checksum and CycloneDX inventory beside the executable. The inventory distinguishes packages installed in the build environment from native files and the model embedded in the executable.

For external distribution, give the build script the approved **SigningThumbprint** and **TimestampServer**. The script checks that the certificate has a private key and that Windows verifies the publisher signature and timestamp. Distribute only the verified signed executable, checksum, and inventory through the approved release channel. Run Mic Scope as a standard user.

We will soon update the repository to work on Linux
