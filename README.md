# Pebbles to Clouds_on Web

AI + Web Audio · 2023

[Play the instrument](https://pebblestoclouds.com/#player) · [Project notes](https://www.gyuchulmoon.com/works/pebbles_to_clouds_onweb/)

*Pebbles to Clouds_on Web* is a browser-based sound work that explores how individual sounds come together to form rhythms and textures. It uses RAVE (Real-time Variational Autoencoder) to reconstruct a short recording with any of five trained models.

The same guitar phrase, for example, can retain the timing of each pluck while the sound of the string becomes difficult to recognise. Switching models makes it possible to hear which details of a recording persist, which disappear and which take on a different musical role.

![The Water model reconstructing a guitar recording. Three panels show the original waveform, the features encoded by RAVE and the reconstructed waveform.](docs/instrument.png)

## From moving objects to particles of sound

The project extends the solo exhibition [*Pebbles to Clouds*](https://www.gyuchulmoon.com/works/pebbles_to_clouds/) at Art Space Boan in Seoul. In one installation, motors set pebbles and sand in motion inside a structure that combined vertical and horizontal movement. The mechanism followed a fixed path, but each stone rolled, fell and struck other stones at unpredictable intervals. Those intervals gave the installation its rhythm.

Other works in the exhibition explored movement at different scales. Mirrors redirected light as it changed over time. An audiovisual installation and performance used terrain data to model a landscape of roughly a hundred million digital particles.

The web work takes sound itself as the material for this experiment. A single guitar note contains several overlapping events, from the brief scrape of a finger against a string to the longer resonance of the instrument’s body. Reconstructing the note through different models changes the relationships between these events. A scrape that was barely audible in the original can become the most prominent part of the sound.

## A second order of nature

The training material draws on natural sounds, noise and music with nonlinear structures. RAVE learns patterns in how these sounds change over time. During reconstruction, those patterns shape the way the model renders a new recording.

Small irregularities in the result can shift the boundary between music and noise. A click heard in isolation may sound like a glitch. As similar clicks recur across a phrase, the spacing between them can establish a pulse.

The idea of a *second order of nature* connects the two works. In the installation, the motors set the stones in motion, but the rhythm depended on the collisions between them. In the browser, a comparable uncertainty arises as the timing of a new recording interacts with patterns learned from other sounds.

## How the instrument works

Three panels show the stages of reconstruction. Time runs from left to right across all three.

### Source · Pebbles

The upper panel represents the input waveform as a field of dots. Their vertical spread follows the peaks of the recording. A sharp attack opens up the field, while quieter passages draw the dots towards the centre.

### Latent

RAVE’s encoder compresses the waveform into a sequence of short frames. The middle panel displays this information as a grid. Each column represents one frame, and each row tracks a feature the model has learned. Green marks the strongest values. In the example above, the Water model encodes the guitar recording into 147 frames across 16 channels.

### Output · Clouds

The decoder uses the encoded features to synthesise a new waveform. The lower panel renders it with finer, more numerous dots. A green line marks the playback position in each waveform so that the same passage can be compared before and after reconstruction.

## Listening with five models

**Record** captures sound from a microphone, **Upload** opens an audio file and **Use a sample** loads the included guitar recording. The instrument accepts up to 20 seconds of audio.

**Transform** processes the recording with the selected model. The source remains available when switching between **Water**, **Artifact**, **Biomech**, **Budha** and **Pad Soundscape**. Running the same phrase through each model makes differences in attack, resonance and decay easier to hear.

The **Play** controls allow separate playback of the source and output. **WAV** saves the current result as a 44.1 kHz, 16-bit mono audio file.

Audio processing runs entirely in the browser through ONNX Runtime Web and the Web Audio API. Each model requires an initial download of about 10–61 MB. Recordings and generated sounds stay on the device.
