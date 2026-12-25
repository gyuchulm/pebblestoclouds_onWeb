# Pebbles to Clouds_on Web

**Gyuchul Moon** · AI + Web Audio · 2023

[Play the instrument](https://pebblestoclouds.com/#player) · [Read the artist’s statement](https://www.gyuchulmoon.com/works/pebbles_to_clouds_onweb/)

*Pebbles to Clouds_on Web* is a sound work for the browser built with RAVE (Real-time Variational Autoencoder). A listener supplies a short recording. Five models offer five ways to hear it again.

Try the guitar sample with the Water model. Listen for the instant a string is plucked, then follow the note as it fades. How much of the gesture can you still hear when the sound of the string changes?

![The Water model reconstructing a guitar recording. Three panels show the source waveform, the encoded features and the resulting waveform.](docs/instrument.png)

## From moving objects to particles of sound

In Gyuchul Moon’s [solo exhibition *Pebbles to Clouds*](https://www.gyuchulmoon.com/works/pebbles_to_clouds/) at Art Space Boan in Seoul, motors set pebbles and sand in motion. Vertical and horizontal movements crossed within a structure. The artist could determine how the mechanism moved, but the path of any one pebble, the pitch of its next impact and the rhythm of successive collisions remained open to chance.

The exhibition explored this relationship at other scales. Mirrors redirected light as it changed over time. In an audiovisual performance, terrain data provided the ground for a digital landscape of roughly a hundred million particles.

The web work takes sound itself as the particle. A brief recording holds many events at once. In a guitar note, the scrape of a finger, the vibration of the string and the resonance of the body overlap. What happens to the form of that note when a machine takes it apart and builds it again?

## A second order of nature

Moon’s work with RAVE draws on natural sounds, noise and music with nonlinear structures. Traces of this material enter a new sound through the patterns a model has learned. The listener supplies the timing and texture of a particular recording. The model shapes what can be reconstructed from it.

A small irregularity can change how we hear an entire phrase. A click might sound like a fault on the first pass. Heard again in relation to the next attack, it might mark the beginning of a rhythm. The boundary between music and noise shifts with the listener’s attention.

Moon describes this possibility as a *second order of nature*. In the installation, a motor set the conditions for a rhythm that no one had scored. In the browser, the encounter between a recording and a trained model opens a similar question. How much of what we hear did anyone set out to compose?

## Inside the instrument

The three panels follow the same recording from left to right in time.

### Source · Pebbles

The upper panel draws the recording as a field of dots. Their vertical spread follows the peaks in the waveform. A sharp attack opens up the field. A quiet passage draws it back towards the centre.

### Latent

RAVE’s encoder compresses the waveform into a sequence of short frames. Each column in the grid represents one frame. Each row tracks a feature the model has learned. Green marks the strongest values. In the Water example above, the guitar recording becomes 147 frames across 16 channels.

### Output · Clouds

The decoder uses those features to synthesise a waveform. The lower panel draws it with finer, more numerous dots. Play the two recordings in turn and follow the green line to compare the same moment in each.

## Listening with five models

1. Choose **Water** and select **Use a sample**. Press **Play** under **Source** to hear the guitar.
2. Select **Transform**, then press **Play** under **Output**. Listen once for the timing of the notes and again for the texture of the gaps between them.
3. Keep the recording and switch to **Artifact**, **Biomech**, **Budha** or **Pad Soundscape**. Press **Transform** after each change. Save any version you want to keep with **WAV** before moving on.
4. Try **Record** with your own voice, or **Upload** an audio file up to 20 seconds long. A whispered word and the same word sung make a useful pair.

The instrument runs inside the browser using ONNX Runtime Web and the Web Audio API. Each model requires an initial download of about 10–61 MB. Recordings and generated sounds stay on your device. You can save the output as a 44.1 kHz, 16-bit mono WAV file.
