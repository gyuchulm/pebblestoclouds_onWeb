# Pebbles to Clouds_on Web

AI + Web Audio · 2023

[Play the instrument](https://pebblestoclouds.com/#player) · [Read my project notes](https://www.gyuchulmoon.com/works/pebbles_to_clouds_onweb/)

In my solo exhibition [*Pebbles to Clouds*](https://www.gyuchulmoon.com/works/pebbles_to_clouds/) at Art Space Boan in Seoul, I used motors to set pebbles and sand in motion. I could decide how fast a motor would turn and where the horizontal and vertical movements would meet. I couldn’t predict where a pebble would land or when the next one would strike it. Those intervals became the rhythm of the work.

With *Pebbles to Clouds_on Web*, I wanted to take that experiment into sound itself. What happens if I treat a sound as a collection of particles? How much can I change the relationships between them before I hear something else?

I built a browser instrument with RAVE (Real-time Variational Autoencoder) so you can explore these questions with a recording of your own.

![A guitar recording passing through the Water model. The three panels show the original waveform, the features encoded by RAVE and the reconstructed waveform.](docs/instrument.png)

## From pebbles to clouds

In the exhibition, I worked with particles at very different scales. Alongside the sound of pebbles rolling and colliding, I used mirrors to shift the path of reflected light. For an audiovisual performance, I modelled a landscape from terrain data and set roughly a hundred million digital particles in motion.

I carried a question from those works into the web piece. At what point do I stop hearing individual impacts and begin to hear a continuous texture?

A single guitar note gives me a way into that question. I can follow the scrape of a finger against a string, the vibration of the string and the resonance of the wooden body. All of these sounds overlap, yet I can also hear them as one event. By taking a recording apart and reconstructing it with different models, I can listen for the moment those elements come together or drift apart.

## A second order of nature

I work with recordings of natural sounds, noise and music with nonlinear structures. I’m interested in what a machine learns from these sounds and how that learning becomes audible when it reconstructs an unfamiliar recording.

Even a slight change in timing or frequency can draw my attention to a sound I would otherwise overlook. A click in the middle of a phrase might strike me as a glitch. When I hear it again, I might find myself counting from it. That shift in how I listen is where I want to explore the boundary between noise and music.

I think of this as a *second order of nature*. In the installation, I built a mechanism and listened to the rhythms that emerged as the stones moved. Here, I bring a recording into contact with a trained model and listen for a rhythm I couldn’t have composed in advance.

I chose the web because I wanted to open that process to anyone with a browser. You can bring a sound from the room you’re in, hear it change and decide what to listen for next.

## Inside the instrument

I’ve laid out three views of the same recording. Time runs from left to right in each one.

### Source · Pebbles

I draw the incoming sound as a field of dots. Their vertical spread follows the peaks in the waveform. A sharp attack opens up the field. A quiet passage draws it back towards the centre.

### Latent

RAVE’s encoder compresses the waveform into a sequence of short frames. I’ve made this intermediate stage visible as a grid. Each column represents one frame, and each row follows a feature the model has learned. Green marks the strongest values. In the example above, the Water model encodes the guitar recording into 147 frames across 16 channels.

### Output · Clouds

The decoder uses those features to synthesise a new waveform. I draw it with finer, more numerous dots. Play the two recordings in turn and follow the green line to compare the same moment in each.

## Listening with five models

1. Choose **Water** and select **Use a sample**. Press **Play** under **Source** to hear the guitar.
2. Select **Transform**, then press **Play** under **Output**. Listen once for the timing of the notes and again for the texture of the gaps between them.
3. Keep the recording and switch to **Artifact**, **Biomech**, **Budha** or **Pad Soundscape**. Press **Transform** after each change. Save any version you want to keep with **WAV** before moving on.
4. Try **Record** with your own voice, or **Upload** an audio file up to 20 seconds long. Try whispering a word and then singing it. What can you still recognise in both versions?

I use ONNX Runtime Web and the Web Audio API to process sound in your browser. The first time you use a model, your browser downloads about 10–61 MB. Your recordings and the sounds you generate stay on your device. You can save the output as a 44.1 kHz, 16-bit mono WAV file.
