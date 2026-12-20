# ReMix (1.0)

## An audio spatialiser that separates stems of a song and places them around the listener for an immersive listening experience.
> Output demos of tested songs [here](https://youtu.be/GdZYN0wQXBQ)
> **Download:** Apps for Apple Silicon and Windows are on the [Releases page](https://github.com/aryn-pathak/ReMix/releases/latest). Can also be run from source, refer to the README further.
> NOTE: the first run downloads htdemucs (stem separation model), which is ~50MB and may take time. Other runs take less time, but still take time to separate stems, depending on the device (GPU or CPU).

### Requirements
- Tested on Python 3.12+, might work on older versions.
- [SADIE II dataset](https://zenodo.org/records/12092466/files/D1_HRIR_SOFA.zip?download=1), subject D1 (Neumann KU100), 48 kHz (Not included in this repo)
- Headphones to experience the effect. Doesn't work well on speakers

### Run
> NOTE: the default `torch` from PyPI is the CUDA build and pulls in several GB of NVIDIA packages (vs ~200 MB for CPU only). If you don't have an NVIDIA GPU, install the smaller CPU-only build first with ```pip install torch --index-url https://download.pytorch.org/whl/cpu```

In a virtual environment, install the dependencies: ```pip install -r requirements.txt```

> `matplotlib` is only needed for the reference scripts (`visualisation.py`, `analysis.py`).

And download SADIE II linked above and save it in the project root as `SADIEII_KU100.sofa`.

Run ```python main.py path/to/song.mp3```

Pick from options:
- **Room size**: Small, Medium, Large, or custom dimensions in meters.
- **Room type**: Studio, Church, Outdoors, or custom absorption coefficients (0.01–1) for the ceiling, floor and walls. Higher means more absorbent and less echo. Real rooms have furniture that absorbs a lot, so low custom values may sound echoey.
- **Distance**: how far the instruments sit from you, in meters.

> NOTE: the first run downloads htdemucs (stem separation model), which is ~50MB and may take time. Other runs take less time, but still take time to separate stems, depending on the device (GPU or CPU).

Stem separation runs on the GPU if one is available (Apple Silicon via MPS, or NVIDIA via CUDA), otherwise on the CPU. After the first run the model is cached, so it works offline. The output is written next to the input song as `<song>_spatialised.wav`.

## Files

- `main.py`: The main file to run. Asks for the room setup, separates the song into stems, processes them with `audio.py`, and saves the result.
- `audio.py`: The functions that apply the cues to the audio and process it.
- `compute_absorption.py`: A one-time-run script that calculates a constant set of dB/m attenuation values for different frequencies, used for air absorption. Uses the ISO 9613-1 standard.
- `visualisation.py`: A set of functions I used to try understanding the HRIRs.
- `analysis.py`: An experimental (incomplete) attempt at compressing HRIRs. Not used by the main pipeline, so it's safe to ignore.

## How it works

Each of the six stems is rendered binaurally on its own and placed at a different position, spread evenly in a circle around the listener. `audio.py` applies 6 psychoacoustic cues to create a sense of direction, space, and distance.

Cues used:

- *HRIR, for direction* (a collection of interaural time difference, interaural level difference, and pinna filtering): convolves the signal with an impulse response recorded by placing a speaker at a particular azimuth and elevation around a mannequin.
- *Level falloff, for distance*: the loss of energy (loudness) of sound over distance (inverse square law).
- *Air absorption, for distance*: frequency-dependent attenuation, meant to replicate how air absorbs sound. Uses an equalizer to apply the attenuation calculated by `compute_absorption.py`, multiplied by distance.
- *Direct-to-reverberant ratio (DRR), for distance*: the balance of direct sound to reverb indicates distance relative to the room.
- *Early reflections, for space*: the 5-35 ms reflections that imply room size and spaciousness (relying on the precedence/Haas effect so they fuse with the direct sound). These also have HRIRs applied to replicate the direction each reflection comes from, which the brain uses without you noticing.
- *Late reverb, for space*: the diffuse tail that conveys the room's size and absorption.

For each stem, the direct sound (with falloff, absorption and HRIR), early reflections, and late reverb are created separately and added together, left and right channels separately. The result is scaled to prevent clipping.

A more detailed explanation of each cue, and what I tried along the way, is [here](how_it_works.md).

The song spatialisation concept is a demo for the concepts behind it, which can be used in a lot of applications like video games, movies, producers who can’t afford a studio, etc.
This is a very initial version I made to learn how spatialisation and externalisation works from scratch, which involved learning 6-7 psychoacoustic cues.
 
Very roughly, this does what binaural audio is supposed to do, but while binaural audio sounds more vague and has poor localisation and feels "inside the head", this is much more realistic and feels like the sound comes from the environment around, and location is also much better due to HRTFs from a dataset. Binaural audio also feels gimmicky as it pans the audio, but this places the stems of an audio around the listener in a fixed position, making it sound more open. 
 
The idea of this came to me when I incorrectly wired a headphone, making it mono, feeling like it was off and the headphones were bad. I had the perception that stereo was just for panning effects and "surround sound" which is gimmicky and not really important. But when I ended up fixing them, they sounded orders of magnitude better. This made me realise that stereo gives instruments more space to be separated and sound large. This project takes that further; what if instruments are actually "physically" placed around the listener, making it literally sound open and separate, like a band. And I think I'm really proud of the results :D

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Acknowledgements

- **SADIE II**: SADIE Database Copyright 2018 The University of York, licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The D1 (KU100) HRIR file is bundled in the prebuilt app.
  This product includes data developed at The Audio Lab, University of York, UK
  (Cal Armstrong, Lewis Thresh, Gavin Kearney) as part of the SADIE Project.
  [Database link](https://www.york.ac.uk/sadie-project/database.html)

- **HT Demucs**: Stem separation uses Hybrid Transformer Demucs by Meta AI
  ([repository](https://github.com/facebookresearch/demucs)).
