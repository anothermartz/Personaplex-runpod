# Two characters taking turns (test version)

An alternative to the PersonaPlex `/duet` page. Gemma 4 31B writes each line and Fish Audio Drama 3 says it, so replies should be smarter and sound better, with a pause between turns that you choose. The characters can't talk over each other.

**It has only been tried with stand-ins for the two models, not on a real GPU.** Whether both models fit on a 48 GB card and keep up is still to be measured.

It is separate from PersonaPlex: nothing here runs when the normal template starts.

## Trying it on a pod
- **GPU:** 48 GB of memory, such as an RTX A6000. Choose CUDA **13 or newer** in the filter.
- **Image:** an Ubuntu 22.04 or newer RunPod image, such as the PersonaPlex template's.
- **Disk:** 20 GB container disk, 80 GB volume on `/workspace`. The models are about 41 GB.
- **Port:** 8998 (HTTP).
- **Start command** (change `main` in both places to try another branch):
  ```
  bash -c "export DUO_BRANCH=main; curl -fsSL https://raw.githubusercontent.com/anothermartz/Personaplex-runpod/main/duo/autostart.sh | bash"
  ```

The pod stops itself after 3 hours. Change that with the `MAX_HOURS` variable; the other settings are listed at the top of `autostart.sh`. Terminate the pod when you are done, because a stopped pod still pays for its drive.

## Voices
Each voice is a short clip plus the words said in it, kept in `/workspace/duo-data/voices`. On a new drive the speech model invents four. Under **Voices** on the page you can listen to them, invent more, or use a clip of your own. Only use a real person's voice with their permission.

PersonaPlex's voices are in a format of their own and can't be used here.

## Trying the page without a GPU
```
pip install -r duo/requirements.txt
python duo/tests/fake_models.py &
python duo/server.py --voices /tmp/voices
python -m unittest discover duo/tests
```

## Licences
- [Drama 3](https://huggingface.co/fishaudio/drama-3): Fish Audio Community License. Free below $500,000 of yearly revenue, the page has to say "Built with Fish Audio", and it can't be offered to others as a speech service. The 4-bit version used here is unofficial.
- Gemma 4: Apache 2.0.
