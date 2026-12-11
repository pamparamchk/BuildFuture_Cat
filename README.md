# BuildFuture_Cat
An interractive OpenCv based cat game and photobooth
# Features
- **Interactive cat** Hand animated(no ai) that walks, eats, sleeps(when idle for too long), can be picked up and moved around, can be fed with fish or gingerbread(Do not feed real cats gingerbread)
- **Treats** Feed the cat using treats from the sardine can(pinch near the can)
- **Christmas Mode** Santa and elf hats, a cat with a little elf hat, gingerbread with a hat, everyon gets hats! + Falling snow, gingerbread treet instead of fish, animated garland.
- **Photobooth** A photobooth mode which snaps 5 pictures(sadly not compatible with the recent Christmas photobooth trend). 8 filters to choose from(including "no filter" filter)
## Requirements
- **Python** vers 3.11.x or 3.12.x
- **Camera** if you have two cameras, the program will favour the camera with the highest index(index 0 is usually built in camera). To change that, switch the 0s and 1s
```python
for index in [1, 0]:
```
- **Python libraries** Listed in `requirements.txt` (`opencv-python`, `numpy`, `mediapipe==0.10.21`)
```bash
pip install -r requirements.txt
```
# Troubleshooting
**Placeholders appear instead of pixel sprites** confirm assets/ is in the same directory as main,py and contains all sprites(insert sprite names later)
**Webcam not found** make sure there isn't any other app using your camera and allow camera acces in your piracy settings.
