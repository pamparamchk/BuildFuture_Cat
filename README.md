# BuildFuture_Cat
An interractive OpenCv based cat game and photobooth created for [Build Future](https://buildfutureukraine.org/) by one of its students for the upcoming Christmas party.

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
# Troubleshooting
**Placeholders appear instead of pixel sprites** confirm assets/ is in the same directory as main,py and contains all sprites(cat_sprites.png, cat_sprite_XMAS.png, Cat_food.png, snowflakes.png, hats.png, gingerbread.png)
**Webcam not found** make sure there isn't any other app using your camera and allow camera acces in your piracy settings.
**Hands/face not recognised** please check that the camera sees you hands(do not bring your hands to close to the lens), face, check that the lighting in your room is good enough.

# Setup and run
```bash
git clone [https://github.com/pamparamchk/BuildFuture_Cat.git](https://github.com/pamparamchk/BuildFuture_Cat.git)
cd BuildFuture_Cat

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

## Gameplay
### Interacting with cat and treats
- **Pinch and Drag** bring your thumb and index finger together near the cat tp pick it up. Pinch near the treat can to get a fish treat, which changes into gingerbread in Christmas mode.
[gif1]
- **Idle behaviour** if the cat is left alone it will walk around, move toward food or fall asleep and wake up.
- **Flying** the Cat will spawn ventilators to propell itself higher to reach treats ot to stop itself from falling. please note that when it is on the ground it cannot get on the ventilator, so it needs to be in the air to use ventilators.
[gif2]

### Christmas mode
- **Toggle Christmas mode** press "C" on your keyboard
- **Changes** snow starts falling, garland, Santa and elf hats for users and gingerbread cat for treats.
[gif5]

### Photobooth
- **Open/close photo mode** pinch two hands together and expand the created rectangle, when it reaches a threshold it will open or close the photo booth mode
[gif4]
- **Switching between Filters** there are 8 filters, to change between swipe your hand left-to-right or right-to-left or use keyboard numbers 1-8 (9 is the first filter, but 0 is not the second)
[gif3]
- **Capturing a photobooth strip** to activate the taking of the photos do the OK-sign with both hands for 2 seconds and it will trigger a 3 second countdown for all 5 photos. The strip is saved localy in photostrips folder in another folder with todays date.
[strip]
- **Single Snapshot** press 'Ctrl+P' to make a snap of the screen. they are saved in the same folder the strips are saved and called bts_*.png (behind the scenes)
[photo]

## Controls
- **Quit** press 'Q' or 'ESC'
- **Filters** press numbers from 1-9 to change between 8 filters(both 1 and 9 swithc to the no filter filter)
- **Christmas mode** press 'C'
- **Snapshot** press 'Ctrl+P'

  
## Contributing
Contributions, bug reports, and new ideas are welcome!
