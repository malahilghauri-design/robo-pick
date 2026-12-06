# RoboPick demo video script (60 to 90 seconds)

Record the screen while the simulation runs in GUI mode
(`python src/demo.py`), then add a short voiceover. Keep the voiceover
in simple student words. Total target: about 75 seconds.

## Shots

1. (0-8 s) Wide shot of the table: the KUKA arm, 5 objects, two bins.
   Voiceover: "This is RoboPick. The robot gets a text instruction,
   like pick the red cube and place it in the left bin, and it has to
   find the right object among the clutter."

2. (8-20 s) The camera view panel with the detected object circled.
   Voiceover: "It uses an RGB-D camera. Colour finds the candidates,
   and the depth channel gives the object height and shape, so it can
   tell a cube from a cylinder."

3. (20-40 s) The arm picks the red cube and places it in the left bin.
   Voiceover: "The arm moves with inverse kinematics, checks that it
   is really holding the object, and retries if the grasp misses."

4. (40-55 s) The ablation chart (success rate bar chart).
   Voiceover: "I tested three versions on the same 50 trials. RGB
   only, RGB-D, and RGB-D with recovery. Depth and recovery both help,
   and the learned policy is close to the scripted one."

5. (55-70 s) The unseen-shape trial (capsule) and the failure chart.
   Voiceover: "On shapes it never saw, a capsule and a cone, the
   accuracy drops. That is the honest result: the system works on the
   shapes it was built for, and generalisation is still open work."

6. (70-75 s) Closing frame with the repo link.
   Voiceover: "Everything runs in simulation, in PyBullet, on CPU.
   The code and the real numbers are on GitHub."

## How to record

1. Run `python src/demo.py` (GUI window, one scripted RGB-D trial
   with recovery, then one BC trial).
2. Capture the window with your screen recorder (OBS or the built-in
   recorder), 1280x720.
3. Record the voiceover separately, in a quiet room, and lay it over
   the video. Keep the numbers in the voiceover identical to the
   numbers in the README.
