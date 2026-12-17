# Guagua desktop pet

    python3 scripts/guagua_pet/guagua_pet.py

- Quit: right-click the cat -> 退出, or Ctrl-C in the terminal.
- Left-click: react (wakes it if asleep). Drag: pick up; it drops back to the floor.
- Right-click: meow / peek / sleep / wake / pick any action.
- Options: `--log` (print transitions), `--action NAME`, `--simulate N` (state-machine log, no GUI), `--scale K`.

Login item later (optional): System Settings -> General -> Login Items -> "+" ->
an Automator/Shortcuts "Run Shell Script" app containing the command above.
No launchd agent is installed.

assets/guagua-sprites.png + guagua-layout.json: 7 pixel actions made from the real-cat video
(tools/ = matte.py -> pix.py -> style.py; u2net matte, area downsample to 66px, palette reduce).
guagua_contact_sheet.png: one row per video action.

## v2 notes
- Default size 1.75x (remembered from the last 大小 menu choice) (right-click → 大小: 1 / 1.25 / 1.5 / 2 / 3; or --scale K).
- `assets/transition_costs.json` (made by `tools/transition_costs.py`): pose distance between every pair of actions;
  next-action weights are multiplied by closeness, big gaps get a cross-fade (+ hop).
- Event triggers: see `EVENTS` in guagua_pet.py. Test the user-away events without waiting: `GP_FAKE_IDLE=100 python3 guagua_pet.py --log` (peek) or `GP_FAKE_IDLE=400` (sleep).
- Rendering: sprites are 66px source art. Default "平滑" mode upsamples to the screen's real pixel size (Retina aware)
  with a smoothed contour; right-click → 画质 → 像素（复古）returns to crisp pixels. Choice is remembered in ~/.guagua_pet.json.
