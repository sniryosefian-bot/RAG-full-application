# Microsoft Teams Troubleshooting

## Clearing the Teams cache

Many Teams problems (messages not loading, wrong status, blank window) are fixed by clearing the cache.

1. Quit Teams completely: right-click the Teams icon in the taskbar and choose Quit.
2. Open File Explorer and go to `%localappdata%\Packages\MSTeams_8wekyb3d8bbwe\LocalCache\Microsoft\MSTeams`
3. Delete all the files in that folder.
4. Start Teams again. The first launch may take a minute.

On a Mac, delete the folder `~/Library/Group Containers/UBF8T346G9.com.microsoft.teams` and restart Teams.

## Camera not detected

- Close other apps that may be using the camera (Zoom, the Windows Camera app, a browser tab).
- In Teams, open Settings > Devices and pick the correct camera from the list.
- On Windows, check Settings > Privacy & security > Camera and make sure "Let desktop apps access your camera" is On.
- Laptops in a docking station: if the external webcam is connected to the dock, unplug the dock and plug it in again.

## Echo or bad audio in meetings

- Echo usually means someone in the meeting is using laptop speakers with an open microphone. Ask participants who are not speaking to mute.
- Use a headset; company headsets can be ordered in the ServiceNow catalog under "Accessories".
- If others hear you robotic or cutting out, switch off your camera to free bandwidth.

## Status stuck on "Away" or "Offline"

1. Click your profile picture and set the status manually to Available, then Reset status.
2. If it is still stuck after 30 minutes, clear the cache as described above.
